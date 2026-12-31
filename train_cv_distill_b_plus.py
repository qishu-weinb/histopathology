# -*- coding: utf-8 -*-
"""046：阶段 B-2+ 微调端升级（在 045 预蒸馏底座 pretrain_best.pt 之上）：
1. 加载 B-1 预蒸馏模型权重 pretrain_best.pt 及对应的 MLPProjector 权重（来自 last.pt，
   且严格校验 best_epoch == epoch 以防错位），使用无标签训练集统计量标准化目标特征。
2. Stage 1（fc 热身）：冻结主干（含冻结 BN 统计），仅训练 dropout + fc 5 轮（lr=1e-3），
   让 028 遗留分类头先对齐到新的 512 维病理特征空间，避免第 0 轮错位梯度拉偏底层。
3. Stage 2（联合微调 50 轮）：在完全相同的 repeat=0 五折上，使用：
   - 折内零泄漏 Midnight-12k 老师软 logits KL 蒸馏（T=2.0, alpha=0.5）校准边界、抑制过拟合；
   - 基于 B-1 预训练 MLPProjector 的轻量特征余弦锚定（beta=0.3）防止 256 图遗忘预蒸馏表征。
4. 部署权重 best.pt 依然保持与原 2.23M fusion 模型 100% 同构兼容（零新增推理参数）。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cv_grouped_splits import compute_oof_metrics, mcnemar_exact, paired_macro_f1_bootstrap
from experiment_io import file_sha256
from extract_teacher_features import canonical_sha256
from model_factory import build_model
from train_cv_distill_a import (
    NAMES_CN,
    DistillTrainDataset,
    EvalImageDataset,
    build_infold_teacher_targets,
    build_transforms,
    evaluate_model,
    forward_with_gap,
    load_midnight_whole_features,
    seed_everything,
)
from train_stage_b_pretrain import MLPProjector


def load_pretrained_student_and_proj(pretrain_best_path, pretrain_last_path, feats_dir, device):
    """加载 B-1 预蒸馏模型、同轮次 MLP 投影头，以及无标签训练集的特征均值/标准差。"""
    best_ck = torch.load(pretrain_best_path, map_location="cpu", weights_only=False)
    last_ck = torch.load(pretrain_last_path, map_location="cpu", weights_only=False)
    if int(best_ck["epoch"]) != int(last_ck["best_epoch"]) or int(last_ck["epoch"]) != int(last_ck["best_epoch"]):
        raise ValueError(
            f"pretrain_best.pt (ep={best_ck['epoch']}) 与 last.pt (ep={last_ck['epoch']}, "
            f"best={last_ck['best_epoch']}) 轮次不一致，无法安全提取同轮投影头。"
        )

    a = best_ck["args"]
    model = build_model(
        num_classes=4,
        fusion_dim=a["fusion_dim"],
        dropout=a["dropout"],
        se_ratio=a["se_ratio"],
        pretrained=False,
        vit_variant=a["vit_variant"],
        ordinal=False,
        model_variant=a["model_variant"],
    )
    model.load_state_dict(best_ck["model"], strict=True)
    model.to(device)

    feats_dir = Path(feats_dir)
    contract = json.loads((feats_dir / "contract.json").read_text(encoding="utf-8"))
    csha = canonical_sha256(contract)
    tr_pack = torch.load(feats_dir / "train_feats_fp16.pt", map_location="cpu", weights_only=True)
    if tr_pack["contract_sha256"] != csha:
        raise ValueError("无标签训练集特征缓存合同不匹配。")
    tr_f = tr_pack["feats"].float()
    feat_mean = tr_f.mean(dim=0, keepdim=True).numpy().astype(np.float32)
    feat_std = tr_f.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6).numpy().astype(np.float32)

    teacher_dim = int(tr_f.shape[1])
    proj = MLPProjector(a["fusion_dim"], 1024, teacher_dim)
    proj.load_state_dict(last_ck["proj"], strict=True)
    proj.to(device)

    model_meta = {
        "fusion_dim": a["fusion_dim"],
        "dropout": a["dropout"],
        "se_ratio": a["se_ratio"],
        "vit_variant": a["vit_variant"],
        "model_variant": a["model_variant"],
    }
    return model, proj, model_meta, feat_mean, feat_std


def set_head_warmup_mode(model):
    """冻结除 fc 之外的全部参数并将主干（含 BN）置于 eval，保留 dropout 训练模式。"""
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")
    model.eval()
    model.dropout.train()
    model.fc.train()


def set_joint_finetune_mode(model, proj):
    for p in model.parameters():
        p.requires_grad = True
    for p in proj.parameters():
        p.requires_grad = True
    model.train()
    proj.train()


def standardize_with_stats(feats, mean, std):
    standardized = (feats.astype(np.float32) - mean) / std
    norms = np.linalg.norm(standardized, axis=1, keepdims=True)
    return (standardized / np.maximum(norms, 1e-6)).astype(np.float32)


def compute_b_plus_loss(student_logits, student_feat, labels, teacher_logits, teacher_feat_norm,
                        proj, alpha=0.5, beta=0.3, temperature=2.0):
    loss_ce = F.cross_entropy(student_logits, labels)
    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)

    proj_feat = F.normalize(proj(student_feat.float()), dim=1)
    target_feat = F.normalize(teacher_feat_norm.float(), dim=1)
    cos_sim = (proj_feat * target_feat).sum(dim=1)
    loss_feat = (1.0 - cos_sim).mean()

    total = (1.0 - alpha) * loss_ce + alpha * loss_kd + beta * loss_feat
    return total, {
        "ce": float(loss_ce.detach()),
        "kd": float(loss_kd.detach()),
        "feat": float(loss_feat.detach()),
        "cos": float(cos_sim.mean().detach()),
        "total": float(total.detach()),
    }


def train_single_fold(cv_manifest, all_feats, repeat_idx, fold_idx, fold_dir,
                      pretrain_best_path, pretrain_last_path, feats_dir,
                      head_epochs=5, head_lr=1e-3, epochs=50, batch_size=16,
                      lr=2e-5, min_lr=2e-6, proj_lr=5e-5, proj_min_lr=5e-6,
                      weight_decay=1e-4, alpha=0.5, beta=0.3, temperature=2.0,
                      teacher_c=0.001, seed=0, workers=2, device="cuda"):
    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    rep = cv_manifest["repeats"][repeat_idx]
    fold = rep["folds"][fold_idx]
    pool = cv_manifest["pool"]
    train_rows = [pool[i] for i in fold["train_indices"]]
    val_rows = [pool[i] for i in fold["val_indices"]]
    train_feats = all_feats[fold["train_indices"]]

    # 折内零泄漏生成老师软 logits
    t_logits, _, inner_m = build_infold_teacher_targets(
        train_rows, train_feats, c_val=teacher_c, inner_splits=4, seed=seed * 100 + fold_idx
    )

    model, proj, model_meta, feat_mean, feat_std = load_pretrained_student_and_proj(
        pretrain_best_path, pretrain_last_path, feats_dir, device
    )
    # 使用 B-1 无标签训练集统计量标准化 BACH 训练特征，与预训练 MLPProjector 严格同空间
    t_feats_norm = standardize_with_stats(train_feats, feat_mean, feat_std)

    train_tf, eval_tf = build_transforms(384)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    train_ds = DistillTrainDataset(photos_root, train_rows, t_logits, t_feats_norm, train_tf)
    val_ds = EvalImageDataset(photos_root, val_rows, eval_tf)

    loader_kw = dict(num_workers=workers, pin_memory=device.startswith("cuda"), persistent_workers=(workers > 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    attempt = 0
    while (fold_dir / f"train_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = fold_dir / f"train_attempt_{attempt:03d}.log"
    metrics_csv = fold_dir / "metrics.csv"
    write_header = not metrics_csv.is_file()

    total_epochs = head_epochs + epochs
    start_epoch = 0
    best_auc = -1.0
    best_epoch = -1

    # Stage 2 优化器按参数组分别设定 min_lr；Stage 1 热身期使用单独 head_opt
    head_opt = torch.optim.AdamW(model.fc.parameters(), lr=head_lr, weight_decay=weight_decay)
    joint_opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": lr, "weight_decay": weight_decay},
        {"params": proj.parameters(), "lr": proj_lr, "weight_decay": weight_decay},
    ])
    joint_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        joint_opt, T_max=epochs, eta_min=min_lr
    )

    last_ckpt = fold_dir / "last.pt"
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        proj.load_state_dict(ck["proj"], strict=True)
        if ck.get("head_opt"):
            head_opt.load_state_dict(ck["head_opt"])
        if ck.get("joint_opt"):
            joint_opt.load_state_dict(ck["joint_opt"])
        if ck.get("joint_sched"):
            joint_sched.load_state_dict(ck["joint_sched"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        best_auc = float(ck["best_auc"])
        best_epoch = int(ck["best_epoch"])

    with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
        mwriter = csv.writer(mfh)
        if write_header:
            mwriter.writerow(["epoch", "phase", "lr", "train_total", "train_ce", "train_kd",
                              "train_feat", "train_cos", "val_acc", "val_macro_f1", "val_macro_auc", "c2b", "c2nm"])
        print(f"Fold {fold_idx}: n_tr={len(train_rows)} n_va={len(val_rows)} "
              f"infold_teacher_F1={inner_m['macro_f1']:.4f} head_ep={head_epochs} joint_ep={epochs} "
              f"alpha={alpha} beta={beta} T={temperature} start_ep={start_epoch}",
              file=log, flush=True)

        for ep in range(start_epoch, total_epochs):
            is_head_phase = ep < head_epochs
            phase = "head" if is_head_phase else "joint"
            if is_head_phase:
                set_head_warmup_mode(model)
                opt = head_opt
            else:
                set_joint_finetune_mode(model, proj)
                opt = joint_opt

            sums = {"total": 0.0, "ce": 0.0, "kd": 0.0, "feat": 0.0, "cos": 0.0}
            n_batches = 0
            for x, y, tl, tf_norm in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                tl = tl.to(device, non_blocking=True)
                tf_norm = tf_norm.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if is_head_phase:
                        logits = model(x)
                        loss_ce = F.cross_entropy(logits, y)
                        log_p_s = F.log_softmax(logits / temperature, dim=1)
                        p_t = F.softmax(tl / temperature, dim=1)
                        loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)
                        loss = (1.0 - alpha) * loss_ce + alpha * loss_kd
                        parts = {
                            "ce": float(loss_ce.detach()),
                            "kd": float(loss_kd.detach()),
                            "feat": 0.0,
                            "cos": 0.0,
                            "total": float(loss.detach()),
                        }
                    else:
                        logits, gap_feat = forward_with_gap(model, x)
                        loss, parts = compute_b_plus_loss(
                            logits, gap_feat, y, tl, tf_norm, proj,
                            alpha=alpha, beta=beta, temperature=temperature,
                        )
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                for k in sums:
                    sums[k] += parts[k]
                n_batches += 1

            cur_lr = opt.param_groups[0]["lr"]
            if not is_head_phase:
                joint_sched.step()
            for k in sums:
                sums[k] /= max(1, n_batches)

            val_m, _, _ = evaluate_model(model, val_loader, device)
            mwriter.writerow([
                ep, phase, f"{cur_lr:.8f}",
                f"{sums['total']:.6f}", f"{sums['ce']:.6f}", f"{sums['kd']:.6f}",
                f"{sums['feat']:.6f}", f"{sums['cos']:.6f}",
                f"{val_m['acc']:.6f}", f"{val_m['macro_f1']:.6f}", f"{val_m['macro_auc']:.6f}",
                val_m["cancer_to_benign"], val_m["cancer_to_nonmalignant"],
            ])
            mfh.flush()

            # 仅在联合微调阶段选模（避免极短热身期偶然高 AUC 提前锁定未微调权重）
            is_best = (not is_head_phase) and (val_m["macro_auc"] > best_auc)
            if is_best:
                best_auc = float(val_m["macro_auc"])
                best_epoch = ep
                torch.save({
                    "epoch": ep,
                    "best_auc": best_auc,
                    "model": model.state_dict(),
                    "args": {**model_meta, "num_classes": 4, "input_size": 384, "resize_mode": "stretch", "ordinal": False},
                    "distill_cfg": {
                        "stage": "046-b-plus",
                        "head_epochs": head_epochs,
                        "alpha": alpha,
                        "beta": beta,
                        "temperature": temperature,
                        "pretrain_best_sha256": file_sha256(pretrain_best_path),
                    },
                }, fold_dir / "best.pt")

            torch.save({
                "epoch": ep,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "model": model.state_dict(),
                "proj": proj.state_dict(),
                "head_opt": head_opt.state_dict(),
                "joint_opt": joint_opt.state_dict(),
                "joint_sched": joint_sched.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
            }, last_ckpt)

            if ep == 0 or ep == head_epochs - 1 or ep == head_epochs or (ep + 1) % 10 == 0 or is_best:
                print(f"ep {ep:02d} [{phase}] | loss={sums['total']:.4f} (ce={sums['ce']:.3f} kd={sums['kd']:.3f} "
                      f"cos={sums['cos']:.3f}) | val_F1={val_m['macro_f1']:.4f} val_AUC={val_m['macro_auc']:.4f}"
                      + (" *BEST*" if is_best else ""), file=log, flush=True)

    best_ck = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    best_m, best_probs, _ = evaluate_model(model, val_loader, device)
    with (fold_dir / "val_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "pid", "true", "true_name", "pred", "pred_name", "p_良性", "p_原位癌", "p_浸润癌", "p_正常"])
        for local_i, row in enumerate(val_rows):
            p = best_probs[local_i]
            pred = int(p.argmax())
            yt = int(row["label"])
            w.writerow([
                local_i, Path(row["file"]).stem, yt, NAMES_CN[yt], pred, NAMES_CN[pred],
                f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}", f"{p[3]:.6f}",
            ])
    return {
        "fold": fold_idx,
        "best_epoch": int(best_ck["epoch"]),
        "best_auc": round(float(best_m["macro_auc"]), 6),
        "macro_f1": round(float(best_m["macro_f1"]), 6),
        "acc": round(float(best_m["acc"]), 6),
    }, best_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--teacher-cache", default=".scratch/teacher-features-midnight-20261214")
    parser.add_argument("--pretrain-best", default=".scratch/distill-stage-b-20261215/pretrain_run/pretrain_best.pt")
    parser.add_argument("--pretrain-last", default=".scratch/distill-stage-b-20261215/pretrain_run/last.pt")
    parser.add_argument("--feats-dir", default=".scratch/distill-stage-b-20261215/teacher_feats_midnight")
    parser.add_argument("--output-root", default=".scratch/cv-5x3-20261214/distill_stage_b_plus_046")
    parser.add_argument("--baseline-r-npz", default=".scratch/cv-5x3-20261214/baseline_r/rep0_oof_probs.npz")
    parser.add_argument("--stage-b-npz", default=".scratch/cv-5x3-20261214/distill_stage_b/rep0_oof_probs.npz")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--proj-lr", type=float, default=5e-5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv_manifest = json.loads(Path(args.cv_manifest).read_text(encoding="utf-8"))
    all_feats, _ = load_midnight_whole_features(cv_manifest, args.teacher_cache)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    pool = cv_manifest["pool"]
    y_true = np.array([int(r["label"]) for r in pool], dtype=np.int64)
    oof_probs = np.zeros((len(pool), 4), dtype=np.float64)
    covered = np.zeros(len(pool), dtype=bool)
    fold_summaries = []

    for f_idx in args.folds:
        fold_dir = out_root / f"rep{args.repeat}_fold{f_idx}"
        print(f"=== 046 Stage B-2+ repeat={args.repeat} fold={f_idx} -> {fold_dir} ===", flush=True)
        fs, f_probs = train_single_fold(
            cv_manifest, all_feats, args.repeat, f_idx, fold_dir,
            args.pretrain_best, args.pretrain_last, args.feats_dir,
            head_epochs=args.head_epochs, head_lr=args.head_lr, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, min_lr=args.min_lr, proj_lr=args.proj_lr,
            alpha=args.alpha, beta=args.beta, temperature=args.temperature,
            seed=args.seed, workers=args.workers, device=device,
        )
        va_indices = cv_manifest["repeats"][args.repeat]["folds"][f_idx]["val_indices"]
        oof_probs[va_indices] = f_probs
        covered[va_indices] = True
        fold_summaries.append(fs)
        print(" ", json.dumps(fs, ensure_ascii=False), flush=True)

    if covered.all():
        oof_preds = oof_probs.argmax(axis=1)
        overall = compute_oof_metrics(y_true, oof_probs, oof_preds)
        (out_root / f"rep{args.repeat}_oof_summary.json").write_text(
            json.dumps({"overall": overall, "folds": fold_summaries}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        np.savez(out_root / f"rep{args.repeat}_oof_probs.npz", probs=oof_probs, preds=oof_preds, y_true=y_true)
        print("\n=== 046 Stage B-2+ Rep0 320 OOF ===")
        print(json.dumps(overall, ensure_ascii=False, indent=2))

        comp = {"stage_b_plus_046": overall}
        for label, npz_path in [("vs_r", args.baseline_r_npz), ("vs_stage_b_045", args.stage_b_npz)]:
            if Path(npz_path).is_file():
                ref_preds = np.load(npz_path)["preds"]
                mc = mcnemar_exact(y_true, ref_preds, oof_preds)
                bs = paired_macro_f1_bootstrap(y_true, ref_preds, oof_preds, n_boot=5000, seed=0)
                comp[label] = {"mcnemar": mc, "bootstrap_f1": bs}
                print(f"\n=== Paired Comparison (046 {label}) ===")
                print("McNemar:", json.dumps(mc, ensure_ascii=False))
                print("Bootstrap F1:", json.dumps(bs, ensure_ascii=False))
        (out_root / f"comparison_046_rep{args.repeat}.json").write_text(
            json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

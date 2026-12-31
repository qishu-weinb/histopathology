# -*- coding: utf-8 -*-
"""阶段 A：纯 BACH 折内离线特征 + 软概率蒸馏（Midnight-12k -> 轻量融合模型 R）。

设计原则（与 R 基线 5 折分组 CV 严格单因素对齐）：
- 沿用冻结清单 .scratch/cv-5x3-20261214/cv_manifest.json 的 repeat=0 五折，
  严格封存 test_sealed（80 张），validation-only，绝不接触测试集。
- 严格防泄漏：
    1) 仅使用该折 train_indices 的 Midnight-12k 整图特征 (whole_cls_mean, 3072 维)
       拟合 StandardScaler 与内层 4 折分组 OOF 逻辑回归 (C=0.001)，为每张训练图
       生成无过拟合、零验证泄漏的老师软 logits z_t。
    2) 特征对齐目标 h_t 为经该折 train StandardScaler 标准化并 L2 归一化的 3072 维向量。
- 学生模型与配方与 R 保持一致：028 transfer init（校验 SHA256）、fusion、384 stretch、
  50 epoch、batch 16、AdamW (主干 lr 2e-5 -> 2e-6, 临时投影头 lr 2e-4 -> 2e-5, wd 1e-4)、
  AMP、seed=0、按 val raw 宏平均 OvR AUC 选 best.pt。
- 临时投影头 Linear(512, 3072) 仅在训练期使用，部署推理时丢弃；best.pt 的 model
  state_dict 与原轻量 fusion 模型 100% 同构兼容。
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cv_grouped_splits import (
    build_balanced_grouped_kfold,
    compute_oof_metrics,
    mcnemar_exact,
    paired_macro_f1_bootstrap,
)
from experiment_io import file_sha256
from extract_teacher_features import canonical_sha256, check_cached_item
from image_preprocessing import resize_transform
from model_factory import build_model
from train import IMAGENET_MEAN, IMAGENET_STD

SOURCE_028_PATH = "checkpoints_bracs_028_20261028/best.pt"
SOURCE_028_SHA256 = "87dee56d8a04194223e385c2693d0cfccd407f46c0c3795960d8a18e2776a8f7"
NAMES_CN = ["良性", "原位癌", "浸润癌", "正常"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_midnight_whole_features(cv_manifest, cache_dir):
    """按 cv_manifest['pool'] 顺序加载 320 张 Midnight-12k whole_cls_mean (320, 3072)。"""
    cache_dir = Path(cache_dir)
    contract = json.loads((cache_dir / "contract.json").read_text(encoding="utf-8"))
    if contract.get("pool_sha256") != cv_manifest["pool_sha256"]:
        raise ValueError("老师特征缓存合同 pool_sha256 与 CV 清单不匹配。")
    contract_sha = canonical_sha256(contract)

    feats = []
    for row in cv_manifest["pool"]:
        p = cache_dir / "pool" / f"{Path(row['file']).stem}.pt"
        payload = check_cached_item(p, row, contract_sha)
        if payload is None:
            raise ValueError(f"老师特征缓存缺失或损坏：{p}")
        w = torch.cat([payload["whole_cls"], payload["whole_mean"]], dim=0).numpy()
        feats.append(w)
    return np.stack(feats, axis=0).astype(np.float32), contract


def build_infold_teacher_targets(train_rows, train_feats, c_val=0.001, inner_splits=4, seed=0):
    """在训练折内部用分组 K 折生成无泄漏、无过拟合的老师软 logits 与标准化特征目标。

    返回:
      teacher_logits: (N_tr, 4) float32
      teacher_feat_norm: (N_tr, D) float32（经该折 train StandardScaler 标准化并 L2 归一化）
      inner_oof_metrics: dict（仅作诊断日志）
    """
    n = len(train_rows)
    y = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    inner_folds = build_balanced_grouped_kfold(train_rows, n_splits=inner_splits, seed=seed)

    oof_logits = np.zeros((n, 4), dtype=np.float64)
    oof_probs = np.zeros((n, 4), dtype=np.float64)
    covered = np.zeros(n, dtype=bool)
    for infold in inner_folds:
        tr = infold["train_indices"]
        va = infold["val_indices"]
        sc = StandardScaler()
        X_tr = sc.fit_transform(train_feats[tr])
        X_va = sc.transform(train_feats[va])
        clf = LogisticRegression(
            C=float(c_val),
            max_iter=1000,
            solver="lbfgs",
            random_state=seed * 10 + infold["fold"],
        )
        clf.fit(X_tr, y[tr])
        oof_logits[va] = clf.decision_function(X_va)
        oof_probs[va] = clf.predict_proba(X_va)
        covered[va] = True

    if not covered.all():
        raise ValueError("内层折未覆盖全部训练样本。")

    # 特征对齐目标严格只用该折 train 拟合 StandardScaler
    scaler_full = StandardScaler()
    feats_std = scaler_full.fit_transform(train_feats)
    norms = np.linalg.norm(feats_std, axis=1, keepdims=True)
    feats_norm = feats_std / np.maximum(norms, 1e-6)

    inner_metrics = compute_oof_metrics(y, oof_probs)
    return oof_logits.astype(np.float32), feats_norm.astype(np.float32), inner_metrics


class DistillTrainDataset(Dataset):
    def __init__(self, photos_root, rows, teacher_logits, teacher_feats, transform):
        self.photos_root = Path(photos_root)
        self.rows = rows
        self.teacher_logits = teacher_logits
        self.teacher_feats = teacher_feats
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.photos_root / row["file"]) as im:
            img = self.transform(im.convert("RGB"))
        return (
            img,
            int(row["label"]),
            torch.from_numpy(self.teacher_logits[idx]),
            torch.from_numpy(self.teacher_feats[idx]),
        )


class EvalImageDataset(Dataset):
    def __init__(self, photos_root, rows, transform):
        self.photos_root = Path(photos_root)
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.photos_root / row["file"]) as im:
            img = self.transform(im.convert("RGB"))
        return img, int(row["label"])


def build_transforms(input_size=384):
    # 与 train.py bach-whole（R 配方）逐项一致
    train_tf = transforms.Compose([
        resize_transform(input_size, "stretch"),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        resize_transform(input_size, "stretch"),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def compute_distill_loss(student_logits, student_feat, labels, teacher_logits, teacher_feat_norm,
                         proj, alpha=0.5, beta=1.0, temperature=2.0):
    """计算 CE + KL(温度 T) + 特征余弦距离蒸馏总损失。"""
    loss_ce = F.cross_entropy(student_logits, labels)
    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)

    proj_feat = F.normalize(proj(student_feat), dim=1)
    target_feat = F.normalize(teacher_feat_norm, dim=1)
    loss_feat = (1.0 - (proj_feat * target_feat).sum(dim=1)).mean()

    total = (1.0 - alpha) * loss_ce + alpha * loss_kd + beta * loss_feat
    return total, {
        "ce": float(loss_ce.detach()),
        "kd": float(loss_kd.detach()),
        "feat": float(loss_feat.detach()),
        "total": float(total.detach()),
    }


def forward_with_gap(model, x):
    """前向传播同时捕获 model.gap 输出 (B, 512)，不修改 model.py 源码。"""
    captured = []
    hook = model.gap.register_forward_hook(lambda _m, _i, out: captured.append(out.flatten(1)))
    try:
        logits = model(x)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].shape[1] != 512:
        raise ValueError("未能正确捕获 512 维 GAP 特征。")
    return logits, captured[0]


def evaluate_model(model, loader, device):
    model.eval()
    probs_all, y_all = [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            probs_all.append(probs)
            y_all.append(y.numpy())
    probs_all = np.concatenate(probs_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    metrics = compute_oof_metrics(y_all, probs_all)
    return metrics, probs_all, y_all


def init_student_from_028(device, init_path=SOURCE_028_PATH):
    if init_path is not None:
        actual_sha = file_sha256(init_path)
        if actual_sha != SOURCE_028_SHA256:
            raise ValueError(f"028 权重 SHA256 异常：{actual_sha}")
        payload = torch.load(init_path, map_location="cpu", weights_only=False)
        a = payload["args"]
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
        model.load_state_dict(payload["model"], strict=True)
        model_meta = {
            "fusion_dim": a["fusion_dim"],
            "dropout": a["dropout"],
            "se_ratio": a["se_ratio"],
            "vit_variant": a["vit_variant"],
            "model_variant": a["model_variant"],
        }
    else:
        model = build_model(
            num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=16,
            pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
        )
        model_meta = {
            "fusion_dim": 512, "dropout": 0.5, "se_ratio": 16,
            "vit_variant": "mobilevit_xxs", "model_variant": "fusion",
        }
    model.to(device)
    return model, model_meta


def train_single_fold(cv_manifest, all_feats, repeat_idx, fold_idx, fold_dir,
                      epochs=50, batch_size=16, lr=2e-5, min_lr=2e-6, proj_lr_mult=10.0,
                      weight_decay=1e-4, alpha=0.5, beta=1.0, temperature=2.0,
                      teacher_c=0.001, seed=0, workers=2, device="cuda", init_path=SOURCE_028_PATH):
    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    rep = cv_manifest["repeats"][repeat_idx]
    fold = rep["folds"][fold_idx]
    pool = cv_manifest["pool"]
    train_rows = [pool[i] for i in fold["train_indices"]]
    val_rows = [pool[i] for i in fold["val_indices"]]
    train_feats = all_feats[fold["train_indices"]]

    # 生成严格防泄漏的折内老师软 logits 与标准化特征
    t_logits, t_feats_norm, inner_m = build_infold_teacher_targets(
        train_rows, train_feats, c_val=teacher_c, inner_splits=4, seed=seed * 100 + fold_idx
    )

    train_tf, eval_tf = build_transforms(384)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    train_ds = DistillTrainDataset(photos_root, train_rows, t_logits, t_feats_norm, train_tf)
    val_ds = EvalImageDataset(photos_root, val_rows, eval_tf)

    loader_kw = dict(num_workers=workers, pin_memory=(device.startswith("cuda")), persistent_workers=(workers > 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    model, model_meta = init_student_from_028(device, init_path=init_path)
    teacher_dim = int(train_feats.shape[1])
    proj = nn.Linear(512, teacher_dim).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": lr, "weight_decay": weight_decay},
        {"params": proj.parameters(), "lr": lr * proj_lr_mult, "weight_decay": weight_decay},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_auc = -1.0
    best_epoch = -1
    last_ckpt = fold_dir / "last.pt"
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        proj.load_state_dict(ck["proj"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        best_auc = float(ck["best_auc"])
        best_epoch = int(ck["best_epoch"])

    attempt = 0
    while (fold_dir / f"train_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = fold_dir / f"train_attempt_{attempt:03d}.log"
    metrics_csv = fold_dir / "metrics.csv"
    write_header = not metrics_csv.is_file()

    with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
        mwriter = csv.writer(mfh)
        if write_header:
            mwriter.writerow(["epoch", "lr", "train_total", "train_ce", "train_kd", "train_feat",
                              "val_acc", "val_macro_f1", "val_macro_auc", "c2b", "c2nm"])
        print(f"Fold {fold_idx}: n_tr={len(train_rows)} n_va={len(val_rows)} "
              f"infold_teacher_F1={inner_m['macro_f1']:.4f} AUC={inner_m['macro_auc']:.4f} "
              f"start_ep={start_epoch}/{epochs} alpha={alpha} beta={beta} T={temperature}",
              file=log, flush=True)

        for ep in range(start_epoch, epochs):
            model.train()
            proj.train()
            sums = {"total": 0.0, "ce": 0.0, "kd": 0.0, "feat": 0.0}
            n_batches = 0
            for x, y, tl, tf_norm in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                tl = tl.to(device, non_blocking=True)
                tf_norm = tf_norm.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits, gap_feat = forward_with_gap(model, x)
                    loss, parts = compute_distill_loss(
                        logits, gap_feat, y, tl, tf_norm, proj,
                        alpha=alpha, beta=beta, temperature=temperature,
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                for k in sums:
                    sums[k] += parts[k]
                n_batches += 1

            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            for k in sums:
                sums[k] /= max(1, n_batches)

            val_m, _, _ = evaluate_model(model, val_loader, device)
            mwriter.writerow([
                ep, f"{cur_lr:.8f}",
                f"{sums['total']:.6f}", f"{sums['ce']:.6f}", f"{sums['kd']:.6f}", f"{sums['feat']:.6f}",
                f"{val_m['acc']:.6f}", f"{val_m['macro_f1']:.6f}", f"{val_m['macro_auc']:.6f}",
                val_m["cancer_to_benign"], val_m["cancer_to_nonmalignant"],
            ])
            mfh.flush()

            is_best = val_m["macro_auc"] > best_auc
            if is_best:
                best_auc = float(val_m["macro_auc"])
                best_epoch = ep
                torch.save({
                    "epoch": ep,
                    "best_auc": best_auc,
                    "model": model.state_dict(),
                    "args": {**model_meta, "num_classes": 4, "input_size": 384, "resize_mode": "stretch"},
                    "distill_cfg": {"alpha": alpha, "beta": beta, "temperature": temperature, "teacher": "midnight"},
                }, fold_dir / "best.pt")

            torch.save({
                "epoch": ep,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "model": model.state_dict(),
                "proj": proj.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
            }, last_ckpt)

            if ep == 0 or (ep + 1) % 10 == 0 or is_best:
                print(f"ep {ep:02d} | loss={sums['total']:.4f} (ce={sums['ce']:.3f} kd={sums['kd']:.3f} "
                      f"feat={sums['feat']:.3f}) | val_F1={val_m['macro_f1']:.4f} val_AUC={val_m['macro_auc']:.4f}"
                      + (" *BEST*" if is_best else ""), file=log, flush=True)

    # 加载 best.pt 产出该折标准 val_predictions.csv
    best_ck = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    best_m, best_probs, best_y = evaluate_model(model, val_loader, device)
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
        "infold_teacher_f1": round(float(inner_m["macro_f1"]), 6),
    }, best_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--teacher-cache", default=".scratch/teacher-features-midnight-20261214")
    parser.add_argument("--output-root", default=".scratch/cv-5x3-20261214/distill_stage_a")
    parser.add_argument("--baseline-r-npz", default=".scratch/cv-5x3-20261214/baseline_r/rep0_oof_probs.npz")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--proj-lr-mult", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=1.0)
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
        print(f"=== Stage A Distill repeat={args.repeat} fold={f_idx} -> {fold_dir} ===", flush=True)
        fs, f_probs = train_single_fold(
            cv_manifest, all_feats, args.repeat, f_idx, fold_dir,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, min_lr=args.min_lr,
            proj_lr_mult=args.proj_lr_mult, alpha=args.alpha, beta=args.beta,
            temperature=args.temperature, seed=args.seed, workers=args.workers, device=device,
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
        print("\n=== Stage A Distill Rep0 320 OOF ===")
        print(json.dumps(overall, ensure_ascii=False, indent=2))

        if Path(args.baseline_r_npz).is_file():
            r_preds = np.load(args.baseline_r_npz)["preds"]
            mc = mcnemar_exact(y_true, r_preds, oof_preds)
            bs = paired_macro_f1_bootstrap(y_true, r_preds, oof_preds, n_boot=5000, seed=0)
            comp = {"distill_stage_a": overall, "mcnemar_vs_r": mc, "bootstrap_f1_vs_r": bs}
            (out_root / f"comparison_stage_a_vs_r_rep{args.repeat}.json").write_text(
                json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print("\n=== Paired Comparison (Stage A Distill vs R) ===")
            print("McNemar:", json.dumps(mc, ensure_ascii=False))
            print("Bootstrap F1:", json.dumps(bs, ensure_ascii=False))


if __name__ == "__main__":
    main()

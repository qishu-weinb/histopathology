# -*- coding: utf-8 -*-
"""阶段 B-1：在大规模无标签病理图池上对 2.23M 轻量融合模型做特征预蒸馏。

设计：
- 起点：BRACS 028 fusion best.pt（校验 SHA256），保持与 R 基线同一初始化起点。
- 目标：Midnight-12k 3072 维 whole_cls_mean（仅用无标签 train 拟合均值/标准差后标准化并 L2 归一化）。
- 投影头：训练期外挂 2 层 MLP (512 -> 1024 -> GELU -> 3072)，部署推理时丢弃；
  保存的 pretrain_best.pt 与 train.py --init-from / model_factory 100% 兼容。
- 监控与门禁：在按 WSI 互斥留出的 5% 无标签验证集上记录平均余弦相似度，
  按最高 val 余弦相似度保存 pretrain_best.pt。
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiment_io import file_sha256
from extract_teacher_features import canonical_sha256
from image_preprocessing import resize_transform
from model_factory import build_model
from train import IMAGENET_MEAN, IMAGENET_STD
from train_cv_distill_a import SOURCE_028_PATH, SOURCE_028_SHA256, build_transforms, forward_with_gap, init_student_from_028


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPProjector(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=1024, out_dim=3072):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class UnlabeledFeatureDataset(Dataset):
    def __init__(self, records, target_feats_norm, transform):
        self.records = records
        self.target_feats_norm = target_feats_norm
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        with Image.open(self.records[idx]["path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.target_feats_norm[idx]


def standardize_and_l2_normalize(train_feats_fp16, val_feats_fp16):
    """严格仅用无标签 train 统计量做标准化，再做逐样本 L2 归一化。"""
    tr = train_feats_fp16.float()
    va = val_feats_fp16.float()
    mean = tr.mean(dim=0, keepdim=True)
    std = tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    tr_norm = F.normalize((tr - mean) / std, dim=1)
    va_norm = F.normalize((va - mean) / std, dim=1)
    return tr_norm, va_norm


def expand_bracs_train_records(train_records, tr_norm, bracs_repeat=1):
    """仅在无标签训练集上重复 BRACS 样本（验证集不变），避免被大量 Part B 视野淹没。"""
    if bracs_repeat < 1:
        raise ValueError("bracs_repeat 必须 >= 1")
    if bracs_repeat == 1:
        return train_records, tr_norm
    out_recs = []
    out_idx = []
    for i, r in enumerate(train_records):
        rep = bracs_repeat if r.get("source") == "bracs_train" else 1
        for _ in range(rep):
            out_recs.append(r)
            out_idx.append(i)
    return out_recs, tr_norm[out_idx]


def compute_pretrain_loss(student_feat, target_feat_norm, proj):
    pred_norm = F.normalize(proj(student_feat), dim=1)
    cos_sim = (pred_norm * target_feat_norm).sum(dim=1)
    loss_cos = (1.0 - cos_sim).mean()
    loss_l1 = F.smooth_l1_loss(pred_norm, target_feat_norm, beta=0.1)
    total = loss_cos + 0.5 * loss_l1
    return total, float(cos_sim.mean().detach()), float(loss_cos.detach())


def evaluate_cosine(model, proj, loader, device):
    model.eval()
    proj.eval()
    sims = []
    with torch.inference_mode():
        for x, t_norm in loader:
            x = x.to(device, non_blocking=True)
            t_norm = t_norm.to(device, non_blocking=True)
            _, gap_feat = forward_with_gap(model, x)
            pred_norm = F.normalize(proj(gap_feat.float()), dim=1)
            sim = (pred_norm * t_norm).sum(dim=1)
            sims.append(sim.cpu())
    all_sim = torch.cat(sims, dim=0)
    return float(all_sim.mean()), float(all_sim.median())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", default=".scratch/distill-stage-b-20261215/unlabeled_pool_manifest.json")
    parser.add_argument("--feats-dir", default=".scratch/distill-stage-b-20261215/teacher_feats_midnight")
    parser.add_argument("--output-dir", default=".scratch/distill-stage-b-20261215/pretrain_run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--proj-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bracs-repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads(Path(args.pool_manifest).read_text(encoding="utf-8"))
    feats_dir = Path(args.feats_dir)
    contract = json.loads((feats_dir / "contract.json").read_text(encoding="utf-8"))
    csha = canonical_sha256(contract)

    tr_pack = torch.load(feats_dir / "train_feats_fp16.pt", map_location="cpu", weights_only=True)
    va_pack = torch.load(feats_dir / "val_feats_fp16.pt", map_location="cpu", weights_only=True)
    if tr_pack["contract_sha256"] != csha or va_pack["contract_sha256"] != csha:
        raise ValueError("特征缓存合同哈希不匹配。")

    tr_norm, va_norm = standardize_and_l2_normalize(tr_pack["feats"], va_pack["feats"])
    tr_records, tr_norm = expand_bracs_train_records(manifest["train"], tr_norm, bracs_repeat=args.bracs_repeat)
    train_tf, eval_tf = build_transforms(384)
    train_ds = UnlabeledFeatureDataset(tr_records, tr_norm, train_tf)
    val_ds = UnlabeledFeatureDataset(manifest["val"], va_norm, eval_tf)

    loader_kw = dict(num_workers=args.workers, pin_memory=device.startswith("cuda"), persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    model, model_meta = init_student_from_028(device, init_path=SOURCE_028_PATH)
    proj = MLPProjector(512, 1024, int(tr_norm.shape[1])).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": proj.parameters(), "lr": args.proj_lr, "weight_decay": args.weight_decay},
    ])

    def _lr_lambda(ep):
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(max(1, args.warmup_epochs))
        progress = float(ep - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_val_cos = -2.0
    best_epoch = -1
    last_ckpt = out_dir / "last.pt"
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        proj.load_state_dict(ck["proj"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_cos = float(ck["best_val_cos"])
        best_epoch = int(ck["best_epoch"])

    attempt = 0
    while (out_dir / f"pretrain_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = out_dir / f"pretrain_attempt_{attempt:03d}.log"
    metrics_csv = out_dir / "pretrain_metrics.csv"
    write_header = not metrics_csv.is_file()

    with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
        mwriter = csv.writer(mfh)
        if write_header:
            mwriter.writerow(["epoch", "lr", "train_loss", "train_cos", "val_cos_mean", "val_cos_median"])
        print(f"Start Stage B-1 pretrain: n_train={len(train_ds)} n_val={len(val_ds)} "
              f"epochs={args.epochs} lr={args.lr} proj_lr={args.proj_lr} start_ep={start_epoch}",
              file=log, flush=True)

        for ep in range(start_epoch, args.epochs):
            model.train()
            proj.train()
            loss_sum, cos_sum, n_b = 0.0, 0.0, 0
            for x, t_norm in train_loader:
                x = x.to(device, non_blocking=True)
                t_norm = t_norm.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _, gap_feat = forward_with_gap(model, x)
                    loss, cos_m, _ = compute_pretrain_loss(gap_feat, t_norm, proj)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.detach())
                cos_sum += cos_m
                n_b += 1

            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            train_loss = loss_sum / max(1, n_b)
            train_cos = cos_sum / max(1, n_b)
            val_cos_mean, val_cos_med = evaluate_cosine(model, proj, val_loader, device)

            mwriter.writerow([
                ep, f"{cur_lr:.8f}", f"{train_loss:.6f}", f"{train_cos:.6f}",
                f"{val_cos_mean:.6f}", f"{val_cos_med:.6f}",
            ])
            mfh.flush()

            is_best = val_cos_mean > best_val_cos
            if is_best:
                best_val_cos = val_cos_mean
                best_epoch = ep
                # 兼容 train.py --init-from 与 run_cv_baseline_r.py 的标准权重格式
                torch.save({
                    "epoch": ep,
                    "best_val_cos": best_val_cos,
                    "model": model.state_dict(),
                    "args": {
                        **model_meta,
                        "num_classes": 4,
                        "input_size": 384,
                        "resize_mode": "stretch",
                        "ordinal": False,
                    },
                    "pretrain_info": {
                        "teacher": "kaiko-ai/midnight",
                        "pool_manifest_sha256": contract["pool_manifest_sha256"],
                        "init_from_sha256": SOURCE_028_SHA256,
                    },
                }, out_dir / "pretrain_best.pt")

            torch.save({
                "epoch": ep,
                "best_val_cos": best_val_cos,
                "best_epoch": best_epoch,
                "model": model.state_dict(),
                "proj": proj.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
            }, last_ckpt)

            msg = (f"ep {ep:02d} | lr={cur_lr:.2e} | train_loss={train_loss:.4f} train_cos={train_cos:.4f} | "
                   f"val_cos={val_cos_mean:.4f} (med={val_cos_med:.4f})" + (" *BEST*" if is_best else ""))
            print(msg, file=log, flush=True)
            print(msg, flush=True)

    summary = {
        "best_epoch": best_epoch,
        "best_val_cos": round(best_val_cos, 6),
        "pretrain_best_path": str((out_dir / "pretrain_best.pt").resolve()),
        "pretrain_best_sha256": file_sha256(out_dir / "pretrain_best.pt"),
    }
    (out_dir / "pretrain_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Pretrain finished:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

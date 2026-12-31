# -*- coding: utf-8 -*-
"""参照配方 R（031/032）在冻结分组 5x3 CV 上的独立训练与汇总入口。

设计：
- 不修改 train.py，通过 patch train.get_bach_whole_dataloaders 注入冻结 cv_manifest.json 的指定折。
- 严格封存 test_sealed（80 张），validation_only=True，绝不评估测试集。
- 完整复刻 R 配方：028 transfer init（校验 SHA256）、fusion、384 stretch、50 epoch、
  batch 16、lr 2e-5 -> min_lr 2e-6、AdamW wd 1e-4、CE 无平滑无类权、AMP、workers=2。
- 每折独立目录、独立日志、支持 --resume 断点续训；全部折完成后汇总 320 张全量 OOF 指标。
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

import train
from cv_grouped_splits import compute_oof_metrics
from experiment_io import file_sha256, write_new_json

SOURCE_028_PATH = "checkpoints_bracs_028_20261028/best.pt"
SOURCE_028_SHA256 = "87dee56d8a04194223e385c2693d0cfccd407f46c0c3795960d8a18e2776a8f7"


def make_cv_fold_dataloaders(cv_manifest, repeat_idx, fold_idx):
    """构造替换 train.get_bach_whole_dataloaders 的函数，注入冻结 CV 的指定折。"""
    rep = cv_manifest["repeats"][repeat_idx]
    fold = rep["folds"][fold_idx]
    pool = cv_manifest["pool"]
    train_files = {pool[i]["file"].replace("\\", "/") for i in fold["train_indices"]}
    val_files = {pool[i]["file"].replace("\\", "/") for i in fold["val_indices"]}
    if train_files & val_files:
        raise ValueError("train 与 val 存在文件重叠。")

    def _patched_get_bach_whole_dataloaders(args, train_transform, eval_transform):
        photos_root = os.path.join(args.data_dir, "Photos")
        train_ds = datasets.ImageFolder(photos_root, transform=train_transform)
        eval_ds = datasets.ImageFolder(photos_root, transform=eval_transform)
        expected_classes = ["Benign", "InSitu", "Invasive", "Normal"]
        if train_ds.classes != expected_classes:
            raise ValueError(f"类别目录不符：{train_ds.classes}")

        rel_to_idx = {}
        for i, (path, label) in enumerate(train_ds.samples):
            rel = os.path.relpath(path, photos_root).replace("\\", "/")
            rel_to_idx[rel] = (i, int(label))

        train_idx, val_idx = [], []
        for idx_in_pool in fold["train_indices"]:
            row = pool[idx_in_pool]
            rel = row["file"].replace("\\", "/")
            ds_i, ds_lbl = rel_to_idx[rel]
            if ds_lbl != int(row["label"]):
                raise ValueError(f"标签不符：{rel}")
            train_idx.append(ds_i)
        for idx_in_pool in fold["val_indices"]:
            row = pool[idx_in_pool]
            rel = row["file"].replace("\\", "/")
            ds_i, ds_lbl = rel_to_idx[rel]
            if ds_lbl != int(row["label"]):
                raise ValueError(f"标签不符：{rel}")
            val_idx.append(ds_i)

        targets = np.asarray(train_ds.targets, dtype=np.int64)
        manifest = {
            "schema": "bach-grouped-cv-fold-v1",
            "data_dir": os.path.abspath(args.data_dir),
            "repeat": int(repeat_idx),
            "repeat_seed": int(rep["seed"]),
            "fold": int(fold_idx),
            "input_size": args.input_size,
            "grouping": cv_manifest["grouping"],
            "class_to_idx": train_ds.class_to_idx,
            "train": [pool[i] for i in fold["train_indices"]],
            "val": [pool[i] for i in fold["val_indices"]],
        }
        os.makedirs(args.ckpt_dir, exist_ok=True)
        split_path = os.path.join(args.ckpt_dir, "split.json")
        if os.path.exists(split_path):
            with open(split_path, encoding="utf-8") as f:
                if json.load(f) != manifest:
                    raise ValueError("已有 split.json 与当前 CV 折不符，拒绝覆盖。")
        else:
            write_new_json(split_path, manifest)

        train_subset = Subset(train_ds, train_idx)
        val_subset = Subset(eval_ds, val_idx)
        train_subset.targets = targets[train_idx]
        loader_kw = dict(
            batch_size=args.batch_size,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
        )
        train_loader = DataLoader(train_subset, shuffle=True, **loader_kw)
        val_loader = DataLoader(val_subset, shuffle=False, **loader_kw)
        args.class_names = train.class_names(train_ds)
        args.class_labels = train_ds.classes
        args.val_pids = [os.path.splitext(os.path.basename(train_ds.samples[i][0]))[0] for i in val_idx]
        args.test_pids = None
        args.split_file = os.path.abspath(split_path)
        args.bach_split = manifest
        return train_loader, val_loader, None

    return _patched_get_bach_whole_dataloaders


def build_r_args(cv_manifest, fold_dir, seed, workers=2, epochs=50, init_from=SOURCE_028_PATH):
    fold_dir = Path(fold_dir)
    attempt = 0
    while (fold_dir / f"train_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_file = fold_dir / f"train_attempt_{attempt:03d}.log"
    metrics_file = fold_dir / "metrics.csv"
    argv = [
        "--num-classes", "4",
        "--data-layout", "bach-whole",
        "--data-dir", cv_manifest["data_dir"],
        "--ckpt-dir", str(fold_dir),
        "--log-file", str(log_file),
        "--metrics-file", str(metrics_file),
        "--pred-file", str(fold_dir / "val_predictions.csv"),
        "--model-variant", "fusion",
        "--input-size", "384",
        "--resize-mode", "stretch",
        "--epochs", str(epochs),
        "--batch-size", "16",
        "--lr", "2e-5",
        "--min-lr", "2e-6",
        "--weight-decay", "1e-4",
        "--vit-lr-scale", "1.0",
        "--label-smoothing", "0.0",
        "--warmup-epochs", "0",
        "--mixup", "0.0",
        "--cutmix", "0.0",
        "--ema-decay", "0.0",
        "--class-weights", "none",
        "--amp",
        "--no-tta",
        "--workers", str(workers),
        "--seed", str(seed),
        "--no-pretrained",
        "--validation-only",
    ]
    last_ckpt = fold_dir / "last.pt"
    if last_ckpt.is_file():
        argv.extend(["--resume", str(last_ckpt)])
    else:
        argv.extend(["--init-from", str(init_from)])
    with patch.object(sys, "argv", ["train.py"] + argv):
        return train.parse_args()


def summarize_repeat_oof(cv_manifest, repeat_idx, output_root):
    """汇总一个 repeat 全部 5 折的 val_predictions.csv，计算全量 320 张 OOF 指标。"""
    rep = cv_manifest["repeats"][repeat_idx]
    pool = cv_manifest["pool"]
    stem_to_pool_idx = {Path(r["file"]).stem: i for i, r in enumerate(pool)}
    n = len(pool)
    oof_probs = np.zeros((n, 4), dtype=np.float64)
    oof_preds = np.full(n, -1, dtype=np.int64)
    covered = np.zeros(n, dtype=bool)
    y_true = np.array([int(r["label"]) for r in pool], dtype=np.int64)

    for fold in rep["folds"]:
        f_idx = fold["fold"]
        pred_csv = Path(output_root) / f"rep{repeat_idx}_fold{f_idx}" / "val_predictions.csv"
        if not pred_csv.is_file():
            raise FileNotFoundError(f"缺少折预测文件：{pred_csv}")
        with pred_csv.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if len(header) < 10 or header[1] != "pid" or header[2] != "true" or header[4] != "pred":
                raise ValueError(f"意外的 val_predictions.csv 表头：{header}")
            for row in reader:
                pid = row[1]
                pi = stem_to_pool_idx[pid]
                if int(row[2]) != y_true[pi]:
                    raise ValueError(f"真值标签不符：{pid}")
                probs = [float(row[6]), float(row[7]), float(row[8]), float(row[9])]
                oof_probs[pi] = probs
                oof_preds[pi] = int(row[4])
                covered[pi] = True

    if not covered.all():
        raise ValueError(f"OOF 未覆盖全部 320 张，仅覆盖 {int(covered.sum())} 张。")
    metrics = compute_oof_metrics(y_true, oof_probs, oof_preds)
    out_json = Path(output_root) / f"rep{repeat_idx}_oof_summary.json"
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez(Path(output_root) / f"rep{repeat_idx}_oof_probs.npz", probs=oof_probs, preds=oof_preds, y_true=y_true)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--output-root", default=".scratch/cv-5x3-20261214/baseline_r")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--init-from", default=SOURCE_028_PATH)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    cv_manifest = json.loads(Path(args.cv_manifest).read_text(encoding="utf-8"))
    if args.summarize_only:
        m = summarize_repeat_oof(cv_manifest, args.repeat, args.output_root)
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return

    if args.init_from == SOURCE_028_PATH:
        actual_028 = file_sha256(SOURCE_028_PATH)
        if actual_028 != SOURCE_028_SHA256:
            raise ValueError(f"028 权重 SHA256 异常：{actual_028}")
    elif not Path(args.init_from).is_file():
        raise FileNotFoundError(f"缺少初始化权重：{args.init_from}")

    for f_idx in args.folds:
        fold_dir = Path(args.output_root) / f"rep{args.repeat}_fold{f_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        r_args = build_r_args(
            cv_manifest, fold_dir, seed=args.seed, workers=args.workers,
            epochs=args.epochs, init_from=args.init_from,
        )
        patched_loader = make_cv_fold_dataloaders(cv_manifest, args.repeat, f_idx)
        print(f"=== Running R CV baseline repeat={args.repeat} fold={f_idx} -> {fold_dir} ===", flush=True)
        with patch.object(train, "get_bach_whole_dataloaders", side_effect=patched_loader):
            train.run_training(r_args)

    if sorted(args.folds) == [0, 1, 2, 3, 4]:
        m = summarize_repeat_oof(cv_manifest, args.repeat, args.output_root)
        print("=== Repeat OOF Summary ===")
        print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

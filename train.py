# -*- coding: utf-8 -*-
"""病理图像分类 —— 训练 / 断点续训 / 测试脚本

模型：SqueezeNetSEMauto + MobileViT-XXS 复合模型（见 model.py），支持任意类别数。
数据集：默认读取 train/ 与 val/ 或 test/；--data-layout bach-whole 则读取
官方根目录下的 Photos/，在 400 张原图内分层划分 train/val[/test]；
--data-layout bracs 按 BRACS_pre2048 官方 train/val/test 三划分读取，
标签显式映射到 BACH 索引，来源分组为 WSI 编号。

依赖：torch, torchvision, timm, numpy

运行示例：
    python train.py --data-dir BACH/BACH --num-classes 4 --epochs 50 --batch-size 64

断点续训：默认自动从 --ckpt-dir/last.pt 恢复；日志写入 train.log 与 metrics.csv。
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from model import SqueezeNetSEMautoMobileViT
from model_factory import (build_model as build_configured_model, model_metadata,
                           validate_paper_options, PAPER_VARIANTS, MODEL_VARIANTS,
                           INITIALIZATION_VARIANTS, AUDITED_VARIANTS,
                           MULTIVIEW_VARIANTS, PRETRAINED_AUDITED_VARIANTS)
from pathlib import Path
from bach_patient_split import build_patient_split
from experiment_io import atomic_write, exclusive_lock, file_sha256, write_new_json
from split_identity import partition_sha256, validate_partition_reference
from image_preprocessing import resize_transform, preprocessing_metadata, GlobalLocalTransform
from stain_augmentation import StainJitter
from source_weighting import (SourceWeightedLoss, WeightedSubset,
                              compute_source_weights, group_counts,
                              pick_group_key, summarize_by_group,
                              weights_sha256)
import experiment_contract as ec

try:
    from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
    _HAS_SKLEARN = True
except ImportError:  # noqa: BLE001
    _HAS_SKLEARN = False

_CLASS_ZH = {
    "benign": "良性", "insitu": "原位癌", "invasive": "浸润癌", "normal": "正常",
    "0": "良性", "1": "恶性",  # 兼容旧的二分类数字目录
}
# BACH 四类严重度序（二次加权 kappa QWK 用）：
# 正常(0) < 良性(1) < 原位癌(2) < 浸润癌(3)
# 而 ImageFolder 索引为 良性=0, 原位癌=1, 浸润癌=2, 正常=3，故 索引→严重度 = [1,2,3,0]
BACH_ORDINAL_RANKS = [1, 2, 3, 0]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# BRACS 官方目录 → BACH 标签索引（BACH ImageFolder：Benign=0/InSitu=1/Invasive=2/Normal=3）。
# 必须显式映射：BRACS 目录按名排序会得到 N=0/PB=1/DCIS=2/IC=3，与 BACH 索引不一致。
BRACS_CLASS_TO_BACH = {"0_N": 3, "1_PB": 0, "5_DCIS": 1, "6_IC": 2}
BRACS_SUBTYPE = {"0_N": "N", "1_PB": "PB", "5_DCIS": "DCIS", "6_IC": "IC"}
# 官方命名 BRACS_<WSI编号>_<亚型>_<ROI序号>.png；WSI 编号即来源分组单位。
BRACS_FILENAME = re.compile(r"BRACS_(\d+)_(N|PB|DCIS|IC)_(\d+)\.png")


def class_names(dataset):
    """由数据集目录名生成 {索引: 显示名}，未知类名回退为原目录名。"""
    return {i: _CLASS_ZH.get(str(c).lower(), c)
            for i, c in enumerate(dataset.classes)}


def extract_source_id(path, scheme="dataset_split"):
    """从 patch 文件名提取来源（切片/患者）id。

    三套历史命名，scheme 必须与文件名格式匹配（用错会静默泄漏）：
    - "bach"：{slide}_{x}_{y}.png，来源 id 是第 1 段（如 b001_0_112.png → b001）；
    - "dataset_split"：{class}_{idx}_{pid}_idx5_x{X}_y{Y}_class{C}.png，来源 id 是第 3 段；
    - "bracs"：BRACS_{WSI}_{亚型}_{ROI}.png，来源 id 是 WSI 编号。
    调用方随后必须用 validate_source_grouping 校验分组是否有效。
    """
    parts = os.path.basename(path).split("_")
    if scheme == "bach":
        return parts[0]
    if scheme == "dataset_split":
        return parts[2]
    if scheme == "bracs":
        match = BRACS_FILENAME.fullmatch(os.path.basename(path))
        if not match:
            raise ValueError(f"文件名不符合 BRACS 命名：{path}")
        return match[1]
    raise ValueError(f"未知 --pid-scheme: {scheme}")


def validate_source_grouping(pids, labels, logger=None):
    """校验来源分组有效，防止 scheme 用错导致静默数据泄漏。

    两种失败模式：
    - 唯一来源数接近样本数 → 每个 patch 被当成独立来源（如对 BACH 误用 dataset_split）；
    - 同一来源 id 出现在多个类别（如对 dataset_split 误用 bach）。
    返回 (n_sources, n_samples)。
    """
    pids = np.asarray(pids)
    labels = np.asarray(labels)
    n_samples = len(pids)
    uniq, first_idx, inverse = np.unique(
        pids, return_index=True, return_inverse=True)
    n_sources = len(uniq)
    if n_samples > 1 and n_sources / n_samples > 0.5:
        raise ValueError(
            f"来源分组疑似失效：唯一来源数 {n_sources} 接近样本数 {n_samples}。"
            f"请检查 --pid-scheme 是否与文件名格式匹配。")
    first_label = labels[first_idx]
    if not np.array_equal(labels, first_label[inverse]):
        raise ValueError(
            "同一来源 id 出现在多个类别：分组或标注有误，请检查 --pid-scheme。")
    msg = f"来源分组校验通过：{n_sources} 个来源 / {n_samples} 个 patch"
    if logger is not None:
        logger.log(msg)
    else:
        print(msg, flush=True)
    return n_sources, n_samples


# ---------------------------------------------------------------------------
# DataLoader：针对当前 dataset_split 目录结构（train/{0,1}、test/{0,1}）
# 更换数据集时：保持「每个类一个子目录」的结构，只改 --data-dir 即可
# ---------------------------------------------------------------------------
def get_dataloaders(args):
    """构建 train / val / test 三个 DataLoader（ImageFolder 约定：每个类一个子目录）。

    - train：从 --data-dir/train 读入，再按【来源 id 分组】分层划出 --val-ratio
      比例作为模型选择的 val（分组划分，同一来源的 patch 不会跨子集）；
    - test：优先用 --data-dir/val，其次 --data-dir/test，作为最终评估的独立测试集；
    - 若两者都不存在，test_loader 为 None（最终评估会退回用 val）。
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_transform = transforms.Compose([
        resize_transform(args.input_size, getattr(args, 'resize_mode', 'stretch')),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        resize_transform(args.input_size, getattr(args, 'resize_mode', 'stretch')),
        transforms.ToTensor(),
        normalize,
    ])

    # 染色增强只进训练管线，插在几何变换后、ColorJitter 前；val/test 不受影响。
    # prob=0 时不构建 StainJitter，旧基线的随机流与行为完全不变。
    if getattr(args, "stain_aug_prob", 0.0) > 0:
        jitter_idx = next((i for i, t in enumerate(train_transform.transforms)
                           if isinstance(t, transforms.ColorJitter)), None)
        if jitter_idx is None:
            raise ValueError("染色增强需要 ColorJitter 锚点（应插在其之前）。")
        train_transform.transforms.insert(jitter_idx, StainJitter(
            prob=args.stain_aug_prob, h_lo=args.stain_h_lo, h_hi=args.stain_h_hi,
            e_lo=args.stain_e_lo, e_hi=args.stain_e_hi))

    if args.data_layout == "bracs":
        return get_bracs_dataloaders(args, train_transform, eval_transform)

    if args.data_layout == "bach-whole":
        # 整图仅做 90 度倍数旋转，避免任意角度旋转截掉组织边角。
        train_transform.transforms[3] = transforms.RandomChoice([
            transforms.RandomRotation((angle, angle)) for angle in (0, 90, 180, 270)
        ])
        if args.model_variant in MULTIVIEW_VARIANTS:
            train_transform = GlobalLocalTransform(train_transform)
            eval_transform = GlobalLocalTransform(eval_transform)
        return get_bach_whole_dataloaders(args, train_transform, eval_transform)

    train_ds = datasets.ImageFolder(
        os.path.join(args.data_dir, "train"), transform=train_transform)

    if len(train_ds.classes) != args.num_classes:
        raise ValueError(
            f"--num-classes={args.num_classes}，但数据目录实际有 "
            f"{len(train_ds.classes)} 个类：{train_ds.classes}")

    # 最终测试集：优先 val/，其次 test/
    held_root = None
    for name in ("val", "test"):
        p = os.path.join(args.data_dir, name)
        if os.path.isdir(p):
            held_root = p
            break

    # 按来源 id 分组 + 按类别分层，从 train 划出模型选择的 val
    samples = train_ds.samples  # [(path, label), ...]
    targets = np.asarray(train_ds.targets, dtype=np.int64)
    pids = np.array([extract_source_id(p, args.pid_scheme) for p, _ in samples])
    validate_source_grouping(pids, targets)
    rng = np.random.default_rng(args.seed)
    val_idx = []
    for c in range(args.num_classes):
        pids_c = np.unique(pids[targets == c])
        rng.shuffle(pids_c)
        n_val = max(1, int(len(pids_c) * args.val_ratio))
        val_pids = set(pids_c[:n_val])
        val_idx.extend(i for i, pid in enumerate(pids) if pid in val_pids)
    val_set = set(val_idx)
    train_idx = [i for i in range(len(samples)) if i not in val_set]

    # 训练集与最终测试集之间的来源重叠检查（按 类别+id 判重——id 编号在
    # 类别间会重复，跨类的同号 id 是不同患者，不算泄漏）：预切分的 test 若与
    # train 共享同一来源的 patch，测试指标仍会虚高（需按 id 重切 test 修复）
    if held_root is not None:
        held_tmp = datasets.ImageFolder(held_root)
        train_keys = set(zip(targets.tolist(), pids.tolist()))
        held_keys = {(lbl, extract_source_id(p, args.pid_scheme))
                     for p, lbl in held_tmp.samples}
        n_overlap = len(held_keys & train_keys)
        if n_overlap:
            # 2026-10-29 从告警升级为拒绝：同来源跨 train/test 会让测试指标
            # 系统性虚高（001 的教训），必须按来源 id 重切 test 后才能使用。
            raise ValueError(
                f"train 与 {held_root} 有 {n_overlap} 个同类相同来源 id，"
                "存在数据泄漏，测试指标不可信；拒绝继续。请按来源 id 重切 test。")

    train_subset = Subset(train_ds, train_idx)
    # 验证集必须使用与测试一致的固定预处理：共享 train_ds 的随机增强会让
    # 同一张验证图片每次读取结果不同，选模指标不可复现。
    # ImageFolder 的样本枚举顺序确定（类别与文件名排序），索引可直接复用。
    val_ds = datasets.ImageFolder(
        os.path.join(args.data_dir, "train"), transform=eval_transform)
    if [p for p, _ in val_ds.samples] != [p for p, _ in train_ds.samples]:
        raise ValueError("验证集重建的样本顺序与训练集不一致，拒绝用错位索引划分。")
    val_subset = Subset(val_ds, val_idx)
    # 挂上子集标签，供 parse_class_weights 瞬时计算类别权重
    train_subset.targets = targets[np.asarray(train_idx, dtype=np.int64)]

    loader_kw = dict(num_workers=args.workers, pin_memory=True,
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False, **loader_kw)

    test_loader = None
    if held_root is not None:
        held_ds = datasets.ImageFolder(held_root, transform=eval_transform)
        test_loader = DataLoader(
            held_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    # 保存类别名与切片级聚合所需的来源 id（顺序与对应 DataLoader 的样本一致）
    args.class_names = class_names(train_ds)
    args.val_pids = pids[np.asarray(val_idx, dtype=np.int64)]
    args.test_pids = (np.array([extract_source_id(p, args.pid_scheme)
                                for p, _ in held_ds.samples])
                      if held_root is not None else None)
    return train_loader, val_loader, test_loader


def get_bach_whole_dataloaders(args, train_transform, eval_transform):
    """读取 BACH 原图；分层固定划分，val/test 均使用确定性预处理。"""
    if (args.num_classes != 4 or not 0 < args.val_ratio < 1
            or not 0 <= args.test_ratio < 1
            or args.val_ratio + args.test_ratio >= 1):
        raise ValueError("BACH 整图要求四分类，val-ratio > 0、test-ratio >= 0，且两者之和 < 1。")
    photos_root = os.path.join(args.data_dir, "Photos")
    train_ds = datasets.ImageFolder(photos_root, transform=train_transform)
    eval_ds = datasets.ImageFolder(photos_root, transform=eval_transform)
    expected_classes = ["Benign", "InSitu", "Invasive", "Normal"]
    if train_ds.classes != expected_classes:
        raise ValueError(f"BACH 整图类别应为 {expected_classes}，实际为 {train_ds.classes}")

    gt_path = os.path.join(photos_root, "microscopy_ground_truth.csv")
    with open(gt_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) != 400 or any(len(row) != 2 for row in rows):
        raise ValueError("BACH microscopy_ground_truth.csv 应包含 400 行文件名、类别标注。")
    ground_truth = dict(rows)
    filenames = [os.path.basename(path) for path, _ in train_ds.samples]
    if len(ground_truth) != 400 or len(set(filenames)) != len(filenames):
        raise ValueError("BACH 标注或原图文件名存在重复。")
    if set(filenames) != set(ground_truth):
        missing = sorted(set(ground_truth) - set(filenames))
        extra = sorted(set(filenames) - set(ground_truth))
        raise ValueError(f"BACH 原图与标注不一致：缺失 {missing}，多余 {extra}")
    for path, label in train_ds.samples:
        if ground_truth[os.path.basename(path)] != train_ds.classes[label]:
            raise ValueError(f"图片类别目录与 CSV 不一致：{path}")

    targets = np.asarray(train_ds.targets, dtype=np.int64)
    counts = np.bincount(targets, minlength=4)
    if counts.tolist() != [100, 100, 100, 100]:
        raise ValueError(f"BACH 整图应每类 100 张，实际 {counts.tolist()}")
    split_seed = args.seed if getattr(args, "split_seed", None) is None else args.split_seed
    patients = group_ids = None
    grouping_info = {}
    if args.patient_map:
        split_indices, patients, group_ids, grouping_info = build_patient_split(
            filenames, targets, train_ds.class_to_idx, args.patient_map,
            args.val_ratio, args.test_ratio, split_seed, args.unknown_patient_policy)
        train_idx, val_idx, test_idx = split_indices
    else:
        rng = np.random.default_rng(split_seed)
        val_idx, test_idx = [], []
        for label in range(4):
            indices = np.flatnonzero(targets == label)
            rng.shuffle(indices)
            n_val = min(len(indices) - 1, max(1, int(len(indices) * args.val_ratio)))
            n_test = max(1, int(len(indices) * args.test_ratio)) if args.test_ratio else 0
            if n_val + n_test >= len(indices):
                raise ValueError("取整后训练图片不足，请减小验证或测试比例。")
            val_idx.extend(indices[:n_val].tolist())
            test_idx.extend(indices[n_val:n_val + n_test].tolist())
        val_idx.sort()
        test_idx.sort()
        held_set = set(val_idx) | set(test_idx)
        train_idx = [i for i in range(len(train_ds)) if i not in held_set]

    # 一张原图本身就是一个样本；不能调用针对多 patch 来源的比例检查。
    # 缺少患者映射时，只能保证原图互斥，不能声称是患者级独立划分。
    def records(indices):
        rows = []
        for i in indices:
            row = {"file": os.path.relpath(train_ds.samples[i][0], photos_root),
                   "label": int(targets[i]),
                   "source_id": os.path.splitext(filenames[i])[0]}
            if patients is not None:
                row.update(patient_id=patients[i], group_id=group_ids[i])
            rows.append(row)
        return rows

    manifest = {"data_dir": os.path.abspath(args.data_dir),
                "seed": split_seed, "val_ratio": args.val_ratio,
                "input_size": args.input_size,
                "grouping": "source_image; patient mapping unavailable",
                "class_to_idx": train_ds.class_to_idx,
                "train": records(train_idx), "val": records(val_idx)}
    manifest.update(grouping_info)
    # test_ratio=0 时保持旧实验的清单格式和划分完全不变，允许原实验续训。
    if test_idx:
        manifest.update(test_ratio=args.test_ratio, test=records(test_idx))
    if getattr(args, "split_reference", ""):
        with open(args.split_reference, encoding="utf-8") as f:
            if json.load(f) != manifest:
                raise ValueError("实际划分与冻结的 --split-reference 不一致；禁止继续实验。")
    if getattr(args, 'partition_reference', ''):
        with open(args.partition_reference, encoding='utf-8') as stream:
            validate_partition_reference(manifest, json.load(stream))
        args.partition_sha256 = partition_sha256(manifest)
        args.partition_reference_sha256 = file_sha256(args.partition_reference)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    split_path = os.path.join(args.ckpt_dir, "split.json")
    if os.path.exists(split_path):
        with open(split_path, encoding="utf-8") as f:
            if json.load(f) != manifest:
                raise ValueError("整图数据或划分与已有 split.json 不一致，请使用新的实验目录。")
    else:
        written = write_new_json(split_path, manifest)
        if os.path.abspath(written) != os.path.abspath(split_path):
            raise ValueError("其他进程已创建划分清单；请核对实验目录后重试。")

    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(eval_ds, val_idx)
    train_subset.targets = targets[train_idx]
    if getattr(args, "source_weight_alpha", 0.0) > 0:
        # 逐图损失权重：由冻结清单确定性计算，采样与顺序完全不变。
        group_key = pick_group_key(manifest["train"])
        sw = compute_source_weights(manifest["train"],
                                    args.source_weight_alpha, group_key)
        args.source_weights_sha256 = weights_sha256(sw)
        train_subset = WeightedSubset(train_subset, sw)
        counts = group_counts(manifest["train"], group_key)
        totals = summarize_by_group(manifest["train"], sw, group_key)
        multi = sorted(((int(label), g, n, totals[(int(label), g)])
                        for (label, gs) in counts.items()
                        for g, n in gs.items() if n > 1),
                       key=lambda t: -t[2])
        print(f"[来源加权] alpha={args.source_weight_alpha}，分组字段={group_key}；"
              f"多图来源 张数→等效权重："
              + ", ".join(f"类{c}/{g}:{n}→{w:.2f}" for c, g, n, w in multi[:10])
              + ("…" if len(multi) > 10 else ""), flush=True)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_subset, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kw)
    test_loader = (DataLoader(Subset(eval_ds, test_idx), shuffle=False, **loader_kw)
                   if test_idx else None)
    args.class_names = class_names(train_ds)
    args.class_labels = train_ds.classes
    args.val_pids = [os.path.splitext(filenames[i])[0] for i in val_idx]
    args.test_pids = ([os.path.splitext(filenames[i])[0] for i in test_idx]
                      if test_idx else None)
    args.split_file = os.path.abspath(split_path)
    # 将实际划分嵌入 checkpoint，恢复时逐项比对，防止混用旧实验权重。
    if test_idx or args.patient_map:
        args.bach_split = manifest
    print(f"整图划分：train={len(train_idx)}，val={len(val_idx)}，test={len(test_idx)}；"
          f"每类训练 {np.bincount(targets[train_idx], minlength=4).tolist()}，"
          f"验证 {np.bincount(targets[val_idx], minlength=4).tolist()}，"
          f"测试 {np.bincount(targets[test_idx], minlength=4).tolist()}。", flush=True)
    if args.patient_map:
        print("[分组] 已知患者整体划分，跨集合患者数为 0；未知图片逐张独立是额外假设。", flush=True)
        print(f"[分组数量] {json.dumps(grouping_info['group_counts'], ensure_ascii=False)}", flush=True)
    else:
        print("[说明] 按原图划分；未提供患者映射，不能保证同患者不同原图不跨子集。", flush=True)
    return train_loader, val_loader, test_loader


class ManifestImageDataset(Dataset):
    """固定清单图像集：每项 (路径, 标签, 来源 id)；不依赖目录排序决定标签索引。"""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
        self.targets = [int(label) for _, label, _ in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label, _ = self.items[index]
        return self.transform(datasets.folder.default_loader(path)), int(label)


def get_bracs_dataloaders(args, train_transform, eval_transform):
    """按 BRACS 官方 train/val/test 三划分读取（如 BRACS_pre2048/）。

    语义：train 全部用于训练；val 用于模型选择；test 只在训练结束后评估一次。
    不做任何重新划分——官方划分本身按患者隔离（患者对应表本地未取证，WSI 级
    互斥不等同于患者级互斥，此限制写入清单 grouping 字段）。
    标签用 BRACS_CLASS_TO_BACH 显式映射到 BACH 索引；同一 WSI 在同一划分内
    含多个类别的 ROI 是合法的（139 个 WSI 跨类），但同一 WSI 跨划分出现即按
    数据泄漏直接报错。validate_source_grouping 的「同源多类即报错」规则不适
    用本布局，故不走该函数，改为逐文件命名校验 + 跨划分 WSI 互斥校验。
    """
    if args.num_classes != 4:
        raise ValueError("bracs 布局要求 --num-classes 4。")
    roots = {}
    for name in ("train", "val", "test"):
        p = os.path.join(args.data_dir, name)
        if not os.path.isdir(p):
            raise ValueError(f"bracs 布局要求 {p} 存在（官方三划分）。")
        roots[name] = p

    items_by_split = {}
    wsi_by_split = {}
    for name, root in roots.items():
        folders = sorted(entry for entry in os.listdir(root)
                         if os.path.isdir(os.path.join(root, entry)))
        if folders != sorted(BRACS_CLASS_TO_BACH):
            raise ValueError(f"{root} 的类别目录应恰为 {sorted(BRACS_CLASS_TO_BACH)}，"
                             f"实际为 {folders}")
        items = []
        for folder in sorted(BRACS_CLASS_TO_BACH):
            label = BRACS_CLASS_TO_BACH[folder]
            folder_root = os.path.join(root, folder)
            for fn in sorted(os.listdir(folder_root)):
                match = BRACS_FILENAME.fullmatch(fn)
                if not match:
                    raise ValueError(f"文件名不符合 BRACS 命名：{folder}/{fn}")
                if match[2] != BRACS_SUBTYPE[folder]:
                    raise ValueError(f"文件名亚型与类别目录不一致：{folder}/{fn}")
                items.append((os.path.join(folder_root, fn), label, match[1]))
        if not items:
            raise ValueError(f"{root} 中没有图片。")
        items_by_split[name] = items
        wsi_by_split[name] = {pid for _, _, pid in items}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(wsi_by_split[a] & wsi_by_split[b])
        if overlap:
            raise ValueError(f"同一 WSI 跨划分（数据泄漏）：{a}/{b} 共 {len(overlap)} 个，"
                             f"例如 {overlap[:5]}")

    wsi_classes = {}
    for _, label, pid in items_by_split["train"]:
        wsi_classes.setdefault(pid, set()).add(label)
    n_multi_class = sum(len(v) > 1 for v in wsi_classes.values())

    def records(items):
        return [{"file": os.path.relpath(path, args.data_dir).replace("\\", "/"),
                 "label": int(label), "source_id": pid}
                for path, label, pid in items]

    manifest = {"data_dir": os.path.abspath(args.data_dir),
                "layout": "bracs", "input_size": args.input_size,
                "grouping": "wsi_id; patient mapping unavailable",
                "class_to_idx": dict(BRACS_CLASS_TO_BACH),
                "train": records(items_by_split["train"]),
                "val": records(items_by_split["val"]),
                "test": records(items_by_split["test"])}
    if args.split_reference:
        with open(args.split_reference, encoding="utf-8") as f:
            if json.load(f) != manifest:
                raise ValueError("实际划分与冻结的 --split-reference 不一致；禁止继续实验。")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    split_path = os.path.join(args.ckpt_dir, "split.json")
    if os.path.exists(split_path):
        with open(split_path, encoding="utf-8") as f:
            if json.load(f) != manifest:
                raise ValueError("数据或划分与已有 split.json 不一致，请使用新的实验目录。")
    else:
        written = write_new_json(split_path, manifest)
        if os.path.abspath(written) != os.path.abspath(split_path):
            raise ValueError("其他进程已创建划分清单；请核对实验目录后重试。")

    train_ds = ManifestImageDataset(items_by_split["train"], train_transform)
    val_ds = ManifestImageDataset(items_by_split["val"], eval_transform)
    test_ds = ManifestImageDataset(items_by_split["test"], eval_transform)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    args.class_names = {0: "良性", 1: "原位癌", 2: "浸润癌", 3: "正常"}
    args.class_labels = ["Benign", "InSitu", "Invasive", "Normal"]
    args.val_pids = np.array([pid for _, _, pid in items_by_split["val"]])
    args.test_pids = np.array([pid for _, _, pid in items_by_split["test"]])
    args.split_file = os.path.abspath(split_path)
    # 复用 bach_split 字段做续训校验：checkpoint 必须与本次冻结清单一致。
    args.bach_split = manifest
    counts = {name: np.bincount([label for _, label, _ in items],
                                minlength=4).tolist()
              for name, items in items_by_split.items()}
    print(f"BRACS 官方划分：train={len(items_by_split['train'])}，"
          f"val={len(items_by_split['val'])}，test={len(items_by_split['test'])}；"
          f"每类 [良性,原位癌,浸润癌,正常] {json.dumps(counts, ensure_ascii=False)}；"
          f"train 含 {len(wsi_classes)} 个 WSI，其中 {n_multi_class} 个跨类别（合法）。",
          flush=True)
    return train_loader, val_loader, test_loader


class UnlabeledImageDataset(Dataset):
    """平铺的独立测试图片；不构造虚假的真实标签。"""

    def __init__(self, root, transform):
        self.transform = transform
        self.paths = [os.path.join(root, name) for name in os.listdir(root)
                      if name.lower().endswith((".tif", ".tiff"))]
        expected = {f"test{i}.tif" for i in range(100)}
        if {os.path.basename(path) for path in self.paths} != expected:
            raise ValueError("BACH 独立测试目录应包含 test0.tif～test99.tif 共 100 张。")
        self.paths.sort(key=lambda path: int(os.path.splitext(os.path.basename(path))[0][4:]))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        return self.transform(datasets.folder.default_loader(path)), os.path.basename(path)


@torch.no_grad()
def save_unlabeled_predictions(model, args, device, logger):
    """对无标签的 100 张独立图片预测，只保存文件名、类别和概率。"""
    if not args.unlabeled_test_dir:
        return
    if not args.unlabeled_pred_file:
        raise ValueError("使用独立无标签测试集时必须提供 --unlabeled-pred-file。")
    tf = transforms.Compose([
        resize_transform(args.input_size, getattr(args, 'resize_mode', 'stretch')),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if args.model_variant in MULTIVIEW_VARIANTS:
        tf = GlobalLocalTransform(tf)
    dataset = UnlabeledImageDataset(args.unlabeled_test_dir, tf)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    model.eval()
    with open(args.unlabeled_pred_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "pred", "pred_label"] +
                        [f"p_{label}" for label in args.class_labels])
        for images, names in loader:
            probs = torch.softmax(model(images.to(device)).float(), dim=1).cpu().numpy()
            for name, prob in zip(names, probs):
                pred = int(prob.argmax())
                writer.writerow([name, pred, args.class_labels[pred]] +
                                [f"{p:.8f}" for p in prob])
    logger.log(f"独立测试集 {len(dataset)} 张预测已写入 {args.unlabeled_pred_file}；"
               "未提供真实标签，不计算测试准确率/AUC/F1。")


# ---------------------------------------------------------------------------
# 日志与工具
# ---------------------------------------------------------------------------
class Logger:
    """同时输出到控制台与日志文件（追加模式）。"""

    def __init__(self, log_file):
        self.log_file = log_file
        if log_file:
            d = os.path.dirname(log_file)
            if d:
                os.makedirs(d, exist_ok=True)

    def log(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def resolve_attempt_log_path(log_file):
    """每次启动使用独立日志文件（仓库约定：训练日志永久保留、禁止追加合并）。

    文件不存在 → 用原名（该实验的首次启动）；已存在 → 顺延
    <stem>_attempt002.log、_attempt003.log …。历史日志一律原样保留，
    续训启动也会另起新文件，日志文件即"尝试"台账。"""
    if not log_file or not os.path.exists(log_file):
        return log_file
    d, base = os.path.split(log_file)
    stem, ext = os.path.splitext(base)
    index = 2
    while True:
        candidate = os.path.join(d, f"{stem}_attempt{index:03d}{ext}")
        if not os.path.exists(candidate):
            return candidate
        index += 1


def roc_auc(y_true, y_score):
    """二分类 ROC-AUC（Mann-Whitney U，带 tie 处理，无需 sklearn）。"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    neg_sorted = np.sort(neg)
    less = np.searchsorted(neg_sorted, pos, side="left")   # neg < pos
    eq = np.searchsorted(neg_sorted, pos, side="right") - less  # neg == pos
    return float((less.sum() + 0.5 * eq.sum()) / (len(pos) * len(neg)))


def compute_metrics(labels, probs, ordinal_ranks=None):
    """由标签与 softmax 概率计算分类指标。probs 形状 [N, C]。

    ordinal_ranks：类别索引→严重度序的映射（长度 C），影响 QWK 与 mae；
    为 None 时按索引序（0<1<2<...）。BACH 四分类应传 BACH_ORDINAL_RANKS。
    返回 dict 含 mae：预测与真值的平均严重度档距（序数距离，0=全对）。
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    preds = probs.argmax(axis=1)
    n_classes = probs.shape[1]

    acc = float((preds == labels).mean())

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    # 敏感度 = 召回率；特异度 = TN/(TN+FP)，逐类
    total = cm.sum()
    tn = total - tp - fp - fn
    sensitivity = recall
    specificity = tn / np.maximum(tn + fp, 1)

    # 序数距离 MAE：预测与真值的平均严重度档距（0=全对；越大错得越远）。
    # 不依赖 sklearn，单类样本也可计算（QWK 在单类时退化）。
    if ordinal_ranks is not None:
        rank_l = np.asarray([ordinal_ranks[int(x)] for x in labels], dtype=np.float64)
        rank_p = np.asarray([ordinal_ranks[int(x)] for x in preds], dtype=np.float64)
    else:
        rank_l = labels.astype(np.float64)
        rank_p = preds.astype(np.float64)
    mae = float(np.abs(rank_p - rank_l).mean()) if len(labels) else float("nan")

    # 有序/一致性指标：QWK（二次加权）、Cohen's kappa、MCC
    if _HAS_SKLEARN and len(set(labels.tolist())) > 1:
        try:
            if ordinal_ranks is not None:
                ql = np.asarray([ordinal_ranks[int(x)] for x in labels])
                qp = np.asarray([ordinal_ranks[int(x)] for x in preds])
            else:
                ql, qp = labels, preds
            qwk = float(cohen_kappa_score(ql, qp, weights="quadratic"))
            kappa = float(cohen_kappa_score(labels, preds))
            mcc = float(matthews_corrcoef(labels, preds))
        except Exception:  # noqa: BLE001
            qwk = kappa = mcc = float("nan")
    else:
        qwk = kappa = mcc = float("nan")

    if n_classes == 2:
        auc = roc_auc(labels, probs[:, 1])
    else:
        # 多分类：one-vs-rest 宏平均 AUC
        aucs = [roc_auc((labels == c).astype(np.int64), probs[:, c])
                for c in range(n_classes)]
        auc = float(np.nanmean(aucs))
    return {
        "acc": acc,
        "cm": cm,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": float(np.mean(f1)),
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "mae": mae,
        "qwk": qwk,
        "kappa": kappa,
        "mcc": mcc,
    }


def format_metrics(name, m, class_names_map):
    """把指标格式化成一段可读文本。"""
    lines = [f"===== {name} ====="]
    lines.append(f"loss      : {m['loss']:.4f}")
    lines.append(f"accuracy  : {m['acc']:.4f}")
    lines.append(f"roc-auc   : {m['auc']:.4f}  (多分类为 one-vs-rest 宏平均)")
    lines.append(f"macro F1  : {m['macro_f1']:.4f}")
    lines.append(f"MAE 错档距离: {m['mae']:.4f}  (预测与真值的平均严重度档距，0=全对)")
    if "mcc" in m:
        lines.append(f"MCC       : {m['mcc']:.4f}")
        lines.append(f"Cohen kappa: {m['kappa']:.4f}")
        lines.append(f"QWK 二次加权 kappa: {m['qwk']:.4f}  (有序敏感，惩罚错档距离)")
    for c in range(len(m["precision"])):
        lines.append(
            f"  {class_names_map.get(c, c)} : precision {m['precision'][c]:.4f}  "
            f"recall(敏感度) {m['recall'][c]:.4f}  specificity {m['specificity'][c]:.4f}  "
            f"f1 {m['f1'][c]:.4f}")
    lines.append("混淆矩阵 (行=真实, 列=预测)：")
    lines.append(str(m["cm"]))
    return "\n".join(lines)


def parse_class_weights(args, train_loader, device, logger):
    """解析类别权重：none / auto / 'w0,w1'。"""
    spec = (args.class_weights or "auto").strip().lower()
    if spec in ("none", ""):
        return None

    if spec == "auto":
        # 优先用 dataset.targets（ImageFolder 自带，无需加载图像，瞬时完成）
        targets = getattr(getattr(train_loader, "dataset", None), "targets", None)
        if targets is not None:
            counts = np.bincount(np.asarray(targets, dtype=np.int64),
                                minlength=args.num_classes).astype(np.float64)
        else:
            logger.log("按训练集类别频率计算类别权重（扫描一遍 train_loader）...")
            counts = np.zeros(args.num_classes, dtype=np.float64)
            for _, labels in train_loader:
                lab = labels.cpu().numpy()
                for c in range(args.num_classes):
                    counts[c] += int((lab == c).sum())
        counts = np.maximum(counts, 1)
        weights = counts.sum() / (args.num_classes * counts)
        weights = weights / weights.sum() * args.num_classes
        logger.log(f"  类别计数 {counts.astype(int).tolist()} -> 权重 "
                   f"{[round(float(w), 4) for w in weights]}")
        return torch.tensor(weights, dtype=torch.float32, device=device)

    # 手动指定，如 --class-weights 0.7,1.5
    try:
        w = [float(x) for x in spec.split(",")]
    except ValueError:
        raise ValueError(f"无法解析 --class-weights '{args.class_weights}'，"
                         f"支持 none / auto / 'w0,w1'")
    if len(w) != args.num_classes:
        raise ValueError(f"--class-weights 需要 {args.num_classes} 个值，"
                         f"得到 {len(w)} 个")
    return torch.tensor(w, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# 训练 / 评估
# ---------------------------------------------------------------------------
def apply_lp_head_stage(model, lp_stage):
    """LP-FT 阶段1：仅 fc 可训练；阶段2 或关闭：全部可训练。返回可训练参数量。"""
    for p in model.parameters():
        p.requires_grad_(not lp_stage)
    if lp_stage:
        for p in model.fc.parameters():
            p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_lp_head_optimizer(model, args):
    """阶段1优化器：仅 fc 参数，常数学习率 lp_head_lr（日程恒为 1）。"""
    optimizer = AdamW(list(model.fc.parameters()), lr=args.lp_head_lr,
                      weight_decay=args.weight_decay)
    return optimizer, LambdaLR(optimizer, lambda ep: 1.0)


def build_stage2_optimizer(model, args, lp_epochs):
    """阶段2：与参照实验同构的分层学习率 + 余弦日程，但相对本阶段起算，
    使解冻后的第 s 轮与参照（epochs-lp_epochs 轮）第 s 轮学习率逐位一致。"""
    vit_params = list(model.vit.parameters()) if model.vit is not None else []
    vit_ids = {id(p) for p in vit_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in vit_ids],
               "lr": args.lr}]
    if vit_params:
        groups.append({"params": vit_params, "lr": args.lr * args.vit_lr_scale})
    optimizer = AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep):
        prog = ep / max(1, args.epochs - lp_epochs)
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

    return optimizer, LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, args,
                    logger, scaler=None, ema=None, lp_head_stage=False):
    """训练一个 epoch。scaler 非 None 时启用混合精度（AMP）；ema 非 None 时每个
    训练步后更新权重滑动平均。lp_head_stage=True（LP-FT 阶段1）时把主干与融合层
    置 eval：冻结 BN 滑动统计并关闭其内部 dropout，只让分类头 fc 参与训练；
    dropout（头前）保持 train。"""
    model.train()
    if lp_head_stage:
        for name in ("cnn", "vit", "fusion_conv", "fusion_bn"):
            module = getattr(model, name, None)
            if module is not None:
                module.eval()
    use_amp = scaler is not None
    amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
               if use_amp else torch.autocast(device_type="cpu", enabled=False))
    total_loss = 0.0
    total = 0
    correct = 0
    t0 = time.time()
    n_batches = len(loader)
    cross_attention = getattr(model, 'cross_attention', None)

    for batch_idx, batch in enumerate(loader):
        images, labels = batch[0], batch[1]
        sample_weights = batch[2] if len(batch) > 2 else None
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mixup / CutMix：按概率对整批混合（与 batch 内 flip(0) 配对，
        # 是常用的朴素实现；loss 用 lam 加权两份监督）
        r = np.random.rand()
        mix_lam, labels_b = None, None
        if args.cutmix > 0 and r < args.cutmix:
            lam0 = float(np.random.beta(1, 1))
            images, labels_b, mix_lam = apply_cutmix(images, labels, lam0)
        elif args.mixup > 0 and r < args.cutmix + args.mixup:
            mix_lam = float(np.random.beta(1, 1))
            images = mix_lam * images + (1 - mix_lam) * images.flip(0)
            labels_b = labels.flip(0)

        optimizer.zero_grad()
        if cross_attention is not None:
            cross_attention.capture_diagnostics = batch_idx == 0
        with amp_ctx:
            logits = model(images)
            if mix_lam is None:
                if sample_weights is not None:
                    loss = criterion(logits, labels,
                                     sample_weights.to(device, non_blocking=True))
                else:
                    loss = criterion(logits, labels)
            else:
                loss = (mix_lam * criterion(logits, labels)
                        + (1 - mix_lam) * criterion(logits, labels_b))
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if ema is not None:
            ema.update(model)
        if cross_attention is not None and batch_idx == 0:
            logger.log(f'  [cross_attention epoch {epoch}] ' + json.dumps(
                cross_attention.diagnostic_summary(), ensure_ascii=False))

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (logits.argmax(1) == labels).sum().item()

        if batch_idx % args.log_every == 0 or batch_idx == n_batches - 1:
            logger.log(
                f"  [epoch {epoch}] batch {batch_idx}/{n_batches}  "
                f"loss {loss.item():.4f}  "
                f"acc {(logits.argmax(1) == labels).float().mean().item():.4f}")

    return total_loss / total, correct / total, time.time() - t0


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """评估并返回 (指标 dict, patch 标签, patch 概率)。后两者供切片级聚合。"""
    model.eval()
    total_loss = 0.0
    total = 0
    all_labels = []
    all_probs = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    m = compute_metrics(labels, probs, ordinal_ranks=BACH_ORDINAL_RANKS)
    m["loss"] = total_loss / total
    return m, labels, probs


@torch.no_grad()
def predict_probs(model, loader, device):
    """单视角推理：返回 (labels, softmax 概率)，供切片级聚合 / 无 TTA 路径。"""
    model.eval()
    all_labels, all_probs = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images).float(), dim=1)
        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def slide_aggregate(pids, labels, probs):
    """仅聚合同一已标注原图的图块；不能用多数票构造 WSI/患者真值。"""
    if not (len(pids) == len(labels) == len(probs)) or not len(labels):
        raise ValueError("来源、标签、概率必须等长且非空。")
    groups = {}
    for pid, lab, prob in zip(pids, labels, probs):
        groups.setdefault(pid, []).append((int(lab), prob))
    sl_labels, sl_probs = [], []
    for pid, items in groups.items():
        labs = [l for l, _ in items]
        if len(set(labs)) != 1:
            raise ValueError(f"来源 {pid} 含多个类别，不能通过多数票构造来源标签。")
        sl_labels.append(labs[0])
        sl_probs.append(np.mean([p for _, p in items], axis=0))
    return np.asarray(sl_labels), np.vstack(sl_probs)


def selection_policy(data_layout):
    """区分预测单位和防泄漏分组单位；保存到 checkpoint 供续训校验。"""
    unit = {"bracs": "roi", "bach-whole": "image", "split": "source"}[data_layout]
    return {"version": 1, "evaluation_unit": unit,
            "metric": "validation_macro_ovr_auc"}


def validation_selection(data_layout, sample_metrics, pids, labels, probs):
    """BRACS 按 ROI、BACH 整图按原图选模；历史图块按单标签来源选模。"""
    if data_layout in ("bracs", "bach-whole"):
        return sample_metrics
    source_labels, source_probs = slide_aggregate(pids, labels, probs)
    return compute_metrics(source_labels, source_probs)


def rand_bbox(h, w, lam):
    """CutMix 随机框：期望框面积占比为 1-lam；中心靠近边界时框会被截断，
    实际面积小于期望，调用方必须按实际面积重算标签权重（见 apply_cutmix）。"""
    cut_h, cut_w = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
    return y1, y2, x1, x2


def apply_cutmix(images, labels, lam):
    """把 flip(0) 配对图片的随机框贴入 images，返回 (images, labels_b, mix_lam)。

    两处修正（对齐 clovaai CutMix-PyTorch 参考实现）：
    1. 随机框被边界截断后，原图标签权重按实际保留面积占比重算，
       即 mix_lam = 1 - 实际贴入面积 / 总面积；直接用采样值 lam 会系统性
       高估配对图片的占比（lam=0.5 时实测保留面积约 0.66）。
    2. 贴入源先 clone：images.flip(0) 与原张量共享存储，就地重叠拷贝在
       CUDA 上结果未定义（CPU eager 实测恰好正确，不可依赖），clone 保证语义确定。
    """
    h, w = images.size(2), images.size(3)
    y1, y2, x1, x2 = rand_bbox(h, w, lam)
    source = images.flip(0)[:, :, y1:y2, x1:x2].clone()
    images[:, :, y1:y2, x1:x2] = source
    mix_lam = 1.0 - (y2 - y1) * (x2 - x1) / (h * w)
    return images, labels.flip(0), mix_lam


class ModelEMA:
    """权重指数滑动平均（EMA）：shadow = decay*shadow + (1-decay)*param。

    每个训练步后更新；训练循环每轮同时评估原始（raw）权重与 EMA 权重，
    选模与 best.pt 均基于 raw 权重，EMA 指标仅并行记录用于对比。
    非浮点 buffer（如 BN 的计数器）直接复制。
    """

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(
                    v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.detach().clone() for k, v in sd.items()}


class TETLoss(nn.Module):
    """TET Loss：CE(logits/T) - λ·entropy，静态正则。

    参照 JEFfersusu/TET_loss（Pan et al., 2026）。T<1 使 logits 更锐利，
    熵项则抑制过自信，二者相互制衡。默认 T=0.5、λ=0.1（论文设定）。
    """

    def __init__(self, t=0.5, lambda_entropy=0.1):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.t = t
        self.lam = lambda_entropy

    def forward(self, outputs, targets):
        scaled = outputs / self.t
        ce = self.ce(scaled, targets)
        probs = torch.softmax(scaled, dim=1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1).mean()
        return ce - self.lam * entropy


# ---------------------------------------------------------------------------
# 断点保存 / 恢复
# ---------------------------------------------------------------------------
def predict_tta(model, loader, device):
    """测试时增强（TTA）：对每张图做二面体群 8 种变换（4 次旋转 × 是否水平翻转），
    平均 8 次 softmax 概率。返回 (labels, probs)，probs 形状 [N, C]。"""
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            variants = []
            for k in range(4):
                rot = torch.rot90(images, k, dims=(2, 3))
                variants.append(rot)
                variants.append(torch.flip(rot, dims=(3,)))
            probs_sum = None
            for v in variants:
                probs = torch.softmax(model(v).float(), dim=1)
                probs_sum = probs if probs_sum is None else probs_sum + probs
            all_labels.append(labels.numpy())
            all_probs.append((probs_sum / len(variants)).cpu().numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def evaluate_tta(model, loader, criterion, device, n_classes):
    """TTA 版本的评估：指标由平均概率计算；loss 无单一对应值，记为 nan。"""
    labels, probs = predict_tta(model, loader, device)
    m = compute_metrics(labels, probs, ordinal_ranks=BACH_ORDINAL_RANKS)
    m["loss"] = float("nan")
    return m


def save_predictions_probs(labels, probs, args, pids=None, path=None):
    """把已算好的（可能是 TTA 平均的）预测写入 CSV，含来源 id 列便于复核。"""
    cn = getattr(args, "class_names", {})
    n_classes = probs.shape[1]
    path = path or args.pred_file
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        prob_cols = [f"p_{cn.get(c, c)}" for c in range(n_classes)]
        w.writerow(["index", "pid", "true", "true_name", "pred", "pred_name"]
                   + prob_cols)
        preds = probs.argmax(axis=1)
        for idx, (lab, pred, prob) in enumerate(zip(labels, preds, probs)):
            w.writerow([idx, pids[idx] if pids is not None else "",
                        int(lab), cn.get(int(lab), lab),
                        int(pred), cn.get(int(pred), pred)]
                       + [f"{p:.6f}" for p in prob])
    return len(labels)


def capture_rng_state():
    """采集主进程随机状态（Python/NumPy/Torch CPU/CUDA）。

    仅覆盖主进程：workers>0 时数据增强发生在子进程且预取有流水线错位，
    本状态不能保证中断前后逐位一致；workers=0 时可保证。"""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else None),
    }


def _cpu_rng_byte_tensor(state):
    """把断点里的随机状态张量转回 CPU uint8。

    torch.load(map_location=device) 会把保存时的 CPU ByteTensor 一起搬上显存，
    而 torch.set_rng_state / set_rng_state_all 只接受 CPU ByteTensor（PyTorch
    官方文档明确该接口处理 CPU 随机状态），直接传入 CUDA 张量会报 TypeError。"""
    if isinstance(state, torch.Tensor):
        return state.detach().to("cpu", torch.uint8)
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_cpu_rng_byte_tensor(state["torch_cpu"]))
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(
            [_cpu_rng_byte_tensor(s) for s in state["torch_cuda"]])


def validate_init_from(args, init_payload, source_path):
    """--init-from 语义校验：除 strict 参数加载外，核对结构与非参数行为。

    state_dict 形状相同不保证行为一致（如 fusion 与 fusion_se_identity 的 SE
    门控 scale 不在权重里）。源/目标输入尺寸仅显式允许 224→384（028→384 迁移
    路径），不开放任意架构变更。缺少源 args 时拒绝猜测。"""
    src = init_payload.get("args")
    if not isinstance(src, dict):
        raise ValueError(f"迁移初始化源 {source_path} 缺少 args 记录，无法校验结构"
                         "语义；拒绝盲目加载。")
    if src.get("model_variant", "fusion") != args.model_variant:
        raise ValueError(f"--init-from 模型变体不一致：源={src.get('model_variant', 'fusion')}"
                         f" 目标={args.model_variant}；SE 门控等非参数行为可能不同，禁止混用。")
    for key in ("se_ratio", "fusion_dim", "dropout", "vit_variant", "num_classes"):
        src_v, dst_v = src.get(key), getattr(args, key, None)
        if src_v is not None and dst_v is not None and src_v != dst_v:
            raise ValueError(f"--init-from 结构参数不一致：{key} 源={src_v} 目标={dst_v}。")
    src_labels, dst_labels = src.get("class_labels"), getattr(args, "class_labels", None)
    if src_labels is not None and dst_labels is not None and list(src_labels) != list(dst_labels):
        raise ValueError(f"--init-from 类别索引顺序不一致：源={src_labels} 目标={dst_labels}。")
    src_mode = src.get("resize_mode", "stretch")
    if src_mode != getattr(args, "resize_mode", "stretch"):
        raise ValueError(f"--init-from 预处理方式不一致：源={src_mode}。")
    src_size, dst_size = src.get("input_size"), args.input_size
    if src_size is not None and dst_size is not None and src_size != dst_size:
        if (src_size, dst_size) != (224, 384):
            raise ValueError(f"--init-from 输入尺寸 {src_size}→{dst_size} 不在显式允许"
                             "的 224→384 迁移范围内；禁止任意尺寸变更加载。")
    return src


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, args,
                    scaler=None, ema=None, full=True):
    """full=True 存完整训练状态（last.pt 续训用）；
    full=False 只存模型权重（best.pt 部署/发布用，体积约为完整版的 1/4）。"""
    saved_args = dict(vars(args))
    # 历史调用方未提供布局时不能猜测单位；正式CLI始终显式带有data_layout。
    layout = getattr(args, "data_layout", None)
    policy = selection_policy(layout) if layout is not None else None
    if getattr(model, 'model_variant', '') in AUDITED_VARIANTS:
        saved_args.update(model_metadata(model))
        saved_args['code_sha256'] = training_code_hashes()
    if not full:
        payload = {"model": model.state_dict(), "epoch": epoch,
                   "best_metric": best_metric, "selection_policy": policy,
                   "args": saved_args}
        atomic_write(path, lambda temporary: torch.save(payload, temporary), replace=True)
        return
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "selection_policy": policy,
        "rng_state": capture_rng_state(),
        "args": saved_args,
    }
    atomic_write(path, lambda temporary: torch.save(payload, temporary), replace=True)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu",
                    scaler=None, ema=None, expected_split=None, expected_seed=None,
                    expected_selection_policy=None):
    # weights_only=False：我们的 checkpoint 是含 args/epoch/best_metric 的完整训练状态，
    # 不适用 torch>=2.6 默认的 weights_only=True
    ckpt = torch.load(path, map_location=device, weights_only=False)
    stored_args = ckpt.get("args", {})
    if optimizer is not None:
        expected_policy = expected_selection_policy or selection_policy(
            stored_args.get("data_layout", "split"))
        stored_policy = ckpt.get("selection_policy")
        if stored_policy is None:
            # 旧 BACH image/source 数值口径未变；旧 BRACS 多数票指标不能直接续用。
            if (stored_args.get("data_layout") == "bracs"
                    or expected_policy["evaluation_unit"] == "roi"):
                raise ValueError("旧 BRACS checkpoint 使用 WSI 多数票选模；续训前必须核验并迁移"
                                 "历史选模状态，不能混用旧 best_metric，也不能从头重训。"
                                 "仅评估可使用 --evaluate-only。")
            if (stored_args.get("data_layout") is not None
                    and selection_policy(stored_args["data_layout"]) != expected_policy):
                raise ValueError("旧 checkpoint 评估单位与当前布局不匹配，禁止混用续训。")
        elif stored_policy != expected_policy:
            raise ValueError("checkpoint 选模指标/评估单位不匹配，禁止混用 best_metric 续训。")
        if (expected_policy["evaluation_unit"] == "roi"
                and not ckpt.get("optimizer")):
            raise ValueError("BRACS 续训要求完整 last.pt，不能用 best.pt 代替。")
        # 真正续训要求完整训练状态；best.pt（仅权重）只能用于评估或 --init-from。
        missing = [k for k in ("model", "optimizer", "scheduler", "epoch", "best_metric")
                   if ckpt.get(k) is None]
        # 仅当 AMP 真正启用时才要求 scaler 状态；
        # GradScaler(enabled=False) 是无操作对象（CPU 或未开 AMP 时不构成缺失）。
        if (scaler is not None and getattr(scaler, "is_enabled", lambda: False)()
                and ckpt.get("scaler") is None):
            missing.append("scaler")
        if ema is not None and ckpt.get("ema") is None:
            missing.append("ema")
        if missing:
            raise ValueError(
                f"续训要求完整 last.pt，断点缺少：{missing}；"
                "不能用虚假的空状态冒充恢复，best.pt 仅可用于评估或迁移初始化。")
        if ema is None and ckpt.get("ema") is not None:
            raise ValueError("断点含 EMA 状态但当前实验关闭了 EMA；不是同一实验的续训。")
        if ema is not None and ckpt.get("ema") is not None:
            stored_decay = stored_args.get("ema_decay")
            if stored_decay is not None and float(stored_decay) != float(ema.decay):
                raise ValueError(f"断点 EMA 系数 {stored_decay} 与当前 {ema.decay} 不一致；"
                                 "不能静默改变平滑口径。")
    validate_checkpoint_model(model, stored_args)
    if (getattr(model, 'model_variant', '') in AUDITED_VARIANTS
            and optimizer is not None and not ckpt.get('optimizer')):
        raise ValueError('受审计模型续训要求包含optimizer的完整last.pt，不能用best.pt代替。')
    if stored_args.get("model_variant", "fusion") != getattr(model, "model_variant", "fusion"):
        raise ValueError("checkpoint 的模型变体不匹配；禁止混用消融实验权重。")
    if expected_seed is not None and stored_args.get("seed") != expected_seed:
        raise ValueError("checkpoint 的训练随机种子 seed 不匹配。")
    if expected_split is not None and ckpt.get("args", {}).get("bach_split") != expected_split:
        raise ValueError("checkpoint 的原图划分不匹配；不能恢复曾接触新测试集的旧模型。")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        # 续训第一个 epoch 的学习率来自 optimizer.load_state_dict（保存时 scheduler.step()
        # 已执行，其中记录的正是下一轮的 lr）；这里只恢复日程位置，不再重算，
        # 避免对 StepLR 这类乘法式日程二次施加衰减。
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    return ckpt


def save_validation_summary(args, epoch, metrics, epochs_completed):
    """消融阶段只汇总验证结果；独立编号保存，不接触测试集。"""
    with open(args.split_file, "rb") as f:
        split_sha256 = hashlib.sha256(f.read()).hexdigest()
    summary = {
        "model_variant": args.model_variant, "training_seed": args.seed,
        "epochs_completed": epochs_completed, "selected_epoch": epoch,
        "selection_metric": "validation macro OvR AUC",
        "validation": {k: v.tolist() if isinstance(v, np.ndarray) else v
                       for k, v in metrics.items()},
        "split_sha256": split_sha256, "test_evaluated": False,
        "checkpoint_sha256": file_sha256(os.path.join(args.ckpt_dir, "best.pt")),
        "predictions": os.path.abspath(args.pred_file),
    }
    summary.update(audited_run_metadata(args))
    return write_new_json(os.path.join(args.ckpt_dir, "validation_summary.json"), summary)


def training_code_hashes():
    root = Path(__file__).resolve().parent
    return {name: file_sha256(root / name) for name in (
        'model.py', 'paper_model.py', 'model_factory.py', 'train.py',
        'bach_patient_split.py', 'experiment_io.py', 'split_identity.py',
        'image_preprocessing.py', 'global_local_model.py', 'fusion_heads_model.py',
        'cross_attention_model.py')}


def validate_checkpoint_model(model, stored_args):
    if stored_args.get('resize_mode', 'stretch') != getattr(model, '_resize_mode', 'stretch'):
        raise ValueError('checkpoint 预处理方式不一致；禁止混用拉伸与补边实验。')
    if getattr(model, 'model_variant', '') in AUDITED_VARIANTS:
        for key, value in model_metadata(model).items():
            if stored_args.get(key) != value:
                raise ValueError(f'checkpoint 的受审计模型身份不一致：{key}。')
        if stored_args.get('code_sha256') != training_code_hashes():
            raise ValueError('checkpoint 的受审计模型代码摘要不一致；请使用新实验目录。')


def audited_run_metadata(args):
    if getattr(args, 'model_variant', '') not in AUDITED_VARIANTS:
        return {}
    metadata = {key: getattr(args, key, None) for key in (
        'architecture_version', 'effective_config', 'initialization', 'code_sha256',
        'trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes',
        'pretrained_report')}
    if getattr(args, 'partition_reference', ''):
        metadata.update(input_size=args.input_size, partition_sha256=args.partition_sha256,
                        partition_reference_sha256=args.partition_reference_sha256)
    metadata['preprocessing'] = preprocessing_metadata(getattr(args, 'resize_mode', 'stretch'))
    if args.model_variant in MULTIVIEW_VARIANTS:
        metadata['preprocessing'].update(views='global_then_TL_TR_BL_BR', local_grid=[2, 2],
                                         augmentation='torch_rng_replay', aggregation='feature_half_global_half_local_mean')
    return metadata


def validate_model_args(args):
    if args.model_variant in MULTIVIEW_VARIANTS and (
            args.resize_mode != 'stretch' or args.tta or args.mixup or args.cutmix):
        raise ValueError('整图加局部图块要求stretch且禁用TTA/mixup/cutmix；防止未验证的5维输入增强。')
    if getattr(args, 'resize_mode', 'stretch') != 'stretch' and args.data_layout != 'bach-whole':
        raise ValueError('保持比例补边目前仅支持bach-whole整图流程。')
    if getattr(args, 'partition_reference', ''):
        if (args.split_reference or args.data_layout != 'bach-whole'
                or args.model_variant not in PRETRAINED_AUDITED_VARIANTS or not args.patient_map):
            raise ValueError('partition-reference要求已知患者映射及初始化对照整图流程，且不能同时指定split-reference。')
    if args.model_variant in PRETRAINED_AUDITED_VARIANTS:
        if args.data_layout != 'bach-whole' or not args.pretrained:
            raise ValueError('初始化对照要求 bach-whole 流程及 --pretrained。')
    if args.model_variant in PAPER_VARIANTS:
        validate_paper_options(args.pretrained, args.fusion_dim, args.dropout)
        if args.data_layout != 'bach-whole':
            raise ValueError('论文参考模型仅支持 bach-whole 整图流程。')
    lp = getattr(args, 'lp_head_epochs', 0) or 0
    if lp > 0:
        if getattr(args, 'lp_head_lr', 0.0) <= 0:
            raise ValueError('--lp-head-epochs>0 时必须提供 --lp-head-lr>0（阶段1头学习率）。')
        if lp >= args.epochs:
            raise ValueError('--lp-head-epochs 必须小于 --epochs：两阶段都要有训练轮数。')
        if args.warmup_epochs > 0:
            raise ValueError('LP-FT 阶段2日程从解冻轮重新起算，与 warmup 叠加语义未定义；'
                             '请设 --warmup-epochs 0。')


def write_metrics_row(args, epoch, train_loss, train_acc, val_m, lr,
                      val_slide_auc, ema_m=None):
    """把每个 epoch 的指标追加到 metrics.csv（列顺序固定，可重开续写）。

    val_* 列为原始（raw）权重指标，即选模口径；ema_m 非空时追加 *_ema 列，
    为 EMA 权重指标，仅作对比、不参与选模。"""
    path = args.metrics_file
    new_file = not os.path.exists(path)
    header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
              "val_auc", "val_macro_f1", "val_slide_auc", "lr"]
    if ema_m is not None:
        header += ["val_loss_ema", "val_acc_ema", "val_auc_ema",
                   "val_macro_f1_ema"]
    bracs = getattr(args, "data_layout", "split") == "bracs"
    if bracs:
        header += ["evaluation_unit", "selection_metric"]
    if not new_file:
        with open(path, newline="", encoding="utf-8-sig") as stream:
            if next(csv.reader(stream), None) != header:
                raise ValueError("指标文件口径不匹配；请使用新的独立文件，保留历史日志。")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        row = [epoch, f"{train_loss:.6f}", f"{train_acc:.6f}",
                    f"{val_m['loss']:.6f}", f"{val_m['acc']:.6f}",
                    f"{val_m['auc']:.6f}", f"{val_m['macro_f1']:.6f}",
                    "" if bracs else f"{val_slide_auc:.6f}", f"{lr:.6e}"]
        if ema_m is not None:
            row += [f"{ema_m['loss']:.6f}", f"{ema_m['acc']:.6f}",
                    f"{ema_m['auc']:.6f}", f"{ema_m['macro_f1']:.6f}"]
        if bracs:
            row += ["roi", selection_policy("bracs")["metric"]]
        w.writerow(row)


@torch.no_grad()
def save_predictions(model, loader, device, args, pids=None):
    """把测试集逐张预测写入 CSV：index,pid,true,...,每个类的概率。"""
    model.eval()
    cn = getattr(args, "class_names", {})
    n_classes = len(cn)
    path = args.pred_file
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        prob_cols = [f"p_{cn.get(c, c)}" for c in range(n_classes)]
        w.writerow(["index", "pid", "true", "true_name", "pred", "pred_name"]
                   + prob_cols)
        idx = 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            probs = torch.softmax(model(images), dim=1)
            preds = probs.argmax(1)
            probs = probs.cpu().numpy()
            labels = labels.cpu().numpy()
            preds = preds.cpu().numpy()
            for lab, pred, prob in zip(labels, preds, probs):
                w.writerow([idx, pids[idx] if pids is not None else "",
                            int(lab), cn.get(int(lab), lab),
                            int(pred), cn.get(int(pred), pred)] +
                           [f"{p:.6f}" for p in prob])
                idx += 1
    return idx


# ---------------------------------------------------------------------------
# 参数与主流程
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="乳腺癌病理图像分类训练/测试")
    # 数据与模型
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument('--resize-mode', choices=['stretch', 'letterbox'], default='stretch',
                   help='stretch=原有方形拉伸；letterbox=保持比例缩放后居中白色补边')
    p.add_argument("--input-size", type=int, default=128,
                   help="模型输入边长；BACH 整图基线使用 256，旧 patch 实验尺寸见实验台帐")
    p.add_argument("--data-dir", default="dataset_split",
                   help="数据根目录，含 train/ 与 val/（或 test/）子目录，每个类一个子目录")
    p.add_argument("--data-layout", default="split",
                   choices=["split", "bach-whole", "bracs"],
                   help="split=原有预切块目录；bach-whole=官方数据根目录下 Photos/ 原图；"
                        "bracs=BRACS_pre2048 官方 train/val/test 三划分（标签映射到 BACH 索引）")
    p.add_argument("--unlabeled-test-dir", default="",
                   help="BACH 独立无标签测试图片目录（直接包含 test0.tif～test99.tif）")
    p.add_argument("--unlabeled-pred-file", default="",
                   help="无标签独立测试集的预测 CSV，与验证集预测分开保存")
    p.add_argument("--prepare-only", action="store_true",
                   help="仅检查整图数据并保存固定划分；不创建模型、不训练、不推理")
    p.add_argument("--pid-scheme", default="dataset_split",
                   choices=["bach", "dataset_split"],
                   help="来源 id 提取规则：bach=第 1 段，dataset_split=第 3 段；用错会校验报错")
    p.add_argument("--val-ratio", type=float, default=0.1,
                   help="从 train 中分层划出作为验证集的比例")
    p.add_argument("--test-ratio", type=float, default=0,
                   help="仅 bach-whole：从 400 张中分层留出的测试比例，训练结束后才评估")
    p.add_argument("--test-pred-file", default="",
                   help="内部有标签测试集的独立预测 CSV 路径")
    p.add_argument("--patient-map", default="",
                   help="仅 bach-whole：官方部分患者映射的规范化 JSON；已知同患者整体分组")
    p.add_argument("--unknown-patient-policy", default="", choices=["", "singleton"],
                   help="singleton=显式假设每张未知来源图片为独立组（不等于验证了患者独立）")
    p.add_argument("--seed", type=int, default=0,
                   help="数据划分与初始化的随机种子")
    p.add_argument("--split-seed", type=int, default=None,
                   help="单独控制整图划分；不指定时沿用 --seed，保持旧实验兼容")
    p.add_argument("--split-reference", default="",
                   help="整图实验必须与此冻结 split.json 完全一致")
    p.add_argument('--partition-reference', default='',
                   help='分辨率对照：仅允许与冻结清单的input_size不同，图片/标签/患者分组必须完全一致')
    p.add_argument("--model-variant", default="fusion", choices=MODEL_VARIANTS,
                   help="原fusion/cnn/vit/gated；paper_avg/paper_aag=论文参考分支，固定平均/逐维门控")
    p.add_argument("--validation-only", action="store_true",
                   help="整图训练后只汇总验证集，禁止使用测试集比较消融方案")
    p.add_argument("--evaluate-only", action="store_true",
                   help="只加载已有 best.pt 评估，不进行训练或更新权重")
    p.add_argument("--run-lock", default="",
                   help="批量实验的全局运行锁；训练子进程持有，防止中断后重复占用显卡")
    p.add_argument("--vit-variant", default="mobilevit_xxs",
                   choices=["mobilevit_xxs", "mobilevit_xs", "mobilevit_s"])
    p.add_argument("--fusion-dim", type=int, default=512, help="1x1 卷积降维后的通道数")
    p.add_argument("--se-ratio", type=int, default=32, help="CNN 分支 SE 的压缩比")
    p.add_argument("--dropout", type=float, default=0.5, help="分类头 dropout")
    p.add_argument("--pretrained", action="store_true", default=True,
                   help="使用 ImageNet 预训练初始化（默认开启）")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")

    # 优化
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5,
                   help="余弦退火的最低学习率")
    p.add_argument("--label-smoothing", type=float, default=0.1,
                   help="交叉熵标签平滑系数；0 表示关闭")
    p.add_argument("--warmup-epochs", type=int, default=3,
                   help="学习率线性 warmup 的 epoch 数（预训练微调的标准做法）")
    p.add_argument("--vit-lr-scale", type=float, default=0.1,
                   help="ViT 分支学习率 = lr × 本值（预训练主干用小学习率微调）")
    p.add_argument("--mixup", type=float, default=0.2,
                   help="Mixup 触发概率（每批以该概率混合）；0 关闭")
    p.add_argument("--cutmix", type=float, default=0.2,
                   help="CutMix 触发概率；0 关闭")
    p.add_argument("--stain-aug-prob", type=float, default=0.0,
                   help="训练图染色增强触发概率；0 关闭且完全不消耗随机数，"
                        "val/test 永远不受影响")
    p.add_argument("--stain-h-lo", type=float, default=0.9,
                   help="H 染色浓度乘数下界")
    p.add_argument("--stain-h-hi", type=float, default=1.1,
                   help="H 染色浓度乘数上界")
    p.add_argument("--stain-e-lo", type=float, default=0.9,
                   help="E 染色浓度乘数下界")
    p.add_argument("--stain-e-hi", type=float, default=1.1,
                   help="E 染色浓度乘数上界")
    p.add_argument("--source-weight-alpha", type=float, default=0.0,
                   help="按来源调整逐图损失权重：w=组张数^(-alpha) 类内归一化到均值1；"
                        "0 关闭。仅 bach-whole，且与 mixup/cutmix 互斥")
    p.add_argument("--lp-head-epochs", type=int, default=0,
                   help="LP-FT 两阶段：前 N 轮冻结主干只训练分类头 fc；0 关闭"
                        "（默认，训练路径与随机流消耗和原实现完全一致）")
    p.add_argument("--lp-head-lr", type=float, default=0.0,
                   help="LP-FT 阶段1 头学习率（常数日程）；--lp-head-epochs>0 时必须 >0")
    p.add_argument("--ema-decay", type=float, default=0.999,
                   help="权重 EMA 衰减系数，评估/选模型用平滑权重；0 关闭")
    p.add_argument("--amp", dest="amp", action="store_true", default=True,
                   help="混合精度训练（默认开启，仅 CUDA 生效）")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--tta", dest="tta", action="store_true", default=True,
                   help="最终测试时用 8 种翻转/旋转做测试时增强（默认开启）")
    p.add_argument("--no-tta", dest="tta", action="store_false")
    p.add_argument("--class-weights", default="auto",
                   help="类别权重：auto(默认，按训练集类别频率逆比自动平衡) / "
                        "none / 'w0,w1,w2,...'。类别均衡时 auto 会得到接近 1 的权重")

    # 日志 / 断点
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--log-file", default="train.log")
    p.add_argument("--metrics-file", default="metrics.csv")
    p.add_argument("--pred-file", default="predictions.csv")
    p.add_argument("--log-every", type=int, default=50, help="每多少个 batch 打印一次")
    p.add_argument("--save-every", type=int, default=1, help="每多少个 epoch 存一次 last.pt")
    p.add_argument("--resume", default="auto",
                   help="断点路径；'auto' 表示自动用 --ckpt-dir/last.pt；'none' 禁用")
    p.add_argument("--init-from", default="",
                   help="迁移初始化：从指定 checkpoint 只加载模型权重（结构必须完全一致），"
                        "优化器/调度器/EMA/轮数全新开始；断点恢复时本项被忽略")
    p.add_argument("--recipe-contract", default="",
                   help="冻结配方合同 JSON（experiment_contract 生成）；训练开始前与解析后的"
                        "实际参数逐字段核对，不一致直接报错。文件可含 allowed_fields 列表")

    # 运行
    p.add_argument("--device", default="", help="留空则自动选择 cuda/cpu")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    validate_model_args(args)
    if args.run_lock:
        with exclusive_lock(args.run_lock):
            run_training(args)
    else:
        run_training(args)


def run_training(args):
    validate_model_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    requested_log = args.log_file
    args.log_file = resolve_attempt_log_path(requested_log)
    logger = Logger(args.log_file)
    if args.log_file != requested_log:
        logger.log(f"[日志隔离] 历史日志已存在（{requested_log}），本次启动"
                   f"独立写入 {args.log_file}；旧日志原样保留。")

    logger.log(f"设备: {device}")
    logger.log(f"参数: {json.dumps(vars(args), ensure_ascii=False, indent=2)}")

    if args.prepare_only and args.data_layout not in ("bach-whole", "bracs"):
        raise ValueError("--prepare-only 仅适用于 bach-whole/bracs 数据准备。")
    if (args.validation_only or args.split_seed is not None
            or args.model_variant != "fusion"):
        if args.data_layout != "bach-whole":
            raise ValueError("新增消融参数仅适用于 bach-whole 整图流程。")
    if (args.split_reference or args.evaluate_only) and args.data_layout not in ("bach-whole", "bracs"):
        raise ValueError("--split-reference/--evaluate-only 仅适用于 bach-whole 或 bracs 布局。")
    if args.evaluate_only and not os.path.isfile(os.path.join(args.ckpt_dir, "best.pt")):
        raise ValueError("--evaluate-only 必须存在 best.pt，不能退回随机模型。")
    if args.patient_map and args.data_layout != "bach-whole":
        raise ValueError("--patient-map 仅适用于 bach-whole 模式。")
    if args.unknown_patient_policy and not args.patient_map:
        raise ValueError("--unknown-patient-policy 要求提供 --patient-map。")
    if args.source_weight_alpha > 0:
        if args.data_layout != "bach-whole":
            raise ValueError("--source-weight-alpha 目前仅实现 bach-whole 整图流程"
                             "（权重由该布局的冻结清单确定性计算）。")
        if args.mixup > 0 or args.cutmix > 0:
            raise ValueError("逐图损失权重与 mixup/cutmix 不能同时使用："
                             "混合样本的来源权重语义未定义。")
    if args.test_ratio:
        if args.data_layout != "bach-whole" or not args.test_pred_file:
            raise ValueError("--test-ratio 要求 bach-whole 模式及 --test-pred-file。")
        output_paths = [args.log_file, args.metrics_file, args.pred_file,
                        args.test_pred_file, args.unlabeled_pred_file]
        normalized_paths = [os.path.normcase(os.path.abspath(p)) for p in output_paths if p]
        if len(normalized_paths) != len(set(normalized_paths)):
            raise ValueError("日志、指标、验证及测试预测文件必须使用不同路径。")
    if args.unlabeled_test_dir:
        if args.data_layout != "bach-whole" or not args.unlabeled_pred_file:
            raise ValueError("无标签测试预测要求 bach-whole 模式及独立的预测文件路径。")
        UnlabeledImageDataset(args.unlabeled_test_dir, None)

    # ---- 续训入口保护（在创建模型 / 加载真实数据前完成检查）----
    last_path = os.path.join(args.ckpt_dir, "last.pt")
    best_path = os.path.join(args.ckpt_dir, "best.pt")
    has_training_artifacts = (os.path.exists(last_path) or os.path.exists(best_path)
                              or os.path.exists(args.metrics_file))
    if args.resume not in ("auto", "none", "") and not os.path.isfile(args.resume):
        raise FileNotFoundError(
            f"--resume 断点文件不存在：{args.resume}；拒绝静默从头开始训练。")
    if not args.evaluate_only and not args.prepare_only:
        if args.resume == "none" and has_training_artifacts:
            raise ValueError(
                f"{args.ckpt_dir} 已有训练产物但 --resume none：从头开始会覆盖实验历史。"
                "新实验请用新目录，续训请用 --resume auto。")
        if (args.resume == "auto" and not os.path.exists(last_path)
                and has_training_artifacts):
            raise ValueError(
                f"{args.ckpt_dir} 已有 best.pt/metrics 产物但缺 last.pt："
                "这不是可恢复的完整断点，禁止从头重跑同一实验。请改用新实验目录，"
                "或显式 --resume 指向完整断点。（仅 split.json 等准备清单不算训练产物。）")

    frozen_contract = None
    if args.recipe_contract:
        with open(args.recipe_contract, encoding="utf-8") as f:
            frozen_contract = json.load(f)

    # 初始化来源摘要提前计算：合同核对与 checkpoint 都需要它。
    args.init_from_sha256 = (file_sha256(args.init_from) if args.init_from else None)

    # ---- 数据（由你实现）----
    train_loader, val_loader, test_loader = get_dataloaders(args)
    if args.prepare_only:
        logger.log(f"数据准备完成，划分清单：{args.split_file}；未创建模型或开始训练。")
        return

    # ---- 配方合同：训练开始前用实际参数与冻结方案逐字段核对 ----
    args.selection_weight_source = "raw"
    args.selection_policy = selection_policy(args.data_layout)
    if frozen_contract is not None:
        ec.assert_contract(frozen_contract, vars(args))
        logger.log(f"配方合同核对通过：{args.recipe_contract}；允许字段="
                   f"{sorted(set(frozen_contract.get('allowed_fields') or ()))}")

    # ---- 模型 / 优化器 / 损失 ----
    restoring = args.evaluate_only or (
        args.resume == 'auto' and os.path.isfile(os.path.join(args.ckpt_dir, 'last.pt'))) or (
        args.resume not in ('auto', 'none', '') and os.path.isfile(args.resume))
    initialize_pretrained = args.pretrained and not (
        args.model_variant in PRETRAINED_AUDITED_VARIANTS and restoring)
    model = build_configured_model(
        num_classes=args.num_classes,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        se_ratio=args.se_ratio,
        pretrained=initialize_pretrained,
        vit_variant=args.vit_variant,
        model_variant=args.model_variant,
    ).to(device)
    model._resize_mode = args.resize_mode
    if args.model_variant in AUDITED_VARIANTS:
        vars(args).update(model_metadata(model))
        args.code_sha256 = training_code_hashes()
        args.trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if args.model_variant in PRETRAINED_AUDITED_VARIANTS:
            args.pretrained_report = getattr(model, 'pretrained_report', None)
        logger.log(f'实际结构：{json.dumps(model_metadata(model), ensure_ascii=False)}；'
                   f'参数量 {args.trainable_parameters:,}；预训练迁移：'
                   f'{json.dumps(getattr(args, "pretrained_report", None), ensure_ascii=False)}')

    # ---- 迁移初始化：只加载模型权重，优化器/调度器/EMA全新开始 ----
    if args.init_from:
        if restoring:
            logger.log("--init-from 被忽略：本次为断点恢复，续训状态优先。")
        else:
            init_payload = torch.load(args.init_from, map_location=device,
                                      weights_only=False)
            src_args = validate_init_from(args, init_payload, args.init_from)
            model.load_state_dict(init_payload["model"])  # strict，结构不符直接报错
            logger.log(
                f"迁移初始化：已加载 {args.init_from} 的模型权重"
                f"（源 epoch={init_payload.get('epoch')}，"
                f"源 best_metric={init_payload.get('best_metric')}，"
                f"源输入 {src_args.get('input_size')}→{args.input_size}，"
                f"源 SHA256={args.init_from_sha256}）；"
                "优化器、调度器与 EMA 全新开始。")

    # ---- LP-FT 两阶段：先冻结主干只训 fc，再整体微调（0 关闭，行为与原路径一致）----
    lp_epochs = getattr(args, "lp_head_epochs", 0) or 0
    start_stage = None
    resume_epoch = None
    if lp_epochs > 0:
        if getattr(model, "fc", None) is None:
            raise ValueError("LP-FT 需要模型含 fc 分类头。")
        rp = args.resume
        if rp == "auto":
            cand = os.path.join(args.ckpt_dir, "last.pt")
            rp = cand if os.path.exists(cand) else "none"
        if rp not in ("none", "") and os.path.isfile(rp):
            resume_epoch = torch.load(rp, map_location="cpu",
                                      weights_only=False).get("epoch", -1)
        start_stage = ("stage1" if resume_epoch is None or resume_epoch + 1 < lp_epochs
                       else "boundary" if resume_epoch + 1 == lp_epochs else "stage2")
        logger.log(f"[LP-FT] 阶段1：epoch 0..{lp_epochs - 1} 仅训练 fc"
                   f"（lr={args.lp_head_lr} 常数，主干与融合层置 eval 冻结 BN 统计，"
                   "dropout 保持 train）；阶段2：epoch "
                   f"{lp_epochs}..{args.epochs - 1} 全部解冻，重建优化器，"
                   "余弦日程相对本阶段重新起算。"
                   + (f"断点 epoch={resume_epoch}，本次从 {start_stage} 继续。"
                      if resume_epoch is not None else ""))
    if lp_epochs > 0 and start_stage == "stage1":
        trainable = apply_lp_head_stage(model, True)
        args.trainable_parameters = trainable
        optimizer, scheduler = build_lp_head_optimizer(model, args)
        logger.log(f"[LP-FT] 阶段1优化器：仅 fc（{trainable:,} 可训练参数）。")
    elif lp_epochs > 0:
        optimizer, scheduler = build_stage2_optimizer(model, args, lp_epochs)
    else:
        # 分层学习率：ViT 预训练主干用小学习率，其余（CNN/融合/分类头）用 --lr
        vit_params = list(model.vit.parameters()) if model.vit is not None else []
        vit_ids = {id(p) for p in vit_params}
        groups = [{"params": [p for p in model.parameters() if id(p) not in vit_ids],
                   "lr": args.lr}]
        if vit_params:
            groups.append({"params": vit_params, "lr": args.lr * args.vit_lr_scale})
        optimizer = AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)

        # 线性 warmup + 余弦退火
        def lr_lambda(ep):
            if ep < args.warmup_epochs:
                return (ep + 1) / max(1, args.warmup_epochs)
            prog = (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
            floor = args.min_lr / args.lr
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

        scheduler = LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda",
                                  enabled=args.amp and device.startswith("cuda"))

    class_weights = parse_class_weights(args, train_loader, device, logger)
    if args.source_weight_alpha > 0:
        criterion = SourceWeightedLoss(class_weights, args.label_smoothing)
        logger.log(f"逐图加权损失启用：alpha={args.source_weight_alpha}，"
                   f"权重向量 SHA256={args.source_weights_sha256}；"
                   "评估口径不受权重影响（两参调用退回普通 CE）。")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights,
                                        label_smoothing=args.label_smoothing)

    # ---- 断点恢复 ----
    start_epoch = 0
    previous_training_seconds = 0.0
    previous_peak_memory = 0
    best_metric = float("-inf")
    resume_path = args.resume
    if resume_path == "auto":
        auto_path = os.path.join(args.ckpt_dir, "last.pt")
        resume_path = auto_path if os.path.exists(auto_path) else "none"

    ema = (ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None)
    boundary_resume = lp_epochs > 0 and start_stage == "boundary"
    if resume_path != "none" and resume_path and os.path.exists(resume_path):
        ckpt = load_checkpoint(resume_path, model,
                               optimizer=None if (args.evaluate_only or boundary_resume) else optimizer,
                               scheduler=None if (args.evaluate_only or boundary_resume) else scheduler,
                               device=device, scaler=None if args.evaluate_only else scaler,
                               ema=None if args.evaluate_only else ema,
                               expected_split=getattr(args, "bach_split", None),
                               expected_seed=args.seed if args.split_reference or args.model_variant in AUDITED_VARIANTS else None,
                               expected_selection_policy=selection_policy(args.data_layout))
        start_epoch = ckpt.get("epoch", 0) + 1
        best_metric = ckpt.get("best_metric", float("-inf"))
        previous_training_seconds = ckpt.get('args', {}).get('training_seconds', 0.0) or 0.0
        # ---- 续训配方合同核对：不能通过改 epochs/min_lr 等静默改变同一实验 ----
        stored_args = ckpt.get("args") or {}
        if not stored_args:
            raise ValueError(f"断点 {resume_path} 缺少 args 记录，无法核对配方合同；"
                             "拒绝猜测续训。")
        args.init_from_sha256 = stored_args.get("init_from_sha256")
        stored_contract = stored_args.get("recipe_contract_state")
        if isinstance(stored_contract, dict):
            # 旧版本合同缺字段（如 v2 新增 amp/workers）时从断点实际 args 回填
            stored_contract = ec.backfill_stored_contract(stored_contract, stored_args)
            result = ec.contract_diff(stored_contract, ec.training_contract(vars(args)))
        else:
            result = ec.legacy_resume_diff(stored_args, vars(args))
            logger.log(f"[迁移依据] 旧断点未保存 recipe_contract，已从存储 args 重建合同；"
                       f"旧 args 未记录而跳过的字段：{result['skipped']}")
        if result["violations"]:
            raise ValueError(
                f"断点配方与当前参数不一致，续训不能静默改变实验（epochs/min_lr/lr 日程等）：\n"
                + ec.format_diff(result))
        rng_state = ckpt.get("rng_state")
        if rng_state:
            restore_rng_state(rng_state)
            if args.workers == 0:
                logger.log("主进程随机状态已恢复（workers=0，与连续运行可比）。")
            else:
                logger.log("[说明] 主进程随机状态已恢复；workers>0 时数据增强发生在"
                           "子进程且预取有流水线错位，增强序列不能保证逐位一致。")
        else:
            logger.log("[说明] 旧断点未保存随机状态，仅按 seed 级别恢复。")
        if args.model_variant in AUDITED_VARIANTS:
            args.training_seconds = previous_training_seconds
            args.peak_cuda_memory_allocated_bytes = ckpt.get('args', {}).get('peak_cuda_memory_allocated_bytes')
            previous_peak_memory = args.peak_cuda_memory_allocated_bytes or 0
            if args.model_variant in PRETRAINED_AUDITED_VARIANTS:
                args.pretrained_report = ckpt.get('args', {}).get('pretrained_report')
        logger.log(f"已从 {resume_path} 恢复，从 epoch {start_epoch} 继续，"
                   f"best_metric={best_metric:.6f}")
        if boundary_resume:
            logger.log(f"[LP-FT] 断点恰在阶段边界（saved epoch={lp_epochs - 1}）：阶段1"
                       "优化器与阶段2结构不同，已按设计跳过其优化器/日程状态；模型权重、"
                       "epoch、scaler/EMA 与随机状态照常恢复，阶段2优化器已全新构建。")
    else:
        logger.log("未找到断点，从头开始训练。")

    # 合同随 checkpoint 保存：台账与后续核对由实际运行参数生成，不抄叙述。
    # （存为 recipe_contract_state，避免与 --recipe-contract 路径字段冲突。）
    args.recipe_contract_state = ec.training_contract(vars(args))

    monitor_loader = val_loader if val_loader is not None else test_loader
    if monitor_loader is None:
        raise ValueError("需要至少提供 val_loader 或 test_loader 之一。")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ---- 训练循环 ----
    if args.data_layout == "bach-whole":
        logger.log(f"模型选择口径：整图 val AUC（{len(args.val_pids)} 张原图）；"
                   "val 是训练数据内部的验证集，不是独立测试集。")
    elif args.data_layout == "bracs":
        logger.log(f"模型选择口径：raw（当前）权重的 ROI 区域级 val 宏平均 OvR AUC（{len(args.val_pids)} 张区域图片）；"
                   "EMA 权重每轮并行评估并记录，仅用于对比，不参与选模，best.pt 保存 raw 权重；"
                   "WSI 仅作数据隔离分组，不构造整片标签。")
    else:
        logger.log(f"模型选择口径：单标签来源级 val AUC（{len(set(args.val_pids))} 个来源），"
                   f"patch 级指标仅作辅助参考。")
    training_started = time.perf_counter()
    if args.model_variant in AUDITED_VARIANTS and device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    stage2_active = lp_epochs > 0 and start_stage != "stage1"
    for epoch in (() if args.evaluate_only else range(start_epoch, args.epochs)):
        if lp_epochs > 0 and epoch == lp_epochs and not stage2_active:
            trainable = apply_lp_head_stage(model, False)
            optimizer, scheduler = build_stage2_optimizer(model, args, lp_epochs)
            args.trainable_parameters = trainable
            stage2_active = True
            logger.log(f"[LP-FT] epoch {epoch}：阶段1结束，解冻全部参数"
                       f"（可训练 {trainable:,}），重建阶段2优化器"
                       f"（lr={args.lr:.2e}，Adam 状态全新，余弦日程相对本阶段起算）。")
        lp_stage = lp_epochs > 0 and epoch < lp_epochs
        train_loss, train_acc, elapsed = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args,
            logger, scaler, ema, lp_stage)

        # 双评估：先用 raw（当前训练）权重评估并选模；再换入 EMA 权重评估，
        # 仅作对比记录，不参与选模，评估完成后立即换回 raw 权重。
        val_m, val_labels, val_probs = evaluate(
            model, monitor_loader, criterion, device)
        selected_m = validation_selection(args.data_layout, val_m, args.val_pids,
                                          val_labels, val_probs)
        ema_m = None
        ema_selected = None
        if ema is not None:
            backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema.shadow)
            ema_m, ema_labels, ema_probs = evaluate(
                model, monitor_loader, criterion, device)
            ema_selected = validation_selection(args.data_layout, ema_m,
                                                args.val_pids, ema_labels, ema_probs)
            model.load_state_dict(backup)
        lr_now = optimizer.param_groups[0]["lr"]
        logger.log(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  |  "
            f"val_loss {val_m['loss']:.4f}  val_acc {val_m['acc']:.4f}  "
            f"val_auc {val_m['auc']:.4f}  |  "
            f"selection_unit {selection_policy(args.data_layout)['evaluation_unit']}  "
            f"selection_val_auc {selected_m['auc']:.4f}  |  "
            f"lr {lr_now:.2e}  |  {elapsed:.1f}s")
        if ema_m is not None:
            logger.log(
                f"  [EMA {args.ema_decay}] "
                f"val_loss {ema_m['loss']:.4f}  val_acc {ema_m['acc']:.4f}  "
                f"val_auc {ema_m['auc']:.4f}  |  "
                f"selection_val_auc {ema_selected['auc']:.4f}")

        scheduler.step()
        write_metrics_row(args, epoch, train_loss, train_acc, val_m, lr_now,
                          None if args.data_layout == "bracs" else selected_m["auc"],
                          ema_m=ema_m)

        # 按布局对应的 raw 权重验证 AUC 保存最优模型，不用 WSI 多数票制造真值。
        if args.model_variant in AUDITED_VARIANTS:
            args.training_seconds = previous_training_seconds + time.perf_counter() - training_started
            args.peak_cuda_memory_allocated_bytes = (max(previous_peak_memory, torch.cuda.max_memory_allocated(device))
                if device.startswith('cuda') else None)
        if selected_m["auc"] > best_metric:
            best_metric = selected_m["auc"]
            save_checkpoint(os.path.join(args.ckpt_dir, "best.pt"), model,
                            optimizer, scheduler, epoch, best_metric, args,
                            full=False)
            logger.log(f"  -> 保存 best.pt（raw 权重，{selection_policy(args.data_layout)['evaluation_unit']} "
                       f"val AUC {best_metric:.4f}）")

        # last 保存训练权重及已更新的 best_metric，供同一实验继续训练。
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_checkpoint(os.path.join(args.ckpt_dir, "last.pt"), model,
                            optimizer, scheduler, epoch, best_metric, args,
                            scaler, ema)

    # ---- 最终测试 ----
    logger.log("训练结束，加载 best.pt 汇总验证结果及评估/预测测试集..."
               if args.data_layout == "bach-whole"
               else "训练结束，加载 best.pt 在测试集上评估...")
    best_path = os.path.join(args.ckpt_dir, "best.pt")
    if os.path.exists(best_path):
        selected_ckpt = load_checkpoint(
            best_path, model, device=device,
            expected_split=getattr(args, "bach_split", None),
            expected_seed=args.seed if args.split_reference or args.model_variant in AUDITED_VARIANTS else None)
    elif os.path.exists(os.path.join(args.ckpt_dir, "last.pt")):
        selected_ckpt = load_checkpoint(
            os.path.join(args.ckpt_dir, "last.pt"), model, device=device,
            expected_split=getattr(args, "bach_split", None),
            expected_seed=args.seed if args.split_reference or args.model_variant in AUDITED_VARIANTS else None)
        logger.log("未找到 best.pt，改用 last.pt 评估。")

    if args.model_variant in AUDITED_VARIANTS and args.evaluate_only:
        resource_args = ckpt.get('args', {}) if start_epoch else selected_ckpt.get('args', {})
        args.training_seconds = resource_args.get('training_seconds')
        args.peak_cuda_memory_allocated_bytes = resource_args.get('peak_cuda_memory_allocated_bytes')
        if args.model_variant in PRETRAINED_AUDITED_VARIANTS:
            args.pretrained_report = resource_args.get('pretrained_report')
    if args.data_layout == "bach-whole":
        val_m, labels, probs = evaluate(model, val_loader, criterion, device)
        logger.log(format_metrics("整图验证集（用于选模，非独立测试）", val_m,
                                  args.class_names))
        n = save_predictions_probs(labels, probs, args, pids=args.val_pids)
        logger.log(f"{n} 张验证原图的预测已写入 {args.pred_file}。")
        if args.validation_only:
            completed = start_epoch if args.evaluate_only else max(start_epoch, args.epochs)
            path = save_validation_summary(args, selected_ckpt["epoch"], val_m, completed)
            logger.log(f"消融验证结果已保存：{path}；未评估测试集。")
            return
        if test_loader is not None:
            # 测试集仅在验证集选定 best 后使用；其指标不参与选择或训练。
            test_m, test_labels, test_probs = evaluate(model, test_loader, criterion, device)
            logger.log(format_metrics("内部留出测试集（未参与本轮训练/选模）", test_m,
                                      args.class_names))
            n = save_predictions_probs(test_labels, test_probs, args,
                                       pids=args.test_pids, path=args.test_pred_file)
            logger.log(f"{n} 张测试原图的预测已写入 {args.test_pred_file}。")
            def json_metrics(metrics):
                return {k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in metrics.items()}
            limitations = ("Known patients are disjoint; unmapped images are assumed to be singleton groups. "
                           "Mutual independence of unknown patients is unverified. "
                           "The 400 images were used in earlier project experiments."
                           if args.patient_map else
                           "Internal image-level holdout; patient mapping unavailable. "
                           "The 400 images were used in earlier project experiments.")
            summary = {"split_file": args.split_file, "class_labels": args.class_labels,
                       "model_variant": args.model_variant, "training_seed": args.seed,
                       "split_sha256": file_sha256(args.split_file),
                       "checkpoint_sha256": file_sha256(
                           best_path if os.path.exists(best_path) else os.path.join(args.ckpt_dir, "last.pt")),
                       "selected_epoch": selected_ckpt["epoch"],
                       "selection_metric": "validation macro OvR AUC",
                       "validation": json_metrics(val_m), "test": json_metrics(test_m),
                       "test_count": len(test_labels), "tta": False,
                       "evaluation_unit": "image", "limitations": limitations}
            if args.model_variant in AUDITED_VARIANTS:
                summary['test_predictions'] = os.path.abspath(args.test_pred_file)
                summary['validation_predictions'] = os.path.abspath(args.pred_file)
            summary.update(audited_run_metadata(args))
            if args.patient_map:
                summary.update({key: args.bach_split[key] for key in (
                    "grouping", "unknown_patient_policy", "assumptions", "group_counts",
                    "cross_split_known_patient_count", "patient_map_sha256")})
            summary_path = os.path.join(args.ckpt_dir, "summary.json")
            # 每次最终评估独立编号，已存在的结果永不覆盖。
            if os.path.exists(summary_path):
                index = 2
                while os.path.exists(os.path.join(args.ckpt_dir, f"summary_{index:02d}.json")):
                    index += 1
                summary_path = os.path.join(args.ckpt_dir, f"summary_{index:02d}.json")
            summary_path = write_new_json(summary_path, summary)
            logger.log(f"验证及测试指标已保存：{summary_path}")
        save_unlabeled_predictions(model, args, device, logger)
        return

    if test_loader is None:
        test_loader = val_loader
        logger.log("未找到独立 val/test 目录，最终评估改用模型选择用的 val。")
    use_pids = (args.val_pids if test_loader is val_loader
                else args.test_pids)

    if args.tta:
        labels, probs = predict_tta(model, test_loader, device)
    else:
        labels, probs = predict_probs(model, test_loader, device)

    patch_m = compute_metrics(labels, probs, ordinal_ranks=BACH_ORDINAL_RANKS)
    patch_m["loss"] = float("nan")
    if args.data_layout == "bracs":
        logger.log(format_metrics("test ROI 区域级（正式口径）", patch_m, args.class_names))
        logger.log("WSI 仅用于数据隔离；没有整片真值，不计算多数票切片指标。")
        if selected_ckpt.get("selection_policy") != selection_policy("bracs"):
            logger.log("[历史模型] 原 checkpoint 按 WSI 多数票验证指标选取；"
                       "本次仅按 ROI 标签评价，不追溯改写其选模历史。")
    else:
        sl_labels, sl_probs = slide_aggregate(use_pids, labels, probs)
        sl_m = compute_metrics(sl_labels, sl_probs, ordinal_ranks=BACH_ORDINAL_RANKS)
        sl_m["loss"] = float("nan")
        logger.log(format_metrics("test patch 级（辅助参考）", patch_m, args.class_names))
        logger.log(format_metrics(
            f"test 单标签来源级（{len(sl_labels)} 个来源）", sl_m, args.class_names))

    if args.tta:
        n = save_predictions_probs(labels, probs, args, pids=use_pids)
    else:
        n = save_predictions(model, test_loader, device, args, pids=use_pids)
    logger.log(f"逐张预测已写入 {args.pred_file}（共 {n} 张，"
               f"类别：{args.class_names}）。")


if __name__ == "__main__":
    main()

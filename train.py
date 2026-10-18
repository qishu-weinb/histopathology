# -*- coding: utf-8 -*-
"""病理图像分类 —— 训练 / 断点续训 / 测试脚本

模型：SqueezeNetSEMauto + MobileViT-XXS 复合模型（见 model.py），支持任意类别数。
数据集要求：--data-dir 下含 train/（必需）与 val/ 或 test/（作为最终测试集），
每个类一个子目录（目录名即类名）。

依赖：torch, torchvision, timm, numpy

运行示例：
    python train.py --data-dir BACH/BACH --num-classes 4 --epochs 50 --batch-size 64

断点续训：默认自动从 --ckpt-dir/last.pt 恢复；日志写入 train.log 与 metrics.csv。
"""

import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import SqueezeNetSEMautoMobileViT

_CLASS_ZH = {
    "benign": "良性", "insitu": "原位癌", "invasive": "浸润癌", "normal": "正常",
    "0": "良性", "1": "恶性",  # 兼容旧的二分类数字目录
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def class_names(dataset):
    """由数据集目录名生成 {索引: 显示名}，未知类名回退为原目录名。"""
    return {i: _CLASS_ZH.get(str(c).lower(), c)
            for i, c in enumerate(dataset.classes)}


def extract_source_id(path, scheme="dataset_split"):
    """从 patch 文件名提取来源（切片/患者）id。

    两套历史命名，scheme 必须与文件名格式匹配（用错会静默泄漏）：
    - "bach"：{slide}_{x}_{y}.png，来源 id 是第 1 段（如 b001_0_112.png → b001）；
    - "dataset_split"：{class}_{idx}_{pid}_idx5_x{X}_y{Y}_class{C}.png，来源 id 是第 3 段。
    调用方随后必须用 validate_source_grouping 校验分组是否有效。
    """
    parts = os.path.basename(path).split("_")
    if scheme == "bach":
        return parts[0]
    if scheme == "dataset_split":
        return parts[2]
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
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        normalize,
    ])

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
            print(f"[warn] train 与 {held_root} 有 {n_overlap} 个同类相同来源 id，"
                  f"测试指标可能因泄漏虚高；建议按来源 id 重切 test。", flush=True)

    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(train_ds, val_idx)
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


def compute_metrics(labels, probs):
    """由标签与 softmax 概率计算分类指标。probs 形状 [N, C]。"""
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
    }


def format_metrics(name, m, class_names_map):
    """把指标格式化成一段可读文本。"""
    lines = [f"===== {name} ====="]
    lines.append(f"loss      : {m['loss']:.4f}")
    lines.append(f"accuracy  : {m['acc']:.4f}")
    lines.append(f"roc-auc   : {m['auc']:.4f}  (多分类为 one-vs-rest 宏平均)")
    lines.append(f"macro F1  : {m['macro_f1']:.4f}")
    for c in range(len(m["precision"])):
        lines.append(
            f"  {class_names_map.get(c, c)} : precision {m['precision'][c]:.4f}  "
            f"recall {m['recall'][c]:.4f}  f1 {m['f1'][c]:.4f}")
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
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, args,
                    logger, scaler=None, ema=None):
    """训练一个 epoch。scaler 非 None 时启用混合精度（AMP）；ema 非 None 时每个
    训练步后更新权重滑动平均。"""
    model.train()
    use_amp = scaler is not None
    amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
               if use_amp else torch.autocast(device_type="cpu", enabled=False))
    total_loss = 0.0
    total = 0
    correct = 0
    t0 = time.time()
    n_batches = len(loader)

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mixup / CutMix：按概率对整批混合（与 batch 内 flip(0) 配对，
        # 是常用的朴素实现；loss 用 lam 加权两份监督）
        r = np.random.rand()
        mix_lam, labels_b = None, None
        if args.cutmix > 0 and r < args.cutmix:
            mix_lam = float(np.random.beta(1, 1))
            y1, y2, x1, x2 = rand_bbox(images.size(2), images.size(3), mix_lam)
            images[:, :, y1:y2, x1:x2] = images.flip(0)[:, :, y1:y2, x1:x2]
            labels_b = labels.flip(0)
        elif args.mixup > 0 and r < args.cutmix + args.mixup:
            mix_lam = float(np.random.beta(1, 1))
            images = mix_lam * images + (1 - mix_lam) * images.flip(0)
            labels_b = labels.flip(0)

        optimizer.zero_grad()
        with amp_ctx:
            logits = model(images)
            if mix_lam is None:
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
    m = compute_metrics(labels, probs)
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
    """把 patch 概率按来源 id 取均值，聚合为切片级 (labels, probs)。

    这是论文/临床口径：一张切片（一个来源 id）只算一个样本。
    同一来源理论上是单一类别，这里取多数票防御异常标注。
    """
    groups = {}
    for pid, lab, prob in zip(pids, labels, probs):
        groups.setdefault(pid, []).append((int(lab), prob))
    sl_labels, sl_probs = [], []
    for pid, items in groups.items():
        labs = [l for l, _ in items]
        sl_labels.append(max(set(labs), key=labs.count))
        sl_probs.append(np.mean([p for _, p in items], axis=0))
    return np.asarray(sl_labels), np.vstack(sl_probs)


def rand_bbox(h, w, lam):
    """CutMix 随机框：框面积占比约为 1-lam。"""
    cut_h, cut_w = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
    return y1, y2, x1, x2


class ModelEMA:
    """权重指数滑动平均（EMA）：shadow = decay*shadow + (1-decay)*param。

    每个训练步后更新；评估与保存最优模型时换用 EMA 权重，可显著降低
    验证指标的抖动。非浮点 buffer（如 BN 的计数器）直接复制。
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
    m = compute_metrics(labels, probs)
    m["loss"] = float("nan")
    return m


def save_predictions_probs(labels, probs, args, pids=None):
    """把已算好的（可能是 TTA 平均的）预测写入 CSV，含来源 id 列便于复核。"""
    cn = getattr(args, "class_names", {})
    n_classes = probs.shape[1]
    path = args.pred_file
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


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, args,
                    scaler=None, ema=None, full=True):
    """full=True 存完整训练状态（last.pt 续训用）；
    full=False 只存模型权重（best.pt 部署/发布用，体积约为完整版的 1/4）。"""
    if not full:
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "best_metric": best_metric, "args": vars(args)}, path)
        return
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu",
                    scaler=None, ema=None):
    # weights_only=False：我们的 checkpoint 是含 args/epoch/best_metric 的完整训练状态，
    # 不适用 torch>=2.6 默认的 weights_only=True
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    return ckpt


def write_metrics_row(args, epoch, train_loss, train_acc, val_m, lr,
                      val_slide_auc):
    """把每个 epoch 的指标追加到 metrics.csv（列顺序固定，可重开续写）。"""
    path = args.metrics_file
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["epoch", "train_loss", "train_acc", "val_loss",
                        "val_acc", "val_auc", "val_macro_f1",
                        "val_slide_auc", "lr"])
        w.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}",
                    f"{val_m['loss']:.6f}", f"{val_m['acc']:.6f}",
                    f"{val_m['auc']:.6f}", f"{val_m['macro_f1']:.6f}",
                    f"{val_slide_auc:.6f}", f"{lr:.6e}"])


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
    p.add_argument("--input-size", type=int, default=128,
                   help="模型输入边长。patch 原图仅 50x50，放大到 224 并不增加信息；"
                        "128 已覆盖全部有效信息，且计算量约为 224 的 1/3")
    p.add_argument("--data-dir", default="dataset_split",
                   help="数据根目录，含 train/ 与 val/（或 test/）子目录，每个类一个子目录")
    p.add_argument("--pid-scheme", default="dataset_split",
                   choices=["bach", "dataset_split"],
                   help="来源 id 提取规则：bach=第 1 段，dataset_split=第 3 段；用错会校验报错")
    p.add_argument("--val-ratio", type=float, default=0.1,
                   help="从 train 中分层划出作为验证集的比例")
    p.add_argument("--seed", type=int, default=0,
                   help="数据划分与初始化的随机种子")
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

    # 运行
    p.add_argument("--device", default="", help="留空则自动选择 cuda/cpu")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    logger = Logger(args.log_file)

    logger.log(f"设备: {device}")
    logger.log(f"参数: {json.dumps(vars(args), ensure_ascii=False, indent=2)}")

    # ---- 数据（由你实现）----
    train_loader, val_loader, test_loader = get_dataloaders(args)

    # ---- 模型 / 优化器 / 损失 ----
    model = SqueezeNetSEMautoMobileViT(
        num_classes=args.num_classes,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        se_ratio=args.se_ratio,
        pretrained=args.pretrained,
        vit_variant=args.vit_variant,
    ).to(device)

    # 分层学习率：ViT 预训练主干用小学习率，其余（CNN/融合/分类头）用 --lr
    vit_ids = {id(p) for p in model.vit.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in vit_ids],
               "lr": args.lr},
              {"params": model.vit.parameters(),
               "lr": args.lr * args.vit_lr_scale}]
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
    criterion = nn.CrossEntropyLoss(weight=class_weights,
                                    label_smoothing=args.label_smoothing)

    # ---- 断点恢复 ----
    start_epoch = 0
    best_metric = float("-inf")
    resume_path = args.resume
    if resume_path == "auto":
        auto_path = os.path.join(args.ckpt_dir, "last.pt")
        resume_path = auto_path if os.path.exists(auto_path) else "none"

    ema = (ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None)
    if resume_path != "none" and resume_path and os.path.exists(resume_path):
        ckpt = load_checkpoint(resume_path, model, optimizer, scheduler,
                               device, scaler, ema)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_metric = ckpt.get("best_metric", float("-inf"))
        logger.log(f"已从 {resume_path} 恢复，从 epoch {start_epoch} 继续，"
                   f"best_metric={best_metric:.6f}")
    else:
        logger.log("未找到断点，从头开始训练。")

    monitor_loader = val_loader if val_loader is not None else test_loader
    if monitor_loader is None:
        raise ValueError("需要至少提供 val_loader 或 test_loader 之一。")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ---- 训练循环 ----
    logger.log(f"模型选择口径：切片级 val AUC（{len(set(args.val_pids))} 张切片），"
               f"patch 级指标仅作辅助参考。")
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc, elapsed = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args,
            logger, scaler, ema)

        # 评估时换用 EMA 权重（选模型与保存 best 也基于 EMA 权重）
        backup = None
        if ema is not None:
            backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema.shadow)
        val_m, val_labels, val_probs = evaluate(
            model, monitor_loader, criterion, device)
        sl_labels, sl_probs = slide_aggregate(args.val_pids, val_labels,
                                              val_probs)
        sl_m = compute_metrics(sl_labels, sl_probs)
        lr_now = optimizer.param_groups[0]["lr"]
        logger.log(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  |  "
            f"val_loss {val_m['loss']:.4f}  val_acc {val_m['acc']:.4f}  "
            f"val_auc {val_m['auc']:.4f}  |  "
            f"slice_val_auc {sl_m['auc']:.4f}  slice_val_f1 "
            f"{sl_m['macro_f1']:.4f}  (n={len(sl_labels)})  |  "
            f"lr {lr_now:.2e}  |  {elapsed:.1f}s")

        scheduler.step()
        write_metrics_row(args, epoch, train_loss, train_acc, val_m, lr_now,
                          sl_m["auc"])

        # 周期性保存 last（用于续训）：保存当前权重 + EMA 影子权重
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_checkpoint(os.path.join(args.ckpt_dir, "last.pt"), model,
                            optimizer, scheduler, epoch, best_metric, args,
                            scaler, ema)

        # 保存最优模型（切片级 val AUC；只存权重，供部署，体积约为完整版 1/4）
        if sl_m["auc"] > best_metric:
            best_metric = sl_m["auc"]
            save_checkpoint(os.path.join(args.ckpt_dir, "best.pt"), model,
                            optimizer, scheduler, epoch, best_metric, args,
                            full=False)
            logger.log(f"  -> 保存 best.pt（切片级 val AUC {best_metric:.4f}）")

        # 换回当前训练权重，再继续调度
        if backup is not None:
            model.load_state_dict(backup)

    # ---- 最终测试 ----
    logger.log("训练结束，加载 best.pt 在测试集上评估...")
    best_path = os.path.join(args.ckpt_dir, "best.pt")
    if os.path.exists(best_path):
        load_checkpoint(best_path, model, device=device)
    elif os.path.exists(os.path.join(args.ckpt_dir, "last.pt")):
        load_checkpoint(os.path.join(args.ckpt_dir, "last.pt"), model,
                        device=device)
        logger.log("未找到 best.pt，改用 last.pt 评估。")

    if test_loader is None:
        test_loader = val_loader
        logger.log("未找到独立 val/test 目录，最终评估改用模型选择用的 val。")
    use_pids = (args.val_pids if test_loader is val_loader
                else args.test_pids)

    if args.tta:
        labels, probs = predict_tta(model, test_loader, device)
    else:
        labels, probs = predict_probs(model, test_loader, device)

    patch_m = compute_metrics(labels, probs)
    patch_m["loss"] = float("nan")
    sl_labels, sl_probs = slide_aggregate(use_pids, labels, probs)
    sl_m = compute_metrics(sl_labels, sl_probs)
    sl_m["loss"] = float("nan")

    logger.log(format_metrics("test patch 级（辅助参考）", patch_m,
                              args.class_names))
    logger.log(format_metrics(
        f"test 切片级（正式口径，{len(sl_labels)} 张切片）", sl_m,
        args.class_names))

    if args.tta:
        n = save_predictions_probs(labels, probs, args, pids=use_pids)
    else:
        n = save_predictions(model, test_loader, device, args, pids=use_pids)
    logger.log(f"逐张预测已写入 {args.pred_file}（共 {n} 张，"
               f"类别：{args.class_names}）。")


if __name__ == "__main__":
    main()

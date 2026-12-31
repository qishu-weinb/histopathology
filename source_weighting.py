# -*- coding: utf-8 -*-
"""按来源（患者/原图）调整训练损失权重——单因素对照实验的实现。

动机（方案 docs/superpowers/plans/2026-10-28-experiment-integrity-and-next-model.md）：
BACH 迁移实验的 train 类别数量均衡（每类 60），但来源不均衡——良性类里
21 张图来自同一已知患者，该患者对梯度的贡献是单图患者的 21 倍。本模块只
调整每张图的损失权重，不改变采样：全部图片每轮仍各出现一次。

公式：来源 g 在类别 c 内有 n(g,c) 张训练图，原始权重 u = n(g,c)^(-alpha)；
alpha=0 退化为全 1（等价关闭）。u 在类内归一化到均值 1，使每类的总损失
尺度不变，只重新分配类内各来源的相对贡献。

约定：
- 权重由冻结的 train 清单（records 顺序 = train_subset 顺序）确定性计算，
  不引入额外随机数；断点恢复重算结果一致。
- 与 mixup/cutmix 互斥（混合样本的逐图权重语义未定义），调用方必须拒绝。
- 验证/测试评估不使用权重：SourceWeightedLoss 两参调用退回普通交叉熵。
"""

import hashlib
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


def pick_group_key(records):
    """来源分组字段：有患者映射时用 group_id，否则用原图 source_id。"""
    if records and "group_id" in records[0]:
        return "group_id"
    return "source_id"


def group_counts(records, group_key):
    """{类别: {来源组: 张数}}；group_key 是记录字典里用作来源的字段名。"""
    counts = {}
    for rec in records:
        c = int(rec["label"])
        g = rec[group_key]
        counts.setdefault(c, {})
        counts[c][g] = counts[c].get(g, 0) + 1
    return counts


def compute_source_weights(records, alpha, group_key=None):
    """按 records 顺序返回逐图损失权重（list[float]）。

    records 每项须含 label 与来源字段；group_key 省略时自动选择
    （group_id 优先，见 pick_group_key）。alpha<=0 时返回全 1。
    类内归一化：权重在同一类别内均值为 1，类间总损失尺度不变。
    """
    if alpha <= 0:
        return [1.0] * len(records)
    group_key = group_key or pick_group_key(records)
    counts = group_counts(records, group_key)
    raw = []
    for rec in records:
        c, g = int(rec["label"]), rec[group_key]
        raw.append((c, counts[c][g] ** (-alpha)))
    class_sum = {}
    class_n = {}
    for c, u in raw:
        class_sum[c] = class_sum.get(c, 0.0) + u
        class_n[c] = class_n.get(c, 0) + 1
    return [u / (class_sum[c] / class_n[c]) for c, u in raw]


def weights_sha256(weights):
    """权重向量的规范化摘要，写入配方合同防止静默改动。"""
    payload = json.dumps([round(float(w), 12) for w in weights],
                         sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def summarize_by_group(records, weights, group_key):
    """按 (类别, 来源组) 汇总总权重（等效"图片数"），供日志与台账核对。

    必须按类别分开：同一患者可在多个类别都有图，只按来源合并会把
    不同类内独立归一化的权重加到一起，得出错误结论。"""
    totals = {}
    for rec, w in zip(records, weights):
        k = (int(rec["label"]), rec[group_key])
        totals[k] = totals.get(k, 0.0) + float(w)
    return {k: round(v, 4) for k, v in sorted(totals.items())}


class WeightedSubset(Dataset):
    """给 (img, label) 数据集追加第三项逐图损失权重。

    不改变长度与顺序——全部图片每轮仍各出现一次，只改损失贡献。
    透传 targets，供类别权重等只读标签的调用方使用。"""

    def __init__(self, base, weights):
        if len(base) != len(weights):
            raise ValueError(f"权重数 {len(weights)} 与数据集长度 {len(base)} 不一致")
        self.base = base
        self.weights = [float(w) for w in weights]

    def __len__(self):
        return len(self.base)

    @property
    def targets(self):
        return self.base.targets

    def __getitem__(self, index):
        img, label = self.base[index]
        return img, label, self.weights[index]


class SourceWeightedLoss(nn.Module):
    """逐图加权交叉熵：CE(reduction='none') × 权重后取均值。

    均值口径：除以样本数而不是权重和——保持与关闭权重时相同的损失尺度，
    大来源组的梯度贡献按权重缩小，这正是实验要操纵的量。
    forward(logits, labels) 两参调用（验证/测试）退回普通加权 CE 均值。"""

    def __init__(self, class_weights=None, label_smoothing=0.0):
        super().__init__()
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def _ce(self, logits, labels, reduction):
        return F.cross_entropy(logits, labels, weight=self.class_weights,
                               label_smoothing=self.label_smoothing,
                               reduction=reduction)

    def forward(self, logits, labels, weights=None):
        if weights is None:
            return self._ce(logits, labels, "mean")
        per_sample = self._ce(logits, labels, "none")
        weights = weights.to(per_sample.device, dtype=per_sample.dtype)
        return (per_sample * weights).mean()

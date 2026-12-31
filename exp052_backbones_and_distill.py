# -*- coding: utf-8 -*-
"""实验 052（修订版）：经典蒸馏方法同池公平横评 (052-A) + 跨主流轻量骨干通用性评测 (052-B) + 患者簇统计评估。

核心职责：
1. 052-A（经典蒸馏方法同池对比，固定 2.17M fusion 学生 + 18,757 无标签池 30 轮 + 统一 051-A3 微调）：
   - `logits_kd` (Hinton 2015)：仅用无标签训练池中 `bracs_train` 子集拟合冻结 Midnight-12k 线性头（零 BACH/val/test 泄漏）生成软概率，KL(T=2.0) 预蒸馏；
   - `rkd` (Park et al. CVPR 2019 / DistillPath 关系项)：batch 内样本间归一化欧氏距离 Huber + 2.0 * 三元组夹角余弦 Huber 关系蒸馏；
   - `spatial_only_fitnets` (Romero 2015)：纯池化前 12x12 中间层空间特征对齐（无全局向量项）；
   - 对比已有 `047` (纯全局向量对齐) 与 `050-U` (`global_spatial`，全局 + 池化前 12x12 空间对齐)。
2. 052-B（跨 4 个主流标准轻量骨干通用性横评，配对比较 ImageNet 直接微调 vs 套用本框架）：
   - `mobilevit_xxs` (~0.95M, timm)
   - `shufflenet_v2_x1_0` (~1.26M, torchvision)
   - `mobilenet_v3_small` (~1.52M, torchvision)
   - `convnext_tiny` (~27.82M, torchvision)
3. 统计升级（回应评审必改 4）：
   - 主报告口径升级为按 BACH 221 个患者/来源簇整体有放回重采样的 Cluster Bootstrap (10,000 次) 95% CI 与双侧/单侧 p 值，
     同时并列 320 图级精确 McNemar 与单图 Bootstrap，严格硬编码封锁 `bach_test_80` 与 `bracs_test_326`（红线 1）。
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms

import train
from cv_grouped_splits import compute_oof_metrics, mcnemar_exact, paired_macro_f1_bootstrap
from eval_051_bracs_val_and_15fold import (
    _fast_macro_f1_4cls,
    _summarize_metric_list,
    enumerate_bracs_val_only,
    open_unique_path,
    parse_named_dirs,
    parse_pairs,
    paired_multirepeat_f1_bootstrap,
    preload_bracs_val_tensors,
)
from experiment_io import file_sha256, write_new_json
from extract_spatial_teacher_features import (
    N_SPATIAL_CELLS,
    check_not_c_drive,
    verify_completed_split,
)
from extract_teacher_features import atomic_torch_save, canonical_sha256
from image_preprocessing import resize_transform
from model import SqueezeNetSEMautoMobileViT
from run_cv_baseline_r import summarize_repeat_oof
from train_cv_anti_forgetting_051 import (
    BACH_CLASS_LABELS,
    BachFoldDataset,
    assert_redline1_fold_isolation,
    build_bach_whole_transforms,
    seed_everything,
    write_fold_predictions_csv,
)
from train_cv_distill_a import SOURCE_028_PATH, SOURCE_028_SHA256
from train_stage_b_pretrain import (
    MLPProjector,
    compute_pretrain_loss,
    standardize_and_l2_normalize,
)
from train_stage_b_spatial_pretrain import (
    SpatialProjector1x1,
    UnlabeledSpatialDataset,
    compute_spatial_pretrain_losses,
    compute_streaming_spatial_stats,
    expand_bracs_indices,
    pool_student_to_12x12,
    prepare_fg_weights,
)

ARCH_SPECS = {
    "fusion": {
        "spatial_ch": 512,
        "gap_dim": 512,
        "head_prefixes": ("fc.",),
        "family": "Hybrid Dual-Branch (CNN + MobileViT-XXS)",
    },
    "mobilevit_xxs": {
        "spatial_ch": 320,
        "gap_dim": 320,
        "head_prefixes": ("head.fc.",),
        "family": "Hybrid Single-Stream ViT (timm)",
    },
    "shufflenet_v2_x1_0": {
        "spatial_ch": 1024,
        "gap_dim": 1024,
        "head_prefixes": ("fc.",),
        "family": "Channel-Shuffle Pure CNN (torchvision)",
    },
    "mobilenet_v3_small": {
        "spatial_ch": 576,
        "gap_dim": 1024,
        "head_prefixes": ("classifier.3.",),
        "family": "Inverted-Residual + SE Edge CNN (torchvision)",
    },
    "convnext_tiny": {
        "spatial_ch": 768,
        "gap_dim": 768,
        "head_prefixes": ("classifier.2.",),
        "family": "Modern Large-Kernel ConvNet (torchvision)",
    },
}


def ensure_g_drive_caches(hf_home="G:/hf_cache", forbid_c_drive=True):
    if forbid_c_drive:
        check_not_c_drive(hf_home, forbid_c_drive=True)
    hf_p = Path(hf_home)
    torch_p = hf_p / "torch"
    os.environ["HF_HOME"] = str(hf_p)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_p / "hub")
    os.environ["TORCH_HOME"] = str(torch_p)
    hf_p.mkdir(parents=True, exist_ok=True)
    torch_p.mkdir(parents=True, exist_ok=True)


def build_arch_model(arch, num_classes=4, pretrained=False, hf_home="G:/hf_cache", forbid_c_drive=True):
    """构建指定架构的 4 类分类模型（推理期 100% 原生结构，零外挂模块）。"""
    if arch not in ARCH_SPECS:
        raise ValueError(f"不支持的架构：{arch}，可选：{list(ARCH_SPECS)}")
    if pretrained:
        ensure_g_drive_caches(hf_home=hf_home, forbid_c_drive=forbid_c_drive)

    if arch == "fusion":
        return SqueezeNetSEMautoMobileViT(
            num_classes=num_classes,
            fusion_dim=512,
            dropout=0.5,
            se_ratio=32,
            pretrained=pretrained,
            vit_variant="mobilevit_xxs",
            ordinal=False,
            model_variant="fusion",
        )
    if arch == "mobilevit_xxs":
        import timm
        return timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=num_classes)
    if arch == "shufflenet_v2_x1_0":
        w = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.shufflenet_v2_x1_0(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.convnext_tiny(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(arch)


def forward_arch_with_spatial_and_gap(model, arch, x):
    """统一前向提取 (logits, pre_gap_spatial_bchw, gap_vec_bd)，与原生 model(x) 严格逐位等价。"""
    if arch == "fusion":
        f_cnn = model.cnn(x)
        f_vit = model.vit.forward_features(x)
        if f_cnn.shape[2:] != f_vit.shape[2:]:
            f_vit = F.interpolate(f_vit, size=f_cnn.shape[2:], mode="bilinear", align_corners=False)
        f = torch.cat([f_cnn, f_vit], dim=1)
        pre_gap = model.fusion_act(model.fusion_bn(model.fusion_conv(f)))
        gap_vec = model.gap(pre_gap).flatten(1)
        logits = model.fc(model.dropout(gap_vec))
        return logits, pre_gap, gap_vec

    if arch == "mobilevit_xxs":
        pre_gap = model.forward_features(x)
        pooled = model.head.global_pool(pre_gap)
        gap_vec = model.head.flatten(pooled)
        logits = model.head.fc(model.head.drop(gap_vec))
        return logits, pre_gap, gap_vec

    if arch == "shufflenet_v2_x1_0":
        h = model.conv1(x)
        h = model.maxpool(h)
        h = model.stage2(h)
        h = model.stage3(h)
        h = model.stage4(h)
        pre_gap = model.conv5(h)
        gap_vec = pre_gap.mean(dim=(2, 3))
        logits = model.fc(gap_vec)
        return logits, pre_gap, gap_vec

    if arch == "mobilenet_v3_small":
        pre_gap = model.features(x)
        pooled = torch.flatten(model.avgpool(pre_gap), 1)
        # 经过 classifier[0] (Linear 576->1024) 与 classifier[1] (Hardswish) 得到 1024d 全局语义特征，使该层同步接受预蒸馏对齐
        gap_vec = model.classifier[1](model.classifier[0](pooled))
        logits = model.classifier[3](model.classifier[2](gap_vec))
        return logits, pre_gap, gap_vec

    if arch == "convnext_tiny":
        pre_gap = model.features(x)
        pooled = model.avgpool(pre_gap)
        gap_vec = model.classifier[1](model.classifier[0](pooled))
        logits = model.classifier[2](gap_vec)
        return logits, pre_gap, gap_vec

    raise ValueError(f"未知架构：{arch}")


# ---------------------------------------------------------------------------
# 052-A 经典蒸馏损失函数：RKD (Park et al. CVPR 2019) & Logits KD (Hinton 2015) & FitNets
# ---------------------------------------------------------------------------
def _pairwise_euclidean_dist(feats):
    """计算 batch 内两两欧氏距离矩阵 (B, B)，对角线严格置零并保证梯度数值稳定。"""
    f = feats.float()
    sq = (f * f).sum(dim=1, keepdim=True)
    dist_sq = (sq + sq.t() - 2.0 * (f @ f.t())).clamp_min(1e-12)
    eye_mask = torch.eye(f.shape[0], device=f.device, dtype=torch.bool)
    dist = torch.sqrt(dist_sq)
    return dist.masked_fill(eye_mask, 0.0)


def compute_rkd_loss(student_gap, teacher_global, w_dist=1.0, w_angle=2.0):
    """Park et al. (CVPR 2019) Relational Knowledge Distillation (距离关系 + 角度关系)。"""
    b = student_gap.shape[0]
    if b < 3:
        zero = student_gap.float().sum() * 0.0
        return zero, {"rkd_dist": 0.0, "rkd_angle": 0.0}

    s_f = F.normalize(student_gap.float(), dim=1, eps=1e-6)
    t_f = F.normalize(teacher_global.float(), dim=1, eps=1e-6)

    # 1) Distance-wise RKD
    off_diag = ~torch.eye(b, device=s_f.device, dtype=torch.bool)
    d_s = _pairwise_euclidean_dist(s_f)
    d_t = _pairwise_euclidean_dist(t_f)
    mean_s = d_s[off_diag].mean().clamp_min(1e-6)
    mean_t = d_t[off_diag].mean().clamp_min(1e-6)
    loss_dist = F.smooth_l1_loss(d_s[off_diag] / mean_s, d_t[off_diag] / mean_t)

    # 2) Angle-wise RKD: 对三元组 (i, j, k) 以 j 为顶点计算 cos <(x_i - x_j, x_k - x_j)
    diff_s = F.normalize(s_f.unsqueeze(0) - s_f.unsqueeze(1), dim=-1, eps=1e-6)  # (B_j, B_i, D)
    diff_t = F.normalize(t_f.unsqueeze(0) - t_f.unsqueeze(1), dim=-1, eps=1e-6)
    ang_s = torch.bmm(diff_s, diff_s.transpose(1, 2))  # (B_j, B_i, B_k)
    ang_t = torch.bmm(diff_t, diff_t.transpose(1, 2))

    idx = torch.arange(b, device=s_f.device)
    j_idx = idx.view(b, 1, 1)
    i_idx = idx.view(1, b, 1)
    k_idx = idx.view(1, 1, b)
    valid_triplets = (i_idx != j_idx) & (k_idx != j_idx) & (i_idx != k_idx)
    if valid_triplets.any():
        loss_angle = F.smooth_l1_loss(ang_s[valid_triplets], ang_t[valid_triplets])
    else:
        loss_angle = F.smooth_l1_loss(ang_s, ang_t)

    total = float(w_dist) * loss_dist + float(w_angle) * loss_angle
    return total, {
        "rkd_dist": float(loss_dist.detach().item()),
        "rkd_angle": float(loss_angle.detach().item()),
    }


def build_zero_leak_teacher_soft_logits(train_records, tr_global_feats, va_global_feats, c_val=0.01):
    """仅利用无标签训练池中已有的 `bracs_train` 子集拟合老师 4 类软 logits 生成器（零 BACH/val/test 接触）。"""
    tr_np = tr_global_feats.float().numpy() if torch.is_tensor(tr_global_feats) else np.asarray(tr_global_feats, dtype=np.float32)
    va_np = va_global_feats.float().numpy() if torch.is_tensor(va_global_feats) else np.asarray(va_global_feats, dtype=np.float32)

    labeled_idx = []
    labeled_y = []
    for i, rec in enumerate(train_records):
        if rec.get("source") == "bracs_train":
            folder = Path(rec["path"]).parent.name
            if folder in train.BRACS_CLASS_TO_BACH:
                labeled_idx.append(i)
                labeled_y.append(int(train.BRACS_CLASS_TO_BACH[folder]))

    if len(set(labeled_y)) < 4:
        raise ValueError(f"无标签训练池中的 bracs_train 未覆盖全部 4 类，仅发现类别：{sorted(set(labeled_y))}")

    sc = StandardScaler()
    X_fit = sc.fit_transform(tr_np[labeled_idx])
    clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", random_state=0)
    clf.fit(X_fit, np.array(labeled_y, dtype=np.int64))

    tr_logits = clf.decision_function(sc.transform(tr_np)).astype(np.float32)
    va_logits = clf.decision_function(sc.transform(va_np)).astype(np.float32)
    return torch.from_numpy(tr_logits), torch.from_numpy(va_logits), len(labeled_idx)


def compute_logits_kd_loss(student_logits, teacher_logits, temperature=2.0):
    t = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / t, dim=1)
    p_t = F.softmax(teacher_logits.float() / t, dim=1)
    loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)
    agree = float((student_logits.argmax(dim=1) == teacher_logits.argmax(dim=1)).float().mean().detach().item())
    return loss, agree


class UnlabeledGlobalOrLogitsDataset(Dataset):
    """用于 RKD / Logits-KD / Global-Only 的高速无标签数据集（无需读取 8.3GB spatial_tokens.mmap）。"""

    def __init__(self, records, sample_indices, targets_tensor, input_size=384, is_train=True):
        self.records = records
        self.sample_indices = list(sample_indices)
        self.targets = targets_tensor
        self.is_train = bool(is_train)
        if self.is_train:
            self.tf = transforms.Compose([
                resize_transform(input_size, "stretch"),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomChoice([
                    transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)
                ]),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                resize_transform(input_size, "stretch"),
                transforms.ToTensor(),
                transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, pos):
        orig_idx = self.sample_indices[pos]
        with Image.open(self.records[orig_idx]["path"]) as im:
            img = self.tf(im.convert("RGB"))
        return img, self.targets[orig_idx]


# ---------------------------------------------------------------------------
# 阶段 B-1 统一预蒸馏主函数
# ---------------------------------------------------------------------------
def run_exp052_pretrain(
    pool_manifest_path,
    spatial_feats_dir,
    output_dir,
    arch="fusion",
    distill_method="global_spatial",
    init_mode="default",
    init_path=SOURCE_028_PATH,
    epochs=30,
    warmup_epochs=3,
    batch_size=32,
    lr=2e-4,
    proj_lr=1e-3,
    min_lr_ratio=0.05,
    weight_decay=1e-4,
    bracs_repeat=2,
    kd_temperature=2.0,
    spatial_stats_cache=None,
    input_size=384,
    workers=2,
    seed=0,
    device=None,
    hf_home="G:/hf_cache",
    forbid_c_drive=True,
):
    if distill_method not in ("global_spatial", "spatial_only_fitnets", "rkd", "logits_kd", "global_only"):
        raise ValueError(f"不支持的 distill_method：{distill_method}")
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    seed_everything(int(seed))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "pretrain_best.pt"
    last_ckpt = out_dir / "last.pt"

    manifest = json.loads(Path(pool_manifest_path).read_text(encoding="utf-8"))
    feats_dir = Path(spatial_feats_dir)
    contract = json.loads((feats_dir / "contract.json").read_text(encoding="utf-8"))
    csha = canonical_sha256(contract)

    tr_g_pack = torch.load(feats_dir / "train" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    va_g_pack = torch.load(feats_dir / "val" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    if tr_g_pack.get("contract_sha256") != csha or va_g_pack.get("contract_sha256") != csha:
        raise ValueError("global_cls_mean.pt 合同哈希不匹配。")
    tr_g_norm, va_g_norm = standardize_and_l2_normalize(tr_g_pack["feats"], va_g_pack["feats"])

    needs_spatial = distill_method in ("global_spatial", "spatial_only_fitnets")
    spatial_dim = int(contract["spatial_dim"])
    global_dim = int(contract["global_dim"])
    tr_indices = expand_bracs_indices(manifest["train"], bracs_repeat=bracs_repeat)
    va_indices = list(range(len(manifest["val"])))

    sp_mean_dev = sp_std_dev = None
    n_kd_fit = 0
    if needs_spatial:
        if not verify_completed_split(feats_dir / "train", contract, len(manifest["train"])):
            raise ValueError("train 空间特征缓存校验失败。")
        if not verify_completed_split(feats_dir / "val", contract, len(manifest["val"])):
            raise ValueError("val 空间特征缓存校验失败。")
        tr_w_pack = torch.load(feats_dir / "train" / "fg_weights.pt", map_location="cpu", weights_only=True)
        va_w_pack = torch.load(feats_dir / "val" / "fg_weights.pt", map_location="cpu", weights_only=True)
        tr_fg = prepare_fg_weights(tr_w_pack["weights"], fg_mode="uniform")
        va_fg = prepare_fg_weights(va_w_pack["weights"], fg_mode="uniform")
        tr_mmap = feats_dir / "train" / "spatial_tokens.mmap"
        va_mmap = feats_dir / "val" / "spatial_tokens.mmap"

        stats_p = Path(spatial_stats_cache) if spatial_stats_cache else (out_dir / "spatial_train_stats.pt")
        if stats_p.is_file():
            st_pack = torch.load(stats_p, map_location="cpu", weights_only=True)
            if st_pack.get("contract_sha256") == csha:
                sp_mean, sp_std = st_pack["sp_mean"], st_pack["sp_std"]
            else:
                sp_mean, sp_std = compute_streaming_spatial_stats(tr_mmap, len(manifest["train"]), spatial_dim)
                atomic_torch_save({"contract_sha256": csha, "sp_mean": sp_mean, "sp_std": sp_std}, out_dir / "spatial_train_stats.pt")
        else:
            sp_mean, sp_std = compute_streaming_spatial_stats(tr_mmap, len(manifest["train"]), spatial_dim)
            atomic_torch_save({"contract_sha256": csha, "sp_mean": sp_mean, "sp_std": sp_std}, out_dir / "spatial_train_stats.pt")
        sp_mean_dev = sp_mean.to(device)
        sp_std_dev = sp_std.to(device)

        train_ds = UnlabeledSpatialDataset(
            manifest["train"], tr_indices, tr_g_norm, tr_fg, tr_mmap, len(manifest["train"]),
            spatial_dim, input_size=input_size, is_train=True,
        )
        val_ds = UnlabeledSpatialDataset(
            manifest["val"], va_indices, va_g_norm, va_fg, va_mmap, len(manifest["val"]),
            spatial_dim, input_size=input_size, is_train=False,
        )
    elif distill_method == "logits_kd":
        tr_logits, va_logits, n_kd_fit = build_zero_leak_teacher_soft_logits(
            manifest["train"], tr_g_pack["feats"], va_g_pack["feats"], c_val=0.01
        )
        train_ds = UnlabeledGlobalOrLogitsDataset(manifest["train"], tr_indices, tr_logits, input_size=input_size, is_train=True)
        val_ds = UnlabeledGlobalOrLogitsDataset(manifest["val"], va_indices, va_logits, input_size=input_size, is_train=False)
    else:
        # rkd 或 global_only
        train_ds = UnlabeledGlobalOrLogitsDataset(manifest["train"], tr_indices, tr_g_norm, input_size=input_size, is_train=True)
        val_ds = UnlabeledGlobalOrLogitsDataset(manifest["val"], va_indices, va_g_norm, input_size=input_size, is_train=False)

    # 初始化学生主干：fusion 默认从 028 初始化以保持与 047/050-U 单因素一致；4 大标准骨干从官方 ImageNet-1k 初始化
    init_sha = None
    if arch == "fusion" and init_mode in ("default", "ckpt") and init_path and Path(init_path).is_file():
        model = build_arch_model("fusion", num_classes=4, pretrained=False, hf_home=hf_home, forbid_c_drive=forbid_c_drive)
        ck0 = torch.load(init_path, map_location="cpu", weights_only=False)
        st0 = ck0["model"] if isinstance(ck0, dict) and "model" in ck0 else ck0
        model.load_state_dict(st0, strict=True)
        init_sha = file_sha256(init_path)
    else:
        use_in1k = (init_mode != "scratch")
        model = build_arch_model(arch, num_classes=4, pretrained=use_in1k, hf_home=hf_home, forbid_c_drive=forbid_c_drive)
        init_sha = "imagenet1k" if use_in1k else "scratch"
    model.to(device)

    spec = ARCH_SPECS[arch]
    proj_global = MLPProjector(spec["gap_dim"], 1024, global_dim).to(device)
    proj_spatial = SpatialProjector1x1(spec["spatial_ch"], 768, spatial_dim).to(device)

    param_groups = [{"params": model.parameters(), "lr": float(lr), "weight_decay": float(weight_decay)}]
    if distill_method in ("global_spatial", "global_only"):
        param_groups.append({"params": proj_global.parameters(), "lr": float(proj_lr), "weight_decay": float(weight_decay)})
    if distill_method in ("global_spatial", "spatial_only_fitnets"):
        param_groups.append({"params": proj_spatial.parameters(), "lr": float(proj_lr), "weight_decay": float(weight_decay)})
    optimizer = AdamW(param_groups)

    def _lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pretrain_contract = {
        "schema": "exp052-pretrain-v1",
        "arch": arch,
        "distill_method": distill_method,
        "init_sha": init_sha,
        "teacher_contract_sha256": csha,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "proj_lr": float(proj_lr),
        "bracs_repeat": int(bracs_repeat),
        "kd_temperature": float(kd_temperature),
        "input_size": int(input_size),
        "seed": int(seed),
    }

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = -1
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if ck.get("pretrain_contract") != pretrain_contract:
            raise ValueError(f"预蒸馏断点合同不匹配：{last_ckpt}")
        saved_ep = int(ck["epoch"])
        if saved_ep >= int(epochs) - 1 and best_ckpt.is_file():
            print(f"[Skip] Pretrain {out_dir} 已完成全部 {epochs} 轮，幂等跳过。", flush=True)
            return {"best_epoch": int(ck["best_epoch"]), "best_val_loss": float(ck["best_val_loss"]),
                    "pretrain_best_path": str(best_ckpt), "pretrain_best_sha256": file_sha256(best_ckpt)}
        model.load_state_dict(ck["model"], strict=True)
        proj_global.load_state_dict(ck["proj_global"], strict=True)
        proj_spatial.load_state_dict(ck["proj_spatial"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = saved_ep + 1
        best_val_loss = float(ck["best_val_loss"])
        best_epoch = int(ck["best_epoch"])

    use_pin = use_amp
    loader_kw = dict(num_workers=int(workers), pin_memory=use_pin, persistent_workers=(int(workers) > 0))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        drop_last=(len(train_ds) >= batch_size), **loader_kw,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        drop_last=(distill_method == "rkd" and len(val_ds) >= batch_size), **loader_kw,
    )

    attempt = 0
    while (out_dir / f"pretrain_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = out_dir / f"pretrain_attempt_{attempt:03d}.log"
    metrics_csv = out_dir / "pretrain_metrics.csv"
    write_header = not metrics_csv.is_file()

    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    def _step_loss(batch_data):
        if needs_spatial:
            img, g_norm, sp_raw, fg_w = [t.to(device, non_blocking=True) for t in batch_data]
            _, pre_gap, gap_vec = forward_arch_with_spatial_and_gap(model, arch, img)
            if distill_method == "global_spatial":
                loss, st = compute_spatial_pretrain_losses(
                    pre_gap, gap_vec, g_norm, sp_raw, fg_w,
                    proj_global, proj_spatial, sp_mean_dev, sp_std_dev,
                    alpha_spatial=1.0, beta_rel=0.0,
                )
                return loss, {"loss": float(loss.detach()), "aux1": st["global_cos"], "aux2": st["spatial_cos"]}
            # spatial_only_fitnets: 严格去掉 L_global，仅对齐池化前 12x12 中间层空间特征
            student_12 = pool_student_to_12x12(pre_gap)
            t_sp_std = (sp_raw.float() - sp_mean_dev) / sp_std_dev
            t_sp_norm = F.normalize(t_sp_std, dim=-1, eps=1e-6)
            pred_sp = proj_spatial(student_12).permute(0, 2, 3, 1).reshape(img.shape[0], N_SPATIAL_CELLS, -1)
            pred_sp_norm = F.normalize(pred_sp.float(), dim=-1, eps=1e-6)
            sp_cos = (pred_sp_norm * t_sp_norm).sum(dim=-1)
            loss = (1.0 - sp_cos).mean()
            return loss, {"loss": float(loss.detach()), "aux1": 0.0, "aux2": float(sp_cos.mean().detach())}

        img, target = batch_data[0].to(device, non_blocking=True), batch_data[1].to(device, non_blocking=True)
        logits, _, gap_vec = forward_arch_with_spatial_and_gap(model, arch, img)
        if distill_method == "logits_kd":
            loss, agree = compute_logits_kd_loss(logits, target, temperature=kd_temperature)
            return loss, {"loss": float(loss.detach()), "aux1": agree, "aux2": 0.0}
        if distill_method == "rkd":
            loss, rst = compute_rkd_loss(gap_vec, target, w_dist=1.0, w_angle=2.0)
            return loss, {"loss": float(loss.detach()), "aux1": rst["rkd_dist"], "aux2": rst["rkd_angle"]}
        if distill_method == "global_only":
            loss, gcos, _ = compute_pretrain_loss(gap_vec, target, proj_global)
            return loss, {"loss": float(loss.detach()), "aux1": float(gcos), "aux2": 0.0}
        raise ValueError(distill_method)

    try:
        with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
            mwriter = csv.writer(mfh)
            if write_header:
                mwriter.writerow(["epoch", "lr", "tr_loss", "tr_aux1", "tr_aux2", "va_loss", "va_aux1", "va_aux2", "vram_mib"])
            hdr = (
                f"[Exp052 Pretrain] arch={arch} method={distill_method} n_tr={len(train_ds)} n_va={len(val_ds)} "
                f"n_kd_fit={n_kd_fit} start_ep={start_epoch}/{epochs} init={init_sha[:12]} device={device}"
            )
            print(hdr, file=log, flush=True)
            print(hdr, flush=True)

            for ep in range(start_epoch, int(epochs)):
                model.train()
                proj_global.train()
                proj_spatial.train()
                tr_sums = {"loss": 0.0, "aux1": 0.0, "aux2": 0.0}
                n_tr_b = 0
                for batch_data in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss, st = _step_loss(batch_data)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite pretrain loss at ep={ep}: {loss}")
                    if use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                    for k in tr_sums:
                        tr_sums[k] += st[k]
                    n_tr_b += 1

                cur_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()
                for k in tr_sums:
                    tr_sums[k] /= max(1, n_tr_b)

                model.eval()
                proj_global.eval()
                proj_spatial.eval()
                va_sums = {"loss": 0.0, "aux1": 0.0, "aux2": 0.0}
                n_va_b = 0
                with torch.inference_mode():
                    for batch_data in val_loader:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            _, vst = _step_loss(batch_data)
                        for k in va_sums:
                            va_sums[k] += vst[k]
                        n_va_b += 1
                for k in va_sums:
                    va_sums[k] /= max(1, n_va_b)

                vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_amp else 0.0
                is_best = va_sums["loss"] < best_val_loss
                if is_best:
                    best_val_loss = float(va_sums["loss"])
                    best_epoch = int(ep)
                    clean_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
                    best_payload = {
                        "epoch": int(ep),
                        "best_val_loss": best_val_loss,
                        "model": clean_state,
                        "args": {
                            "arch": arch,
                            "model_variant": arch,
                            "num_classes": 4,
                            "class_labels": list(BACH_CLASS_LABELS),
                            "input_size": int(input_size),
                            "resize_mode": "stretch",
                            "fusion_dim": 512 if arch == "fusion" else spec["gap_dim"],
                            "dropout": 0.5 if arch == "fusion" else 0.0,
                            "se_ratio": 32 if arch == "fusion" else 0,
                            "vit_variant": "mobilevit_xxs" if arch == "fusion" else "",
                            "ordinal": False,
                        },
                        "pretrain_contract": pretrain_contract,
                    }
                    atomic_torch_save(best_payload, best_ckpt)

                atomic_torch_save({
                    "epoch": int(ep),
                    "best_val_loss": float(best_val_loss),
                    "best_epoch": int(best_epoch),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "proj_global": {k: v.detach().cpu() for k, v in proj_global.state_dict().items()},
                    "proj_spatial": {k: v.detach().cpu() for k, v in proj_spatial.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "pretrain_contract": pretrain_contract,
                }, last_ckpt)

                mwriter.writerow([
                    ep, f"{cur_lr:.8f}",
                    f"{tr_sums['loss']:.6f}", f"{tr_sums['aux1']:.6f}", f"{tr_sums['aux2']:.6f}",
                    f"{va_sums['loss']:.6f}", f"{va_sums['aux1']:.6f}", f"{va_sums['aux2']:.6f}",
                    f"{vram_mib:.1f}",
                ])
                mfh.flush()
                if ep == 0 or (ep + 1) % 5 == 0 or ep == int(epochs) - 1 or is_best:
                    msg = (
                        f"ep={ep:02d} lr={cur_lr:.2e} tr={tr_sums['loss']:.4f}({tr_sums['aux1']:.4f},{tr_sums['aux2']:.4f}) "
                        f"va={va_sums['loss']:.4f}({va_sums['aux1']:.4f},{va_sums['aux2']:.4f}) vram={vram_mib:.0f}MiB"
                        + (" *BEST*" if is_best else "")
                    )
                    print(msg, file=log, flush=True)
                    print(f"  [{arch}:{distill_method}] {msg}", flush=True)
    finally:
        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

    res = {
        "arch": arch,
        "distill_method": distill_method,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "pretrain_best_path": str(best_ckpt),
        "pretrain_best_sha256": file_sha256(best_ckpt),
    }
    (out_dir / "pretrain_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# 阶段 B-2 多骨干统一分组 CV 微调（支持 ImageNet 基线 & 预蒸馏 L2-SP 微调）
# ---------------------------------------------------------------------------
def _is_head_param(arch, param_name):
    prefixes = ARCH_SPECS[arch]["head_prefixes"]
    return any(param_name.startswith(pref) for pref in prefixes)


def _snapshot_arch_backbone_anchor(model, arch, device):
    anchor = {}
    for name, p in model.named_parameters():
        if _is_head_param(arch, name):
            continue
        if p.is_floating_point():
            t = p.detach().float().clone().to(device)
            t.requires_grad_(False)
            anchor[name] = t
    return anchor


def _compute_arch_l2sp(model, anchor_params, lambda_sp):
    sq_sum = None
    for name, p in model.named_parameters():
        if name in anchor_params:
            diff = p.float() - anchor_params[name]
            term = (diff * diff).sum()
            sq_sum = term if sq_sum is None else (sq_sum + term)
    if sq_sum is None:
        z = next(model.parameters()).sum() * 0.0
        return z, 0.0
    drift = float(sq_sum.detach().item())
    if float(lambda_sp) <= 0.0:
        return sq_sum * 0.0, drift
    return 0.5 * float(lambda_sp) * sq_sum, drift


def finetune_single_fold_052(
    cv_manifest,
    repeat_idx,
    fold_idx,
    fold_dir,
    arch="fusion",
    init_mode="ckpt",
    init_from=None,
    lambda_sp=0.2,
    epochs=50,
    batch_size=16,
    lr=2e-5,
    min_lr=2e-6,
    fc_lr=5e-4,
    fc_min_lr=5e-5,
    weight_decay=1e-4,
    backbone_weight_decay=None,
    input_size=384,
    seed=0,
    workers=2,
    device="cuda",
    hf_home="G:/hf_cache",
    forbid_c_drive=True,
):
    check_not_c_drive(fold_dir, forbid_c_drive=forbid_c_drive)
    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(seed))

    rep = cv_manifest["repeats"][repeat_idx]
    fold = rep["folds"][fold_idx]
    pool = cv_manifest["pool"]
    train_rows = [pool[i] for i in fold["train_indices"]]
    val_rows = [pool[i] for i in fold["val_indices"]]
    assert_redline1_fold_isolation(cv_manifest, train_rows, val_rows)

    split_manifest = {
        "schema": "bach-grouped-cv-fold-v1",
        "data_dir": os.path.abspath(cv_manifest["data_dir"]),
        "repeat": int(repeat_idx),
        "repeat_seed": int(rep["seed"]),
        "fold": int(fold_idx),
        "input_size": int(input_size),
        "grouping": cv_manifest["grouping"],
        "class_to_idx": {c: i for i, c in enumerate(BACH_CLASS_LABELS)},
        "train": train_rows,
        "val": val_rows,
    }
    split_path = fold_dir / "split.json"
    if split_path.is_file():
        if json.loads(split_path.read_text(encoding="utf-8")) != split_manifest:
            raise ValueError(f"split.json 与当前折不一致：{split_path}")
    else:
        write_new_json(split_path, split_manifest)

    if init_mode == "ckpt":
        if not init_from or not Path(init_from).is_file():
            raise FileNotFoundError(f"缺少预蒸馏权重：{init_from}")
        init_sha = file_sha256(init_from)
        model = build_arch_model(arch, num_classes=4, pretrained=False, hf_home=hf_home, forbid_c_drive=forbid_c_drive)
        ck0 = torch.load(init_from, map_location="cpu", weights_only=False)
        st0 = ck0["model"] if isinstance(ck0, dict) and "model" in ck0 else ck0
        model.load_state_dict(st0, strict=True)
    elif init_mode in ("imagenet", "scratch"):
        seed_everything(int(seed))  # 保证新 4 类分类层随机初始化跨实验严格可复现
        use_pre = (init_mode == "imagenet")
        model = build_arch_model(arch, num_classes=4, pretrained=use_pre, hf_home=hf_home, forbid_c_drive=forbid_c_drive)
        init_sha = "imagenet1k" if use_pre else "scratch"
    else:
        raise ValueError(f"未知 init_mode：{init_mode}")
    model.to(device)
    anchor_params = _snapshot_arch_backbone_anchor(model, arch, device)

    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_head_param(arch, name):
            head_params.append(p)
        else:
            bb_params.append(p)

    if backbone_weight_decay is not None:
        bb_wd = float(backbone_weight_decay)
    else:
        bb_wd = 0.0 if float(lambda_sp) > 0.0 else float(weight_decay)
    optimizer = AdamW([
        {"name": "backbone", "params": bb_params, "lr": float(lr), "weight_decay": bb_wd},
        {"name": "head", "params": head_params, "lr": float(fc_lr), "weight_decay": float(weight_decay)},
    ])

    def _cos(epochs_n, base_l, min_l):
        fl = float(min_l) / max(float(base_l), 1e-12)
        dn = max(1, int(epochs_n))
        return lambda ep: fl + (1.0 - fl) * 0.5 * (1.0 + math.cos(math.pi * min(max(float(ep) / dn, 0.0), 1.0)))

    scheduler = LambdaLR(optimizer, lr_lambda=[_cos(epochs, lr, min_lr), _cos(epochs, fc_lr, fc_min_lr)])
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    fold_contract = {
        "schema": "exp052-cv-finetune-v1",
        "arch": arch,
        "init_mode": init_mode,
        "init_sha": init_sha,
        "repeat": int(repeat_idx),
        "fold": int(fold_idx),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "min_lr": float(min_lr),
        "fc_lr": float(fc_lr),
        "fc_min_lr": float(fc_min_lr),
        "weight_decay": float(weight_decay),
        "backbone_wd": bb_wd,
        "lambda_sp": float(lambda_sp),
        "input_size": int(input_size),
        "seed": int(seed),
    }

    last_ckpt = fold_dir / "last.pt"
    best_ckpt = fold_dir / "best.pt"
    pred_csv = fold_dir / "val_predictions.csv"
    val_summary_json = fold_dir / "validation_summary.json"

    start_epoch = 0
    best_auc = float("-inf")
    best_epoch = -1
    prev_elapsed = 0.0
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if ck.get("exp052_contract") != fold_contract:
            raise ValueError(f"断点合同不一致：{last_ckpt}")
        saved_ep = int(ck["epoch"])
        if saved_ep >= int(epochs) - 1 and best_ckpt.is_file() and pred_csv.is_file() and val_summary_json.is_file():
            print(f"[Skip] {arch} r{repeat_idx}f{fold_idx} 已完成全部 {epochs} 轮，幂等跳过。", flush=True)
            return json.loads(val_summary_json.read_text(encoding="utf-8"))
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = saved_ep + 1
        best_auc = float(ck["best_auc"])
        best_epoch = int(ck["best_epoch"])
        prev_elapsed = float(ck.get("elapsed_sec", 0.0))

    train_tf, eval_tf = build_bach_whole_transforms(input_size=input_size)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    train_ds = BachFoldDataset(photos_root, train_rows, train_tf)
    val_ds = BachFoldDataset(photos_root, val_rows, eval_tf)
    loader_kw = dict(num_workers=int(workers), pin_memory=use_amp, persistent_workers=(int(workers) > 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    attempt = 0
    while (fold_dir / f"train_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = fold_dir / f"train_attempt_{attempt:03d}.log"
    metrics_csv = fold_dir / "metrics.csv"
    write_header = not metrics_csv.is_file()

    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    @torch.inference_mode()
    def _eval():
        model.eval()
        ps, ys = [], []
        for xv, yv in val_loader:
            lg = model(xv.to(device, non_blocking=True))
            ps.append(torch.softmax(lg.float(), dim=1).cpu().numpy())
            ys.append(yv.numpy())
        p_all = np.concatenate(ps, axis=0)
        y_all = np.concatenate(ys, axis=0).astype(np.int64)
        pr_all = p_all.argmax(axis=1).astype(np.int64)
        return compute_oof_metrics(y_all, p_all, pr_all), p_all, pr_all, y_all

    with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
        mwriter = csv.writer(mfh)
        if write_header:
            mwriter.writerow([
                "epoch", "lr_bb", "lr_fc", "train_total", "train_ce", "train_l2sp", "drift_sq",
                "val_acc", "val_macro_f1", "val_macro_auc", "val_benign_rec", "c2b", "c2nm",
            ])
        hdr = (
            f"[Exp052 Finetune] arch={arch} init={init_mode}({init_sha[:12]}) r{repeat_idx}f{fold_idx} "
            f"ep={start_epoch}/{epochs} sp={lambda_sp} lr={lr}->{min_lr} fc_lr={fc_lr}->{fc_min_lr}"
        )
        print(hdr, file=log, flush=True)
        print(hdr, flush=True)

        for ep in range(start_epoch, int(epochs)):
            model.train()
            s_tot = s_ce = s_sp = last_drift = 0.0
            nb = 0
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb)
                    loss_ce = F.cross_entropy(logits, yb)
                loss_sp, last_drift = _compute_arch_l2sp(model, anchor_params, lambda_sp)
                loss = loss_ce.float() + loss_sp
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                s_tot += float(loss.detach().item())
                s_ce += float(loss_ce.detach().item())
                s_sp += float(loss_sp.detach().item())
                nb += 1

            lr_bb_now = float(optimizer.param_groups[0]["lr"])
            lr_fc_now = float(optimizer.param_groups[1]["lr"])
            scheduler.step()
            dn = max(1, nb)

            val_m, _, _, _ = _eval()
            is_best = float(val_m["macro_auc"]) > best_auc
            if is_best:
                best_auc = float(val_m["macro_auc"])
                best_epoch = int(ep)
                spec = ARCH_SPECS[arch]
                atomic_torch_save({
                    "epoch": int(ep),
                    "best_metric": best_auc,
                    "selection_policy": train.selection_policy("bach-whole"),
                    "model": {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                    "args": {
                        "arch": arch,
                        "model_variant": arch,
                        "num_classes": 4,
                        "class_labels": list(BACH_CLASS_LABELS),
                        "input_size": int(input_size),
                        "resize_mode": "stretch",
                        "fusion_dim": 512 if arch == "fusion" else spec["gap_dim"],
                        "dropout": 0.5 if arch == "fusion" else 0.0,
                        "se_ratio": 32 if arch == "fusion" else 0,
                        "vit_variant": "mobilevit_xxs" if arch == "fusion" else "",
                        "ordinal": False,
                        "data_layout": "bach-whole",
                        "init_from_sha256": init_sha,
                        "exp052_contract": fold_contract,
                    },
                }, best_ckpt)

            atomic_torch_save({
                "epoch": int(ep),
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "elapsed_sec": float(prev_elapsed + (time.perf_counter() - t0)),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "exp052_contract": fold_contract,
            }, last_ckpt)

            mwriter.writerow([
                ep, f"{lr_bb_now:.8f}", f"{lr_fc_now:.8f}",
                f"{s_tot / dn:.6f}", f"{s_ce / dn:.6f}", f"{s_sp / dn:.6f}", f"{last_drift:.6f}",
                f"{val_m['acc']:.6f}", f"{val_m['macro_f1']:.6f}", f"{val_m['macro_auc']:.6f}",
                f"{val_m['per_class_recall'][0]:.6f}", val_m["cancer_to_benign"], val_m["cancer_to_nonmalignant"],
            ])
            mfh.flush()
            if ep == 0 or (ep + 1) % 10 == 0 or ep == int(epochs) - 1 or is_best:
                msg = (
                    f"ep={ep:02d} ce={s_ce / dn:.4f} sp={s_sp / dn:.4f} drift2={last_drift:.3f} | "
                    f"val_F1={val_m['macro_f1']:.4f} AUC={val_m['macro_auc']:.4f} ben={val_m['per_class_recall'][0]:.3f} "
                    f"c2nm={val_m['cancer_to_nonmalignant']}" + (" *BEST*" if is_best else "")
                )
                print(msg, file=log, flush=True)
                print(f"  [{arch}:r{repeat_idx}f{fold_idx}] {msg}", flush=True)

    best_obj = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_obj["model"], strict=True)
    model.to(device).eval()
    _, best_drift = _compute_arch_l2sp(model, anchor_params, 0.0)
    final_m, probs, preds, y_true = _eval()
    write_fold_predictions_csv(pred_csv, val_rows, probs, preds, y_true)
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_amp else 0.0
    summary = {
        "schema": "exp052-fold-validation-summary-v1",
        "arch": arch,
        "init_mode": init_mode,
        "repeat": int(repeat_idx),
        "fold": int(fold_idx),
        "best_epoch": int(best_obj["epoch"]),
        "best_macro_auc": float(best_obj["best_metric"]),
        "best_ckpt_sha256": file_sha256(best_ckpt),
        "backbone_drift_sq_at_best": round(best_drift, 6),
        "peak_cuda_mib": round(peak_mib, 2),
        "elapsed_sec": round(prev_elapsed + (time.perf_counter() - t0), 2),
        "contract": fold_contract,
        "val_metrics": final_m,
    }
    val_summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 患者/WSI 簇重采样 (Cluster Bootstrap) 与多架构跨库只读评估
# ---------------------------------------------------------------------------
def paired_cluster_f1_bootstrap(y_true, group_ids, rep_probs_a, rep_probs_b, n_boot=10000, seed=0):
    """按患者/来源簇 (group_id) 整体有放回重采样，消除同患者多图簇内相关性导致的置信区间窄化。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    preds_a = [np.asarray(p.argmax(axis=1), dtype=np.int64) for p in rep_probs_a]
    preds_b = [np.asarray(p.argmax(axis=1), dtype=np.int64) for p in rep_probs_b]
    n_rep = len(preds_a)

    unique_groups = sorted(set(group_ids))
    clusters = [np.array([i for i, g in enumerate(group_ids) if g == ug], dtype=np.int64) for ug in unique_groups]
    n_clusters = len(clusters)

    pt_a = float(np.mean([_fast_macro_f1_4cls(y_true, pa) for pa in preds_a]))
    pt_b = float(np.mean([_fast_macro_f1_4cls(y_true, pb) for pb in preds_b]))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([clusters[c] for c in chosen], axis=0)
        yb = y_true[idx]
        fa = sum(_fast_macro_f1_4cls(yb, pa[idx]) for pa in preds_a) / n_rep
        fb = sum(_fast_macro_f1_4cls(yb, pb[idx]) for pb in preds_b) / n_rep
        diffs[i] = fb - fa

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_one = float(np.mean(diffs <= 0.0))
    p_two = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return {
        "n_samples": int(len(y_true)),
        "n_clusters": int(n_clusters),
        "n_repeats": int(n_rep),
        "n_boot": int(n_boot),
        "mean_f1_a": round(pt_a, 6),
        "mean_f1_b": round(pt_b, 6),
        "point_diff_b_minus_a": round(pt_b - pt_a, 6),
        "cluster_ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "p_one_sided_b_le_a": round(p_one, 6),
        "p_two_sided": round(p_two, 6),
    }


def load_any_arch_checkpoint(ckpt_path, device):
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    stored = obj.get("args") or {}
    arch = str(stored.get("arch") or stored.get("model_variant") or "fusion")
    if arch not in ARCH_SPECS:
        raise ValueError(f"checkpoint {ckpt_path} 中的架构未知：{arch}")
    model = build_arch_model(arch, num_classes=4, pretrained=False, forbid_c_drive=False)
    model.load_state_dict(obj["model"], strict=True)
    model.to(device).eval()
    return model, arch


@torch.inference_mode()
def evaluate_exp052_models(
    cv_manifest_path,
    named_dirs,
    repeats,
    bracs_dir,
    pairs,
    output_dir,
    device="cuda",
    batch_size=32,
    input_size=384,
    expected_bracs_val=176,
    n_boot=10000,
):
    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    pool = cv_manifest["pool"]
    y_bach = np.array([int(r["label"]) for r in pool], dtype=np.int64)
    bach_groups = [str(r["group_id"]) for r in pool]

    val_items = enumerate_bracs_val_only(bracs_dir=bracs_dir, split_name="val", expected_count=expected_bracs_val)
    bracs_groups = [str(it["wsi_id"]) for it in val_items]
    val_x, y_bracs = preload_bracs_val_tensors(val_items, input_size=input_size)
    bracs_loader = DataLoader(TensorDataset(val_x), batch_size=batch_size, shuffle=False)

    report = {
        "schema": "exp052-cluster-evaluation-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repeats": [int(r) for r in repeats],
        "n_bach_samples": len(pool),
        "n_bach_patient_clusters": len(set(bach_groups)),
        "n_bracs_val_samples": len(val_items),
        "n_bracs_val_wsi_clusters": len(set(bracs_groups)),
        "redline1_declaration": "严格仅评估 BACH 320 CV OOF 与 BRACS val (176)，物理封锁 bach_test_80 与 bracs_test_326。",
        "models": {},
        "paired_tests": {"bach_cv": {}, "bracs_val": {}},
    }

    bach_rep_probs = {}
    bach_mean_probs = {}
    bracs_ens_probs = {}

    for name, exp_dir in named_dirs:
        exp_root = Path(exp_dir)
        rep_p_list, rep_m_list, fold_m_list = [], [], []
        bracs_fold_probs, bracs_fold_m = [], []
        detected_arch = None

        for rep_idx in repeats:
            npz_p = exp_root / f"rep{rep_idx}_oof_probs.npz"
            if not npz_p.is_file():
                summarize_repeat_oof(cv_manifest, rep_idx, exp_root)
            pk = np.load(npz_p)
            pr = pk["probs"].astype(np.float64)
            rep_p_list.append(pr)
            rep_m_list.append(compute_oof_metrics(y_bach, pr, pk["preds"]))

            for f in cv_manifest["repeats"][rep_idx]["folds"]:
                f_idx = f["fold"]
                va = f["val_indices"]
                fold_m_list.append(compute_oof_metrics(y_bach[va], pr[va], pk["preds"][va]))

                ckpt_p = exp_root / f"rep{rep_idx}_fold{f_idx}" / "best.pt"
                model, arch = load_any_arch_checkpoint(ckpt_p, device)
                detected_arch = arch
                outs = []
                for (xb,) in bracs_loader:
                    lg = model(xb.to(device))
                    outs.append(torch.softmax(lg.float(), dim=1).cpu().numpy())
                bp = np.concatenate(outs, axis=0)
                bracs_fold_probs.append(bp)
                bracs_fold_m.append(compute_oof_metrics(y_bracs, bp))

        mean_p = np.mean(np.stack(rep_p_list, axis=0), axis=0)
        ens_br = np.mean(np.stack(bracs_fold_probs, axis=0), axis=0)
        bach_rep_probs[name] = rep_p_list
        bach_mean_probs[name] = mean_p
        bracs_ens_probs[name] = ens_br

        report["models"][name] = {
            "arch": detected_arch,
            "dir": str(exp_dir),
            "bach_cv": {
                "repeat_oof_stats": _summarize_metric_list(rep_m_list),
                "single_fold_stats": _summarize_metric_list(fold_m_list),
                "mean_oof_prob_ensemble": compute_oof_metrics(y_bach, mean_p),
            },
            "bracs_val_176": {
                "ensemble_metrics": compute_oof_metrics(y_bracs, ens_br),
                "single_fold_stats": _summarize_metric_list(bracs_fold_m),
            },
        }

    for mb, ma in pairs:
        if mb in bach_rep_probs and ma in bach_rep_probs:
            report["paired_tests"]["bach_cv"][f"{mb}_vs_{ma}"] = {
                "patient_cluster_bootstrap": paired_cluster_f1_bootstrap(
                    y_bach, bach_groups, bach_rep_probs[ma], bach_rep_probs[mb], n_boot=n_boot, seed=0
                ),
                "image_level_bootstrap": paired_multirepeat_f1_bootstrap(
                    y_bach, bach_rep_probs[ma], bach_rep_probs[mb], n_boot=min(n_boot, 5000), seed=0
                ),
                "mcnemar_on_mean_oof_320": mcnemar_exact(
                    y_bach, bach_mean_probs[ma].argmax(axis=1), bach_mean_probs[mb].argmax(axis=1)
                ),
            }
        if mb in bracs_ens_probs and ma in bracs_ens_probs:
            report["paired_tests"]["bracs_val"][f"{mb}_vs_{ma}"] = {
                "wsi_cluster_bootstrap": paired_cluster_f1_bootstrap(
                    y_bracs, bracs_groups, [bracs_ens_probs[ma]], [bracs_ens_probs[mb]], n_boot=n_boot, seed=0
                ),
                "mcnemar_ensemble": mcnemar_exact(
                    y_bracs, bracs_ens_probs[ma].argmax(axis=1), bracs_ens_probs[mb].argmax(axis=1)
                ),
            }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"rep{'_'.join(str(r) for r in repeats)}"
    out_json = open_unique_path(out_dir / f"summary_052_{tag}.json")
    log_p = open_unique_path(out_dir / f"eval_052_{tag}.log")

    lines = [f"[Exp052 Evaluation] saved={out_json} repeats={repeats} clusters=(BACH:{len(set(bach_groups))}, BRACS:{len(set(bracs_groups))})"]
    for name, info in report["models"].items():
        ro = info["bach_cv"]["repeat_oof_stats"]
        br = info["bracs_val_176"]["ensemble_metrics"]
        lines.append(
            f"{name:22s} ({str(info['arch']):18s}) | BACH F1={ro['macro_f1']['mean']:.4f}±{ro['macro_f1']['std']:.4f} "
            f"AUC={ro['macro_auc']['mean']:.4f} ben={ro['per_class_recall']['mean'][0]:.3f} "
            f"c2nm={ro['cancer_to_nonmalignant']['mean']:.2f} || "
            f"BRACS_val F1={br['macro_f1']:.4f} AUC={br['macro_auc']:.4f} 1PB={br['per_class_recall'][0]:.3f} c2nm={br['cancer_to_nonmalignant']}"
        )
    for pair_name, pinfo in report["paired_tests"]["bach_cv"].items():
        cb = pinfo["patient_cluster_bootstrap"]
        mc = pinfo["mcnemar_on_mean_oof_320"]
        lines.append(
            f"  [BACH Cluster-BS] {pair_name:30s}: dF1={cb['point_diff_b_minus_a']:+.4f} "
            f"ClusterCI95={cb['cluster_ci_95']} p_2s={cb['p_two_sided']:.4g} | McNemar net={mc['net_b_minus_a']:+d} (p={mc['p_value']:.4g})"
        )

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return report, out_json


def main():
    parser = argparse.ArgumentParser(description="实验 052：经典蒸馏同池对比 + 跨主流轻量骨干通用性评测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("pretrain")
    p_pre.add_argument("--pool-manifest", default=".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json")
    p_pre.add_argument("--spatial-feats-dir", default=".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight_224")
    p_pre.add_argument("--spatial-stats-cache", default=".scratch/exp050-spatial-pretrain-20261219/050u_unif/spatial_train_stats.pt")
    p_pre.add_argument("--output-dir", required=True)
    p_pre.add_argument("--arch", choices=list(ARCH_SPECS.keys()), default="fusion")
    p_pre.add_argument("--distill-method", choices=["global_spatial", "spatial_only_fitnets", "rkd", "logits_kd", "global_only"], required=True)
    p_pre.add_argument("--init-mode", choices=["default", "ckpt", "imagenet", "scratch"], default="default")
    p_pre.add_argument("--init-path", default=SOURCE_028_PATH)
    p_pre.add_argument("--epochs", type=int, default=30)
    p_pre.add_argument("--warmup-epochs", type=int, default=3)
    p_pre.add_argument("--batch-size", type=int, default=32)
    p_pre.add_argument("--lr", type=float, default=2e-4)
    p_pre.add_argument("--proj-lr", type=float, default=1e-3)
    p_pre.add_argument("--weight-decay", type=float, default=1e-4)
    p_pre.add_argument("--bracs-repeat", type=int, default=2)
    p_pre.add_argument("--kd-temperature", type=float, default=2.0)
    p_pre.add_argument("--input-size", type=int, default=384)
    p_pre.add_argument("--workers", type=int, default=2)
    p_pre.add_argument("--seed", type=int, default=0)
    p_pre.add_argument("--hf-home", default="G:/hf_cache")
    p_pre.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_ft = sub.add_parser("finetune-cv")
    p_ft.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_ft.add_argument("--output-root", required=True)
    p_ft.add_argument("--arch", choices=list(ARCH_SPECS.keys()), required=True)
    p_ft.add_argument("--init-mode", choices=["ckpt", "imagenet", "scratch"], required=True)
    p_ft.add_argument("--init-from", default=None)
    p_ft.add_argument("--lambda-sp", type=float, default=0.2)
    p_ft.add_argument("--repeats", type=int, nargs="+", default=[0])
    p_ft.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_ft.add_argument("--epochs", type=int, default=50)
    p_ft.add_argument("--batch-size", type=int, default=16)
    p_ft.add_argument("--lr", type=float, default=2e-5)
    p_ft.add_argument("--min-lr", type=float, default=2e-6)
    p_ft.add_argument("--fc-lr", type=float, default=5e-4)
    p_ft.add_argument("--fc-min-lr", type=float, default=5e-5)
    p_ft.add_argument("--weight-decay", type=float, default=1e-4)
    p_ft.add_argument("--input-size", type=int, default=384)
    p_ft.add_argument("--seed", type=int, default=0)
    p_ft.add_argument("--workers", type=int, default=2)
    p_ft.add_argument("--hf-home", default="G:/hf_cache")
    p_ft.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_ev.add_argument("--models", nargs="+", required=True)
    p_ev.add_argument("--pairs", nargs="*", default=[])
    p_ev.add_argument("--repeats", type=int, nargs="+", default=[0])
    p_ev.add_argument("--bracs-dir", default="BRACS_pre2048")
    p_ev.add_argument("--bracs-split", default="val")
    p_ev.add_argument("--expected-bracs-val", type=int, default=176)
    p_ev.add_argument("--output-dir", default=".scratch/exp052-distill-and-backbones-20261221/eval")
    p_ev.add_argument("--batch-size", type=int, default=32)
    p_ev.add_argument("--input-size", type=int, default=384)
    p_ev.add_argument("--n-boot", type=int, default=10000)
    p_ev.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    if args.cmd == "pretrain":
        run_exp052_pretrain(
            pool_manifest_path=args.pool_manifest,
            spatial_feats_dir=args.spatial_feats_dir,
            output_dir=args.output_dir,
            arch=args.arch,
            distill_method=args.distill_method,
            init_mode=args.init_mode,
            init_path=args.init_path,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            proj_lr=args.proj_lr,
            weight_decay=args.weight_decay,
            bracs_repeat=args.bracs_repeat,
            kd_temperature=args.kd_temperature,
            spatial_stats_cache=args.spatial_stats_cache,
            input_size=args.input_size,
            workers=args.workers,
            seed=args.seed,
            device=args.device,
            hf_home=args.hf_home,
        )
    elif args.cmd == "finetune-cv":
        cv_manifest = json.loads(Path(args.cv_manifest).read_text(encoding="utf-8"))
        for rep_idx in args.repeats:
            for f_idx in args.folds:
                finetune_single_fold_052(
                    cv_manifest=cv_manifest,
                    repeat_idx=rep_idx,
                    fold_idx=f_idx,
                    fold_dir=Path(args.output_root) / f"rep{rep_idx}_fold{f_idx}",
                    arch=args.arch,
                    init_mode=args.init_mode,
                    init_from=args.init_from,
                    lambda_sp=args.lambda_sp,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    min_lr=args.min_lr,
                    fc_lr=args.fc_lr,
                    fc_min_lr=args.fc_min_lr,
                    weight_decay=args.weight_decay,
                    input_size=args.input_size,
                    seed=args.seed,
                    workers=args.workers,
                    device=args.device,
                    hf_home=args.hf_home,
                )
            if sorted(args.folds) == [0, 1, 2, 3, 4]:
                m = summarize_repeat_oof(cv_manifest, rep_idx, args.output_root)
                print(
                    f"=== [{args.arch} Repeat {rep_idx} OOF] ACC={m['acc']:.4f} F1={m['macro_f1']:.4f} "
                    f"AUC={m['macro_auc']:.4f} rec={[round(x, 4) for x in m['per_class_recall']]} "
                    f"c2b={m['cancer_to_benign']} c2nm={m['cancer_to_nonmalignant']} ===",
                    flush=True,
                )
    elif args.cmd == "evaluate":
        if str(args.bracs_split).lower() != "val":
            raise RuntimeError(f"红线 1 违规：禁止评估 --bracs-split={args.bracs_split!r}，仅允许 'val'！")
        evaluate_exp052_models(
            cv_manifest_path=args.cv_manifest,
            named_dirs=parse_named_dirs(args.models),
            repeats=args.repeats,
            bracs_dir=args.bracs_dir,
            pairs=parse_pairs(args.pairs),
            output_dir=args.output_dir,
            device=args.device,
            batch_size=args.batch_size,
            input_size=args.input_size,
            expected_bracs_val=args.expected_bracs_val,
            n_boot=args.n_boot,
        )


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""实验 050：阶段 B-1 前景感知池化前空间对齐 + 空间几何关系亲和度预蒸馏。

设计原则（严格不修改 model.py，推理期 0 增参）：
- 通过前向 hook 同时捕获学生 fusion 模型 GAP 前空间特征图 F_S (B, 512, 24, 24) 与 GAP 向量 (B, 512)。
- F_S 经 2x2 平均池化对齐到 12x12 (144 个 512 维空间单元)，与 049-B 离线提取的老师 12x12 空间特征对齐。
- 训练期外挂两个临时投影头（预蒸馏结束后全部丢弃，导出 pretrain_best.pt 仅含 2.17M fusion 权重，与 train.py 100% 严格匹配）：
    1) proj_global : 2 层 MLP (512 -> 1024 -> GELU -> 3072)，复用 047 全局语义锚定损失 L_global；
    2) proj_spatial: 轻量 1x1 卷积投影头 (512 -> 768 -> GELU -> 1536)，用于前景感知空间余弦对齐 L_spatial。
- 空间几何关系亲和度蒸馏 L_rel：直接在学生 512 维空间特征 F_S 上做图内空间中心化，计算 144x144 余弦相似度矩阵 A_S，
  对齐老师图内空间中心化 144x144 相似度矩阵 A_T 的均方 Frobenius 距离（避免 ReLU 非负截断并把拓扑结构直接留在主干中）。
- 同步 D_4 二面体几何增强：当输入图做随机水平/垂直翻转与 90° 倍数旋转时，同步对 12x12 老师空间特征网格与前景权重图
  施加完全一致的几何变换，防止空间错位。
- 流式 memmap 读取：Windows 多进程下在 worker 内懒加载只读 numpy.memmap，系统内存占用低；支持 last.pt 断点续训与独立日志。
"""
import argparse
import csv
import json
import math
import os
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
from extract_spatial_teacher_features import (
    N_SPATIAL_CELLS,
    TARGET_GRID_H,
    TARGET_GRID_W,
    atomic_write_json,
    check_not_c_drive,
    close_memmap,
    verify_completed_split,
)
from extract_teacher_features import atomic_torch_save, canonical_sha256
from image_preprocessing import resize_transform
from train import IMAGENET_MEAN, IMAGENET_STD
from train_cv_distill_a import SOURCE_028_PATH, SOURCE_028_SHA256, init_student_from_028
from train_stage_b_pretrain import (
    MLPProjector,
    compute_pretrain_loss,
    seed_everything,
    standardize_and_l2_normalize,
)


class SpatialProjector1x1(nn.Module):
    """训练期轻量 1x1 卷积空间投影头 (512 -> 768 -> GELU -> 1536)，推理期丢弃。"""

    def __init__(self, in_dim=512, hidden_dim=768, out_dim=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1),
        )

    def forward(self, feat_map_bchw):
        return self.net(feat_map_bchw)


def forward_with_spatial_and_gap(model, x):
    """前向传播同时捕获 GAP 前空间特征图 (B, 512, H, W) 与 GAP 向量 (B, 512)，零修改 model.py。"""
    captured = []

    def _hook(_module, inp, out):
        captured.append((inp[0], out.flatten(1)))

    handle = model.gap.register_forward_hook(_hook)
    try:
        logits = model(x)
    finally:
        handle.remove()

    if len(captured) != 1:
        raise ValueError("未能正确捕获 model.gap 前后特征。")
    pre_gap, gap_vec = captured[0]
    if pre_gap.ndim != 4 or gap_vec.ndim != 2 or pre_gap.shape[1] != 512:
        raise ValueError(f"异常的融合层特征形状：pre_gap={tuple(pre_gap.shape)}, gap={tuple(gap_vec.shape)}")
    return logits, pre_gap, gap_vec


def pool_student_to_12x12(pre_gap_bchw):
    """将 384x384 下 (B, 512, 24, 24) 精确 2x2 平均池化到 (B, 512, 12, 12)（兼容其他偶数/任意输入）。"""
    h, w = pre_gap_bchw.shape[2], pre_gap_bchw.shape[3]
    if h == TARGET_GRID_H and w == TARGET_GRID_W:
        return pre_gap_bchw
    if h == TARGET_GRID_H * 2 and w == TARGET_GRID_W * 2:
        return F.avg_pool2d(pre_gap_bchw, kernel_size=2, stride=2)
    return F.adaptive_avg_pool2d(pre_gap_bchw, (TARGET_GRID_H, TARGET_GRID_W))


def prepare_fg_weights(raw_weights, fg_mode="fg", fg_clip_max=5.0):
    """处理前景显著性权重：支持 uniform 对照或截断重归一化至单图均值=1.0。"""
    w = raw_weights.float()
    if fg_mode == "uniform":
        return torch.ones_like(w)
    if fg_mode != "fg":
        raise ValueError(f"未知 fg_mode：{fg_mode}")
    w = w.clamp_min(0.0)
    if fg_clip_max is not None and float(fg_clip_max) > 0.0:
        w = w.clamp_max(float(fg_clip_max))
    mean = w.mean(dim=1, keepdim=True).clamp_min(1e-6)
    return w / mean


def compute_streaming_spatial_stats(mmap_path, n_items, spatial_dim=1536, chunk_size=512):
    """严格仅在无标签训练集 memmap 上分块流式计算通道均值与标准差 (1, 1, D)，内存占用 <220 MB。"""
    mm = np.memmap(str(mmap_path), dtype=np.float16, mode="r", shape=(int(n_items), N_SPATIAL_CELLS, int(spatial_dim)))
    sum_c = np.zeros((int(spatial_dim),), dtype=np.float64)
    sum_sq_c = np.zeros((int(spatial_dim),), dtype=np.float64)
    total_tokens = 0
    try:
        for start in range(0, int(n_items), int(chunk_size)):
            end = min(int(n_items), start + int(chunk_size))
            arr = np.asarray(mm[start:end], dtype=np.float64).reshape(-1, int(spatial_dim))
            sum_c += arr.sum(axis=0)
            sum_sq_c += (arr * arr).sum(axis=0)
            total_tokens += arr.shape[0]
    finally:
        close_memmap(mm)
        del mm

    mean = sum_c / max(1, total_tokens)
    var = np.maximum(sum_sq_c / max(1, total_tokens) - mean * mean, 1e-12)
    std = np.sqrt(var)
    mean_t = torch.from_numpy(mean.astype(np.float32)).view(1, 1, int(spatial_dim))
    std_t = torch.from_numpy(std.astype(np.float32)).view(1, 1, int(spatial_dim)).clamp_min(1e-6)
    return mean_t, std_t


def apply_synced_d4_augment(img_chw, spatial_hhd, fg_hh, do_hflip, do_vflip, rot_k):
    """对输入图 (C, H, W)、12x12 空间特征 (12, 12, D) 与 12x12 前景权重 (12, 12) 施加完全同步的 D_4 变换。"""
    if do_hflip:
        img_chw = torch.flip(img_chw, dims=[2])
        spatial_hhd = torch.flip(spatial_hhd, dims=[1])
        fg_hh = torch.flip(fg_hh, dims=[1])
    if do_vflip:
        img_chw = torch.flip(img_chw, dims=[1])
        spatial_hhd = torch.flip(spatial_hhd, dims=[0])
        fg_hh = torch.flip(fg_hh, dims=[0])
    k = int(rot_k) % 4
    if k > 0:
        img_chw = torch.rot90(img_chw, k=k, dims=(1, 2))
        spatial_hhd = torch.rot90(spatial_hhd, k=k, dims=(0, 1))
        fg_hh = torch.rot90(fg_hh, k=k, dims=(0, 1))
    return img_chw.contiguous(), spatial_hhd.contiguous(), fg_hh.contiguous()


def expand_bracs_indices(records, bracs_repeat=1):
    """仅在训练集重复 BRACS 样本索引（避免复制大体积空间缓存），验证集不重复。"""
    if bracs_repeat < 1:
        raise ValueError("bracs_repeat 必须 >= 1")
    out = []
    for i, rec in enumerate(records):
        rep = int(bracs_repeat) if rec.get("source") == "bracs_train" else 1
        out.extend([i] * rep)
    return out


class UnlabeledSpatialDataset(Dataset):
    """按需分页读取 G 盘 spatial_tokens.mmap 的无标签预蒸馏数据集（兼容 Windows 多进程 spawn）。"""

    def __init__(
        self,
        records,
        sample_indices,
        global_norm,
        fg_weights,
        spatial_mmap_path,
        n_total_mmap,
        spatial_dim,
        input_size=384,
        is_train=True,
    ):
        self.records = records
        self.sample_indices = list(sample_indices)
        self.global_norm = global_norm
        self.fg_weights = fg_weights
        self.spatial_mmap_path = str(spatial_mmap_path)
        self.n_total_mmap = int(n_total_mmap)
        self.spatial_dim = int(spatial_dim)
        self.is_train = bool(is_train)
        self._mm = None

        tf_list = [resize_transform(input_size, "stretch")]
        if self.is_train:
            tf_list.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02))
        tf_list.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.pixel_tf = transforms.Compose(tf_list)

    def _get_mm(self):
        if self._mm is None:
            self._mm = np.memmap(
                self.spatial_mmap_path,
                dtype=np.float16,
                mode="r",
                shape=(self.n_total_mmap, N_SPATIAL_CELLS, self.spatial_dim),
            )
        return self._mm

    def close(self):
        if self._mm is not None:
            close_memmap(self._mm)
            self._mm = None

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, pos):
        orig_idx = self.sample_indices[pos]
        with Image.open(self.records[orig_idx]["path"]) as im:
            img = self.pixel_tf(im.convert("RGB"))

        mm = self._get_mm()
        sp_np = np.array(mm[orig_idx], dtype=np.float16, copy=True)  # (144, D)
        sp_hhd = torch.from_numpy(sp_np).reshape(TARGET_GRID_H, TARGET_GRID_W, self.spatial_dim)
        fg_hh = self.fg_weights[orig_idx].reshape(TARGET_GRID_H, TARGET_GRID_W)

        if self.is_train:
            do_hflip = random.random() < 0.5
            do_vflip = random.random() < 0.5
            rot_k = random.randint(0, 3)
            img, sp_hhd, fg_hh = apply_synced_d4_augment(img, sp_hhd, fg_hh, do_hflip, do_vflip, rot_k)

        return (
            img,
            self.global_norm[orig_idx],
            sp_hhd.reshape(N_SPATIAL_CELLS, self.spatial_dim),
            fg_hh.reshape(N_SPATIAL_CELLS),
        )


def compute_spatial_affinity_matrix(feats_bnd):
    """计算图内空间中心化后的 144x144 几何关系余弦亲和度矩阵 A ∈ [-1, 1]（严格对称、对角为 1）。"""
    f = feats_bnd.float()
    centered = f - f.mean(dim=1, keepdim=True)
    normed = F.normalize(centered, dim=-1, eps=1e-6)
    affinity = torch.bmm(normed, normed.transpose(1, 2))
    return affinity.clamp(-1.0, 1.0)


def compute_spatial_pretrain_losses(
    pre_gap_bchw,
    gap_vec,
    target_global_norm,
    target_spatial_raw,
    fg_weights,
    proj_global,
    proj_spatial,
    sp_mean,
    sp_std,
    alpha_spatial=1.0,
    beta_rel=0.5,
):
    """联合计算 L_global + alpha * L_spatial + beta * L_rel。"""
    loss_global, global_cos, _ = compute_pretrain_loss(gap_vec, target_global_norm, proj_global)

    student_12 = pool_student_to_12x12(pre_gap_bchw)  # (B, 512, 12, 12)
    # 老师空间特征用训练集统计量标准化并逐位置 L2 归一化
    t_sp_std = (target_spatial_raw.float() - sp_mean) / sp_std
    t_sp_norm = F.normalize(t_sp_std, dim=-1, eps=1e-6)  # (B, 144, D)

    if alpha_spatial > 0.0:
        pred_sp_map = proj_spatial(student_12)  # (B, D, 12, 12)
        pred_sp = pred_sp_map.permute(0, 2, 3, 1).reshape(pred_sp_map.shape[0], N_SPATIAL_CELLS, -1)
        pred_sp_norm = F.normalize(pred_sp.float(), dim=-1, eps=1e-6)
        sp_cos_per_cell = (pred_sp_norm * t_sp_norm).sum(dim=-1)  # (B, 144)
        w = fg_weights.float()
        loss_spatial = (w * (1.0 - sp_cos_per_cell)).mean()
        weighted_sp_cos = float((w * sp_cos_per_cell).mean().detach())
    else:
        loss_spatial = gap_vec.new_zeros(())
        weighted_sp_cos = 0.0

    if beta_rel > 0.0:
        student_tokens = student_12.permute(0, 2, 3, 1).reshape(student_12.shape[0], N_SPATIAL_CELLS, -1)
        a_s = compute_spatial_affinity_matrix(student_tokens)
        a_t = compute_spatial_affinity_matrix(t_sp_std)
        loss_rel = F.mse_loss(a_s, a_t)
        rel_mse_val = float(loss_rel.detach())
    else:
        loss_rel = gap_vec.new_zeros(())
        rel_mse_val = 0.0

    total = loss_global + float(alpha_spatial) * loss_spatial + float(beta_rel) * loss_rel
    stats = {
        "total": float(total.detach()),
        "loss_global": float(loss_global.detach()),
        "loss_spatial": float(loss_spatial.detach()),
        "loss_rel": float(loss_rel.detach()),
        "global_cos": float(global_cos),
        "spatial_cos": weighted_sp_cos,
        "rel_mse": rel_mse_val,
    }
    return total, stats


def evaluate_spatial_pretrain(
    model,
    proj_global,
    proj_spatial,
    val_loader,
    sp_mean,
    sp_std,
    alpha_spatial,
    beta_rel,
    device,
    use_amp=False,
):
    model.eval()
    proj_global.eval()
    proj_spatial.eval()

    g_sims = []
    sp_cos_sum = 0.0
    rel_mse_sum = 0.0
    total_loss_sum = 0.0
    n_samples = 0

    with torch.inference_mode():
        for img, g_norm, sp_raw, fg_w in val_loader:
            bsz = img.shape[0]
            img = img.to(device, non_blocking=True)
            g_norm = g_norm.to(device, non_blocking=True)
            sp_raw = sp_raw.to(device, non_blocking=True)
            fg_w = fg_w.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                _, pre_gap, gap_vec = forward_with_spatial_and_gap(model, img)
                total_loss, st = compute_spatial_pretrain_losses(
                    pre_gap,
                    gap_vec,
                    g_norm,
                    sp_raw,
                    fg_w,
                    proj_global,
                    proj_spatial,
                    sp_mean,
                    sp_std,
                    alpha_spatial=alpha_spatial,
                    beta_rel=beta_rel,
                )
                pred_g = F.normalize(proj_global(gap_vec.float()), dim=1)
                g_sim = (pred_g * g_norm.float()).sum(dim=1)

            g_sims.append(g_sim.cpu())
            sp_cos_sum += st["spatial_cos"] * bsz
            rel_mse_sum += st["rel_mse"] * bsz
            total_loss_sum += float(total_loss.detach()) * bsz
            n_samples += bsz

    all_g = torch.cat(g_sims, dim=0)
    return {
        "val_total_loss": total_loss_sum / max(1, n_samples),
        "val_global_cos_mean": float(all_g.mean()),
        "val_global_cos_median": float(all_g.median()),
        "val_spatial_cos": sp_cos_sum / max(1, n_samples),
        "val_rel_mse": rel_mse_sum / max(1, n_samples),
    }


def export_clean_student_checkpoint(model, model_meta, out_path, epoch, val_metrics, pretrain_info):
    """原子导出仅含 2.17M fusion 学生权重的 pretrain_best.pt（零辅助投影头残留）。"""
    state = model.state_dict()
    allowed_roots = {"cnn", "vit", "fusion_conv", "fusion_bn", "fc"}
    for k in state:
        root = k.split(".", 1)[0]
        if root not in allowed_roots:
            raise ValueError(f"导出权重包含非学生主干键名：{k}")
    payload = {
        "epoch": int(epoch),
        "best_val_loss": float(val_metrics["val_total_loss"]),
        "best_val_cos": float(val_metrics["val_global_cos_mean"]),
        "val_metrics": val_metrics,
        "model": state,
        "args": {
            **model_meta,
            "num_classes": 4,
            "input_size": 384,
            "resize_mode": "stretch",
            "ordinal": False,
        },
        "pretrain_info": pretrain_info,
    }
    atomic_torch_save(payload, out_path)


def run_spatial_pretrain(
    pool_manifest_path,
    spatial_feats_dir,
    output_dir,
    epochs=30,
    warmup_epochs=3,
    batch_size=32,
    lr=2e-4,
    proj_lr=1e-3,
    min_lr_ratio=0.05,
    weight_decay=1e-4,
    workers=2,
    bracs_repeat=2,
    alpha_spatial=1.0,
    beta_rel=0.5,
    fg_mode="fg",
    fg_clip_max=5.0,
    seed=0,
    device=None,
    init_path=SOURCE_028_PATH,
    forbid_c_drive=True,
    input_size=384,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    seed_everything(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pool_manifest_path = Path(pool_manifest_path)
    manifest = json.loads(pool_manifest_path.read_text(encoding="utf-8"))
    feats_dir = Path(spatial_feats_dir)
    contract = json.loads((feats_dir / "contract.json").read_text(encoding="utf-8"))
    if contract.get("schema") != "stage-b-spatial-teacher-v1":
        raise ValueError(f"不支持的空间特征缓存 schema：{contract.get('schema')}")
    csha = canonical_sha256(contract)

    if not verify_completed_split(feats_dir / "train", contract, len(manifest["train"])):
        raise ValueError("train 空间特征缓存校验失败。")
    if not verify_completed_split(feats_dir / "val", contract, len(manifest["val"])):
        raise ValueError("val 空间特征缓存校验失败。")

    tr_g_pack = torch.load(feats_dir / "train" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    va_g_pack = torch.load(feats_dir / "val" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    tr_w_pack = torch.load(feats_dir / "train" / "fg_weights.pt", map_location="cpu", weights_only=True)
    va_w_pack = torch.load(feats_dir / "val" / "fg_weights.pt", map_location="cpu", weights_only=True)
    for pack in (tr_g_pack, va_g_pack, tr_w_pack, va_w_pack):
        if pack.get("contract_sha256") != csha:
            raise ValueError("空间特征缓存合同哈希不匹配。")

    tr_g_norm, va_g_norm = standardize_and_l2_normalize(tr_g_pack["feats"], va_g_pack["feats"])
    tr_fg = prepare_fg_weights(tr_w_pack["weights"], fg_mode=fg_mode, fg_clip_max=fg_clip_max)
    va_fg = prepare_fg_weights(va_w_pack["weights"], fg_mode=fg_mode, fg_clip_max=fg_clip_max)

    spatial_dim = int(contract["spatial_dim"])
    global_dim = int(contract["global_dim"])
    tr_mmap_path = feats_dir / "train" / "spatial_tokens.mmap"
    va_mmap_path = feats_dir / "val" / "spatial_tokens.mmap"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_cache_path = out_dir / "spatial_train_stats.pt"
    if stats_cache_path.is_file():
        st_pack = torch.load(stats_cache_path, map_location="cpu", weights_only=True)
        if st_pack.get("contract_sha256") == csha:
            sp_mean, sp_std = st_pack["sp_mean"], st_pack["sp_std"]
        else:
            sp_mean, sp_std = compute_streaming_spatial_stats(tr_mmap_path, len(manifest["train"]), spatial_dim)
            atomic_torch_save({"contract_sha256": csha, "sp_mean": sp_mean, "sp_std": sp_std}, stats_cache_path)
    else:
        sp_mean, sp_std = compute_streaming_spatial_stats(tr_mmap_path, len(manifest["train"]), spatial_dim)
        atomic_torch_save({"contract_sha256": csha, "sp_mean": sp_mean, "sp_std": sp_std}, stats_cache_path)

    sp_mean_dev = sp_mean.to(device)
    sp_std_dev = sp_std.to(device)

    tr_indices = expand_bracs_indices(manifest["train"], bracs_repeat=bracs_repeat)
    va_indices = list(range(len(manifest["val"])))

    train_ds = UnlabeledSpatialDataset(
        manifest["train"],
        tr_indices,
        tr_g_norm,
        tr_fg,
        tr_mmap_path,
        len(manifest["train"]),
        spatial_dim,
        input_size=input_size,
        is_train=True,
    )
    val_ds = UnlabeledSpatialDataset(
        manifest["val"],
        va_indices,
        va_g_norm,
        va_fg,
        va_mmap_path,
        len(manifest["val"]),
        spatial_dim,
        input_size=input_size,
        is_train=False,
    )

    loader_kw = dict(num_workers=workers, pin_memory=device.startswith("cuda"), persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) >= batch_size, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    model, model_meta = init_student_from_028(device, init_path=init_path)
    proj_global = MLPProjector(512, 1024, global_dim).to(device)
    proj_spatial = SpatialProjector1x1(512, 768, spatial_dim).to(device)

    param_groups = [
        {"params": model.parameters(), "lr": lr, "weight_decay": weight_decay},
        {"params": proj_global.parameters(), "lr": proj_lr, "weight_decay": weight_decay},
    ]
    if alpha_spatial > 0.0:
        param_groups.append({"params": proj_spatial.parameters(), "lr": proj_lr, "weight_decay": weight_decay})
    optimizer = torch.optim.AdamW(param_groups)

    def _lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_loss = float("inf")
    best_val_metrics = None
    best_epoch = -1
    last_ckpt = out_dir / "last.pt"
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        proj_global.load_state_dict(ck["proj_global"], strict=True)
        proj_spatial.load_state_dict(ck["proj_spatial"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_loss = float(ck["best_val_loss"])
        best_val_metrics = ck.get("best_val_metrics")
        best_epoch = int(ck["best_epoch"])

    attempt = 0
    while (out_dir / f"pretrain_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = out_dir / f"pretrain_attempt_{attempt:03d}.log"
    metrics_csv = out_dir / "pretrain_metrics.csv"
    write_header = not metrics_csv.is_file()

    pretrain_info = {
        "schema": "stage-b-spatial-pretrain-v1",
        "teacher": contract["repo_id"],
        "teacher_contract_sha256": csha,
        "pool_manifest_sha256": contract["pool_manifest_sha256"],
        "init_from_sha256": SOURCE_028_SHA256 if init_path == SOURCE_028_PATH else None,
        "alpha_spatial": float(alpha_spatial),
        "beta_rel": float(beta_rel),
        "fg_mode": fg_mode,
        "fg_clip_max": float(fg_clip_max) if fg_clip_max is not None else None,
        "bracs_repeat": int(bracs_repeat),
        "seed": int(seed),
    }

    try:
        with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
            mwriter = csv.writer(mfh)
            if write_header:
                mwriter.writerow([
                    "epoch", "lr", "train_total", "train_l_global", "train_l_spatial", "train_l_rel",
                    "train_global_cos", "train_spatial_cos", "train_rel_mse",
                    "val_total_loss", "val_global_cos_mean", "val_global_cos_median", "val_spatial_cos", "val_rel_mse",
                ])
            print(
                f"Start Exp050 Spatial Pretrain: n_train={len(train_ds)} n_val={len(val_ds)} "
                f"epochs={epochs} start_ep={start_epoch} alpha={alpha_spatial} beta={beta_rel} "
                f"fg_mode={fg_mode} fg_clip_max={fg_clip_max} bracs_repeat={bracs_repeat} device={device}",
                file=log,
                flush=True,
            )

            for ep in range(start_epoch, epochs):
                model.train()
                proj_global.train()
                proj_spatial.train()
                sums = {k: 0.0 for k in ("total", "loss_global", "loss_spatial", "loss_rel", "global_cos", "spatial_cos", "rel_mse")}
                n_b = 0

                for img, g_norm, sp_raw, fg_w in train_loader:
                    img = img.to(device, non_blocking=True)
                    g_norm = g_norm.to(device, non_blocking=True)
                    sp_raw = sp_raw.to(device, non_blocking=True)
                    fg_w = fg_w.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, pre_gap, gap_vec = forward_with_spatial_and_gap(model, img)
                        loss, st = compute_spatial_pretrain_losses(
                            pre_gap,
                            gap_vec,
                            g_norm,
                            sp_raw,
                            fg_w,
                            proj_global,
                            proj_spatial,
                            sp_mean_dev,
                            sp_std_dev,
                            alpha_spatial=alpha_spatial,
                            beta_rel=beta_rel,
                        )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"第 {ep} 轮出现非有限损失：{loss}")
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    for k in sums:
                        sums[k] += st[k]
                    n_b += 1

                cur_lr = optimizer.param_groups[0]["lr"]
                scheduler.step()
                avg = {k: v / max(1, n_b) for k, v in sums.items()}
                val_m = evaluate_spatial_pretrain(
                    model,
                    proj_global,
                    proj_spatial,
                    val_loader,
                    sp_mean_dev,
                    sp_std_dev,
                    alpha_spatial,
                    beta_rel,
                    device,
                    use_amp=use_amp,
                )

                mwriter.writerow([
                    ep, f"{cur_lr:.8f}",
                    f"{avg['total']:.6f}", f"{avg['loss_global']:.6f}", f"{avg['loss_spatial']:.6f}", f"{avg['loss_rel']:.6f}",
                    f"{avg['global_cos']:.6f}", f"{avg['spatial_cos']:.6f}", f"{avg['rel_mse']:.6f}",
                    f"{val_m['val_total_loss']:.6f}", f"{val_m['val_global_cos_mean']:.6f}",
                    f"{val_m['val_global_cos_median']:.6f}", f"{val_m['val_spatial_cos']:.6f}", f"{val_m['val_rel_mse']:.6f}",
                ])
                mfh.flush()

                is_best = val_m["val_total_loss"] < best_val_loss
                if is_best:
                    best_val_loss = val_m["val_total_loss"]
                    best_val_metrics = val_m
                    best_epoch = ep
                    export_clean_student_checkpoint(
                        model, model_meta, out_dir / "pretrain_best.pt", ep, val_m, pretrain_info
                    )

                atomic_torch_save({
                    "epoch": ep,
                    "best_val_loss": best_val_loss,
                    "best_val_metrics": best_val_metrics,
                    "best_epoch": best_epoch,
                    "model": model.state_dict(),
                    "proj_global": proj_global.state_dict(),
                    "proj_spatial": proj_spatial.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                }, last_ckpt)

                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0
                msg = (
                    f"ep {ep:02d} | lr={cur_lr:.2e} | tr_tot={avg['total']:.4f} "
                    f"(g={avg['global_cos']:.4f} sp={avg['spatial_cos']:.4f} rel={avg['rel_mse']:.4f}) | "
                    f"va_tot={val_m['val_total_loss']:.4f} (g={val_m['val_global_cos_mean']:.4f} "
                    f"sp={val_m['val_spatial_cos']:.4f} rel={val_m['val_rel_mse']:.4f}) "
                    f"vram={peak_mb:.0f}MiB" + (" *BEST*" if is_best else "")
                )
                print(msg, file=log, flush=True)
                print(msg, flush=True)
    finally:
        train_ds.close()
        val_ds.close()

    best_path = out_dir / "pretrain_best.pt"
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_metrics": best_val_metrics,
        "pretrain_info": pretrain_info,
        "pretrain_best_path": str(best_path.resolve()),
        "pretrain_best_sha256": file_sha256(best_path),
        "log_path": str(log_path),
    }
    atomic_write_json(summary, out_dir / "pretrain_summary.json")
    print("Spatial pretrain finished:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="实验 050：阶段 B-1 空间对齐与几何关系预蒸馏")
    parser.add_argument("--pool-manifest", default=".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json")
    parser.add_argument("--spatial-feats-dir", default=".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight_224")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--proj-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bracs-repeat", type=int, default=2)
    parser.add_argument("--alpha-spatial", type=float, default=1.0)
    parser.add_argument("--beta-rel", type=float, default=0.5)
    parser.add_argument("--fg-mode", choices=["uniform", "fg"], default="fg")
    parser.add_argument("--fg-clip-max", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_spatial_pretrain(
        pool_manifest_path=args.pool_manifest,
        spatial_feats_dir=args.spatial_feats_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        proj_lr=args.proj_lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        workers=args.workers,
        bracs_repeat=args.bracs_repeat,
        alpha_spatial=args.alpha_spatial,
        beta_rel=args.beta_rel,
        fg_mode=args.fg_mode,
        fg_clip_max=args.fg_clip_max,
        seed=args.seed,
        device=args.device,
        forbid_c_drive=True,
    )


if __name__ == "__main__":
    main()

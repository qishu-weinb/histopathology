# -*- coding: utf-8 -*-
"""实验 049：高分辨 Midnight-12k 探针验证 & 无标签池 12x12 空间特征与前景显著性离线提取器。

包含两个严格隔离的子任务入口：
1. probe-cv (049-A)：
   - 仅读取冻结 CV 清单 `.scratch/cv-5x3-20261214/cv_manifest.json` 的 320 张 `pool`（严禁接触 `test_sealed`）。
   - 开启 `interpolate_pos_encoding=True` 对比 224x224 (16x16=256)、336x336 (24x24=576) 与
     原生 4:3 比例 504x378 (PyTorch HxW = 378x504, 27x36=972，零纵横比拉伸畸变)。
   - 在完全相同的 5x3 分组 CV L2 逻辑回归探针下对比等权均值 (Mean)、无参数平滑极值 (LogSumExp)
     以及 12x12 网格池化 / 前景显著性加权汇聚。
2. extract-pool (049-B)：
   - 复用 047 冻结的 18,757 张无标签病理池清单（train=17,577, val=1,180），严格核验零 BACH Photos
     与零 BRACS val/test 混入、train/val WSI 零交集。
   - 提取空间 patch tokens 并自适应平均池化对齐到 12x12 (144) 空间网格，流式写入 G 盘：
       * <split>/spatial_tokens.mmap : (N, 144, 1536) float16 (numpy.memmap, 原子转正 + SHA256)
       * <split>/global_cls_mean.pt  : (N, 3072) float16 (与 047 全局目标向后兼容)
       * <split>/fg_weights.pt       : (N, 144) float16 (均值=1.0、非负有界的前景显著性权重)
   - 支持断点续提、合同 SHA256 校验、跨进程幂等跳过 (computed=0) 与独立 attempt_XXX.log 日志。
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cv_grouped_splits import mcnemar_exact, paired_macro_f1_bootstrap
from eval_teacher_cv_probe import run_cv_logreg
from extract_teacher_features import (
    MODEL_SPECS,
    atomic_torch_save,
    canonical_sha256,
    load_teacher_model,
)
from feature_probe_manifest import sha256

PATCH_SIZE = 14
TARGET_GRID_H = 12
TARGET_GRID_W = 12
N_SPATIAL_CELLS = TARGET_GRID_H * TARGET_GRID_W  # 144


def check_not_c_drive(target_path, forbid_c_drive=True):
    """红线 2：防止大容量特征或缓存误写入仅剩十余 GB 的 C 盘。"""
    if not forbid_c_drive:
        return
    resolved = Path(target_path).resolve()
    drive = resolved.drive.upper()
    if drive == "C:":
        raise ValueError(f"禁止将大容量缓存或模型目录设置在 C 盘：{resolved}")


def file_sha256_chunked(path, chunk_bytes=16 * 1024 * 1024):
    """按固定分块流式计算大文件 SHA256，内存占用恒定 (<20 MB)。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def close_memmap(mm):
    """在 Windows 上安全刷盘并释放 numpy.memmap 句柄，确保 os.replace 不报 WinError 32。"""
    if mm is None:
        return
    mm.flush()
    raw_mmap = getattr(mm, "_mmap", None)
    if raw_mmap is not None:
        raw_mmap.close()


def validate_hw(input_hw, patch_size=PATCH_SIZE):
    if len(input_hw) != 2:
        raise ValueError(f"input_hw 必须为 (H, W) 二元组，收到：{input_hw}")
    h, w = int(input_hw[0]), int(input_hw[1])
    min_h = TARGET_GRID_H * patch_size
    min_w = TARGET_GRID_W * patch_size
    if h < min_h or w < min_w:
        raise ValueError(f"输入尺寸 {(h, w)} 不能小于 12x12 图块下限 {(min_h, min_w)}。")
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"输入尺寸 {(h, w)} 必须为 patch_size={patch_size} 的整数倍。")
    return h, w


def compute_aspect_aware_hw(orig_size_wh, target_tokens, patch_size=PATCH_SIZE, min_grid=12, max_grid=44):
    """针对纵横比多变的 ROI（如 BRACS），在相近图块预算下选取保持原图纵横比的 14 倍数 (H, W)。"""
    orig_w, orig_h = int(orig_size_wh[0]), int(orig_size_wh[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"非法图像尺寸：{orig_size_wh}")
    aspect_wh = float(orig_w) / float(orig_h)  # W / H
    h_grid = int(round(math.sqrt(float(target_tokens) / aspect_wh)))
    h_grid = max(min_grid, min(max_grid, h_grid))
    w_grid = int(round(h_grid * aspect_wh))
    w_grid = max(min_grid, min(max_grid, w_grid))
    # 控制总 token 数不超过约 1.25 倍目标预算，确保 RTX 4060 显存安全
    max_tokens = max(int(round(target_tokens * 1.25)), min_grid * min_grid)
    while h_grid * w_grid > max_tokens and max(h_grid, w_grid) > min_grid:
        if w_grid >= h_grid and w_grid > min_grid:
            w_grid -= 1
        elif h_grid > min_grid:
            h_grid -= 1
    return h_grid * patch_size, w_grid * patch_size


def build_spatial_transform(input_hw, mean, std):
    h, w = validate_hw(input_hw)
    return transforms.Compose([
        transforms.Resize((h, w), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def compute_logsumexp_pool(patch_tokens, tau=1.0):
    """无参数平滑极值汇聚：(1/tau) * (logsumexp(tau * x, dim=1) - log(M))。

    减去 log(M) 使其成为严格拟算术平均（常数输入输出不变，不随分辨率图块数 M 漂移）。
    """
    if tau <= 0:
        raise ValueError("LogSumExp 温度系数 tau 必须 > 0。")
    if patch_tokens.ndim != 3 or patch_tokens.shape[1] < 1:
        raise ValueError(f"patch_tokens 形状异常：{tuple(patch_tokens.shape)}")
    x = patch_tokens.float()
    m = x.shape[1]
    return (torch.logsumexp(x * float(tau), dim=1) - math.log(float(m))) / float(tau)


def compute_foreground_weights(
    pixel_values,
    cls_vec,
    spatial_144,
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    fg_tau=1.0,
    bg_min_tissue=0.02,
):
    """计算 12x12 (144) 前景显著性权重 w_i：非负有界、单图均值严格等于 1.0。

    结合两项互补信号：
    1. H&E 光学组织门控：过滤纯白玻片背景与空泡脂肪区（避免高肿瘤占比图中把少量白背景误判为异常高响应）；
    2. 老师末层语义显著度：以图中最低光学密度的 25% 背景/淡染间质单元为参考均值 mu_bg，
       融合去背景空间响应范数 ||F_i - mu_bg||_2 与 CLS-patch 余弦相似度 cos(CLS, F_i)。
    """
    if fg_tau <= 0:
        raise ValueError("fg_tau 必须 > 0。")
    px = pixel_values.float()
    mean_t = px.new_tensor(mean).view(1, 3, 1, 1)
    std_t = px.new_tensor(std).view(1, 3, 1, 1)
    rgb = (px * std_t + mean_t).clamp(0.0, 1.0)

    gray = rgb.mean(dim=1, keepdim=True)
    sat = rgb.amax(dim=1, keepdim=True) - rgb.amin(dim=1, keepdim=True)
    is_tissue = (((gray < 0.88) & (gray > 0.08)) | (sat > 0.08)).float()
    od = -torch.log(gray.clamp_min(1e-3))

    tissue_144 = F.adaptive_avg_pool2d(is_tissue, (TARGET_GRID_H, TARGET_GRID_W)).flatten(1)  # (B, 144)
    od_144 = F.adaptive_avg_pool2d(od, (TARGET_GRID_H, TARGET_GRID_W)).flatten(1)            # (B, 144)

    sp = spatial_144.float()  # (B, 144, D)
    cls_f = cls_vec.float()   # (B, D)
    b, n_cells, dim = sp.shape
    if n_cells != N_SPATIAL_CELLS:
        raise ValueError(f"预期 {N_SPATIAL_CELLS} 个空间单元，收到：{n_cells}")

    k_bg = max(1, n_cells // 4)  # 36 个最低光学密度单元作为该图背景/淡间质参考
    bg_idx = od_144.topk(k=k_bg, dim=1, largest=False).indices  # (B, 36)
    bg_gather = torch.gather(sp, dim=1, index=bg_idx.unsqueeze(-1).expand(b, k_bg, dim))
    mu_bg = bg_gather.mean(dim=1, keepdim=True)  # (B, 1, D)
    dev_144 = (sp - mu_bg).norm(dim=-1)          # (B, 144)

    cls_norm = F.normalize(cls_f.unsqueeze(1), dim=-1, eps=1e-6)
    sp_norm = F.normalize(sp, dim=-1, eps=1e-6)
    cls_cos_144 = (cls_norm * sp_norm).sum(dim=-1)  # (B, 144)

    def _safe_zscore(s):
        s_mean = s.mean(dim=1, keepdim=True)
        s_std = s.std(dim=1, unbiased=False, keepdim=True)
        return torch.where(s_std > 1e-5, (s - s_mean) / (s_std + 1e-6), torch.zeros_like(s))

    z_teacher = (0.5 * _safe_zscore(dev_144) + 0.5 * _safe_zscore(cls_cos_144)).clamp(-3.0, 3.0)
    tissue_gate = torch.log(tissue_144.clamp(min=float(bg_min_tissue), max=1.0))
    logits = z_teacher / float(fg_tau) + tissue_gate
    weights = float(n_cells) * torch.softmax(logits, dim=1)  # 均值恒等于 1.0
    return weights


def forward_spatial_teacher(
    model,
    batch_px,
    num_regs,
    device,
    use_fp16,
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    fg_tau=1.0,
    lse_tau=1.0,
    patch_size=PATCH_SIZE,
):
    """单批前向提取：开启位置编码动态插值，输出全局、LSE、12x12 空间特征及前景显著性权重。"""
    _, _, h, w = batch_px.shape
    validate_hw((h, w), patch_size=patch_size)
    h_grid, w_grid = h // patch_size, w // patch_size
    expected_patches = h_grid * w_grid

    px_dev = batch_px.to(device, dtype=torch.float16 if use_fp16 else torch.float32, non_blocking=True)
    with torch.inference_mode():
        import inspect
        fwd_params = inspect.signature(model.forward).parameters
        if "interpolate_pos_encoding" in fwd_params:
            outputs = model(pixel_values=px_dev, interpolate_pos_encoding=True)
        else:
            # Dinov2Model 在 transformers 4.43.x 等版本无显式 interpolate_pos_encoding 形参，内部自动按输入尺寸插值位置编码
            outputs = model(pixel_values=px_dev)
        last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        hidden_f = last_hidden.float()

        expected_seq = 1 + int(num_regs) + expected_patches
        if hidden_f.ndim != 3 or hidden_f.shape[1] != expected_seq:
            raise ValueError(
                f"老师输出序列长度不匹配：输入 {(h, w)} 预期 1+{num_regs}+{expected_patches}={expected_seq}，"
                f"实际 {tuple(hidden_f.shape)}"
            )

        cls_vec = hidden_f[:, 0, :]
        patch_tokens = hidden_f[:, 1 + int(num_regs):, :]  # (B, H_g*W_g, D)
        raw_mean = patch_tokens.mean(dim=1)
        raw_lse = compute_logsumexp_pool(patch_tokens, tau=lse_tau)

        bsz, _, dim = patch_tokens.shape
        patch_map = patch_tokens.reshape(bsz, h_grid, w_grid, dim).permute(0, 3, 1, 2).contiguous()
        pooled_12 = F.adaptive_avg_pool2d(patch_map, (TARGET_GRID_H, TARGET_GRID_W))
        spatial_144 = pooled_12.permute(0, 2, 3, 1).reshape(bsz, N_SPATIAL_CELLS, dim).contiguous()

        fg_w = compute_foreground_weights(
            px_dev.float(), cls_vec, spatial_144, mean=mean, std=std, fg_tau=fg_tau
        )

    return {
        "cls": cls_vec.cpu(),
        "raw_mean": raw_mean.cpu(),
        "raw_lse": raw_lse.cpu(),
        "spatial_144": spatial_144.cpu(),
        "fg_weights": fg_w.cpu(),
    }


def verify_cv_manifest_isolation(cv_manifest):
    """红线 1：确认 CV 池与封存的 test_sealed 零文件/零患者组重叠，且只返回 pool。"""
    if cv_manifest.get("schema") != "bach-grouped-cv-v1":
        raise ValueError(f"不支持的 CV 清单 schema：{cv_manifest.get('schema')}")
    pool = cv_manifest["pool"]
    sealed = cv_manifest.get("test_sealed", [])
    pool_files = {r["file"].replace("\\", "/") for r in pool}
    sealed_files = {r["file"].replace("\\", "/") for r in sealed}
    if pool_files & sealed_files:
        raise ValueError("CV pool 与 test_sealed 存在文件重叠！")
    pool_groups = {r["group_id"] for r in pool}
    sealed_groups = {r["group_id"] for r in sealed}
    if pool_groups & sealed_groups:
        raise ValueError("CV pool 与 test_sealed 存在患者来源组重叠！")
    return pool


def verify_unlabeled_pool_isolation(manifest):
    """红线 1：确认无标签池不含任何 BACH Photos 与 BRACS val/test，且 train/val WSI 零重叠。"""
    if manifest.get("schema") != "stage-b-unlabeled-pool-v1":
        raise ValueError(f"不支持的无标签池清单 schema：{manifest.get('schema')}")
    tr = manifest["train"]
    va = manifest["val"]
    if len(tr) != int(manifest["n_train"]) or len(va) != int(manifest["n_val"]):
        raise ValueError("无标签池清单样本计数与实际列表长度不符。")

    tr_groups = {r["group_id"] for r in tr}
    va_groups = {r["group_id"] for r in va}
    if tr_groups & va_groups:
        raise ValueError("无标签池 train 与 val 存在 WSI group_id 重叠！")

    forbidden_tokens = ("/photos/", "/bracs_pre2048/val/", "/bracs_pre2048/test/", "/val/", "/test/")
    for split_name, recs in (("train", tr), ("val", va)):
        for r in recs:
            src = r.get("source")
            if src not in ("bach_partb_wsi", "bracs_train"):
                raise ValueError(f"无标签池 {split_name} 出现未授权数据来源：{src}")
            norm_p = "/" + r["path"].replace("\\", "/").lower().strip("/") + "/"
            if "/iciar2018_bach_challenge/photos/" in norm_p:
                raise ValueError(f"严重泄漏：无标签池包含 BACH Photos 图像：{r['path']}")
            if src == "bracs_train" and ("/val/" in norm_p or "/test/" in norm_p):
                raise ValueError(f"严重泄漏：无标签池包含 BRACS val/test 图像：{r['path']}")
            _ = forbidden_tokens  # 保留审计语义清晰


class _IndexedImageDataset(Dataset):
    def __init__(self, paths, indices, transform):
        self.paths = paths
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(self.indices[i])


def _next_attempt_log(directory, prefix="extract_attempt"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    attempt = 0
    while (directory / f"{prefix}_{attempt:03d}.log").exists():
        attempt += 1
    return directory / f"{prefix}_{attempt:03d}.log"


# ==============================================================================
# 子任务 049-A：BACH 320 张 CV 池高分辨老师只读探针提取与对比
# ==============================================================================


def make_cv_probe_contract(cv_manifest_path, cv_manifest, model_key, input_hw, fg_tau=1.0, lse_tau=1.0):
    spec = MODEL_SPECS[model_key]
    h, w = validate_hw(input_hw)
    return {
        "schema": "spatial-teacher-cv-probe-v1",
        "cv_manifest_sha256": sha256(cv_manifest_path),
        "pool_sha256": cv_manifest["pool_sha256"],
        "pool_size": int(cv_manifest["pool_size"]),
        "model_key": model_key,
        "repo_id": spec["repo_id"],
        "input_hw": [h, w],
        "interpolate_pos_encoding": True,
        "grid_hw": [TARGET_GRID_H, TARGET_GRID_W],
        "fg_tau": float(fg_tau),
        "lse_tau": float(lse_tau),
        "mean": list(spec["mean"]),
        "std": list(spec["std"]),
    }


def _check_cv_probe_cache(cache_file, contract_sha, expected_n, hidden_dim=None):
    if not Path(cache_file).is_file():
        return None
    try:
        pack = torch.load(cache_file, map_location="cpu", weights_only=True)
        if pack.get("contract_sha256") != contract_sha:
            return None
        cls_t = pack["cls"]
        mean_t = pack["raw_mean"]
        lse_t = pack["raw_lse"]
        sp_t = pack["spatial_144"]
        fg_t = pack["fg_weights"]
        if cls_t.shape[0] != expected_n or cls_t.ndim != 2:
            return None
        d = cls_t.shape[1]
        if hidden_dim is not None and d != hidden_dim:
            return None
        if mean_t.shape != (expected_n, d) or lse_t.shape != (expected_n, d):
            return None
        if sp_t.shape != (expected_n, N_SPATIAL_CELLS, d) or fg_t.shape != (expected_n, N_SPATIAL_CELLS):
            return None
        for t in (cls_t, mean_t, lse_t, sp_t, fg_t):
            if not torch.isfinite(t.float()).all():
                return None
        return pack
    except (OSError, RuntimeError, KeyError, ValueError, EOFError):
        return None


def extract_cv_probe_resolution(
    cv_manifest_path,
    cache_dir,
    input_hw,
    model_key="midnight",
    hf_home="G:/hf_cache",
    device="cpu",
    batch_size=16,
    workers=0,
    fg_tau=1.0,
    lse_tau=1.0,
    loaded_teacher=None,
    forbid_c_drive=True,
):
    """提取单个分辨率下 BACH 320 张 CV 池特征（严格不碰 test_sealed，幂等缓存）。"""
    check_not_c_drive(cache_dir, forbid_c_drive=forbid_c_drive)
    check_not_c_drive(hf_home, forbid_c_drive=forbid_c_drive)

    cv_manifest_path = Path(cv_manifest_path)
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    pool = verify_cv_manifest_isolation(cv_manifest)
    h, w = validate_hw(input_hw)

    contract = make_cv_probe_contract(cv_manifest_path, cv_manifest, model_key, (h, w), fg_tau=fg_tau, lse_tau=lse_tau)
    contract_sha = canonical_sha256(contract)
    cache_dir = Path(cache_dir)
    contract_path = cache_dir / "contract.json"
    cache_file = cache_dir / "cv_pool_spatial_probe.pt"

    if contract_path.is_file():
        if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
            raise ValueError(f"CV 探针缓存合同不匹配，拒绝混用：{cache_dir}")
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(contract, contract_path)

    log_path = _next_attempt_log(cache_dir, "extract_attempt")
    cached = _check_cv_probe_cache(cache_file, contract_sha, len(pool))
    if cached is not None:
        with log_path.open("x", encoding="utf-8") as log:
            print(f"Idempotent skip: input_hw={(h, w)} computed=0 skipped={len(pool)}", file=log, flush=True)
        return {"computed": 0, "skipped": len(pool), "log_path": str(log_path), "pack": cached, "teacher": loaded_teacher}

    spec = MODEL_SPECS[model_key]
    use_fp16 = device.startswith("cuda") and spec["dtype"] == "float16"
    if loaded_teacher is None:
        model, num_regs, hidden_size = load_teacher_model(model_key, device, hf_home)
        loaded_teacher = (model, num_regs, hidden_size)
    else:
        model, num_regs, hidden_size = loaded_teacher

    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    paths = [photos_root / r["file"] for r in pool]
    tf = build_spatial_transform((h, w), spec["mean"], spec["std"])
    ds = _IndexedImageDataset(paths, list(range(len(pool))), tf)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
    )

    n = len(pool)
    cls_all = torch.empty((n, hidden_size), dtype=torch.float32)
    mean_all = torch.empty((n, hidden_size), dtype=torch.float32)
    lse_all = torch.empty((n, hidden_size), dtype=torch.float32)
    sp_all = torch.empty((n, N_SPATIAL_CELLS, hidden_size), dtype=torch.float16)
    fg_all = torch.empty((n, N_SPATIAL_CELLS), dtype=torch.float32)

    with log_path.open("x", encoding="utf-8") as log:
        print(
            f"Start CV probe extract model={model_key} input_hw={(h, w)} n={n} device={device}",
            file=log,
            flush=True,
        )
        done = 0
        for batch_px, idxs in loader:
            out = forward_spatial_teacher(
                model,
                batch_px,
                num_regs,
                device,
                use_fp16,
                mean=spec["mean"],
                std=spec["std"],
                fg_tau=fg_tau,
                lse_tau=lse_tau,
            )
            idx_t = torch.as_tensor(idxs, dtype=torch.long)
            cls_all[idx_t] = out["cls"]
            mean_all[idx_t] = out["raw_mean"]
            lse_all[idx_t] = out["raw_lse"]
            sp_fp16 = out["spatial_144"].to(torch.float16)
            if not torch.isfinite(sp_fp16.float()).all():
                raise ValueError("空间特征转换为 float16 后出现 NaN/Inf。")
            sp_all[idx_t] = sp_fp16
            fg_all[idx_t] = out["fg_weights"]
            done += len(idxs)
            if done % 80 < batch_size or done == n:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0
                print(f"  computed {done}/{n} peak_vram_mb={peak_mb:.1f}", file=log, flush=True)

        for name, tensor in (
            ("cls", cls_all),
            ("raw_mean", mean_all),
            ("raw_lse", lse_all),
            ("spatial_144", sp_all.float()),
            ("fg_weights", fg_all),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} 存在 NaN/Inf。")

        pack = {
            "contract_sha256": contract_sha,
            "input_hw": [h, w],
            "cls": cls_all,
            "raw_mean": mean_all,
            "raw_lse": lse_all,
            "spatial_144": sp_all,
            "fg_weights": fg_all,
        }
        atomic_torch_save(pack, cache_file)
        print(f"Done computed={n} skipped=0 -> {cache_file}", file=log, flush=True)

    return {"computed": n, "skipped": 0, "log_path": str(log_path), "pack": pack, "teacher": loaded_teacher}


def build_probe_views_from_pack(pack):
    """从提取结果构造 5 种对比特征视图（等权均值 vs LogSumExp vs 12x12 等权/前景加权）。"""
    cls_np = pack["cls"].float().numpy()
    mean_np = pack["raw_mean"].float().numpy()
    lse_np = pack["raw_lse"].float().numpy()
    sp = pack["spatial_144"].float()         # (N, 144, D)
    fg = pack["fg_weights"].float()          # (N, 144)
    fg_norm = fg / fg.mean(dim=1, keepdim=True).clamp_min(1e-6)

    grid12_mean = sp.mean(dim=1).numpy()
    grid12_fg_mean = (sp * fg_norm.unsqueeze(-1)).mean(dim=1).numpy()

    return {
        "whole_cls": cls_np,
        "whole_cls_mean": np.concatenate([cls_np, mean_np], axis=1),
        "whole_cls_lse": np.concatenate([cls_np, lse_np], axis=1),
        "grid12_cls_mean": np.concatenate([cls_np, grid12_mean], axis=1),
        "grid12_cls_fg_mean": np.concatenate([cls_np, grid12_fg_mean], axis=1),
    }


def evaluate_cv_probe_resolutions(
    cv_manifest_path,
    output_dir,
    resolutions=((224, 224), (336, 336), (378, 504)),
    c_grid=(0.001, 0.01, 0.1, 1.0),
    model_key="midnight",
    hf_home="G:/hf_cache",
    device="cpu",
    batch_size=16,
    workers=0,
    fg_tau=1.0,
    lse_tau=1.0,
    forbid_c_drive=True,
):
    """运行 049-A 全分辨率 × 汇聚方式 5x3 分组 CV 探针对比，并输出最优版本决策与配对检验。"""
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    cv_manifest_path = Path(cv_manifest_path)
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    pool = verify_cv_manifest_isolation(cv_manifest)
    y = np.array([int(r["label"]) for r in pool], dtype=np.int64)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_teacher = None
    resolution_summaries = {}
    best_by_res = {}
    best_probs_by_res = {}

    for hw in resolutions:
        h, w = validate_hw(hw)
        res_tag = f"{h}x{w}"
        ext = extract_cv_probe_resolution(
            cv_manifest_path=cv_manifest_path,
            cache_dir=out_dir / f"cache_{res_tag}",
            input_hw=(h, w),
            model_key=model_key,
            hf_home=hf_home,
            device=device,
            batch_size=batch_size,
            workers=workers,
            fg_tau=fg_tau,
            lse_tau=lse_tau,
            loaded_teacher=loaded_teacher,
            forbid_c_drive=forbid_c_drive,
        )
        loaded_teacher = ext["teacher"]
        views = build_probe_views_from_pack(ext["pack"])

        entries = []
        best_res_entry = None
        best_res_Full = None
        for view_name, X in views.items():
            for c_val in c_grid:
                res = run_cv_logreg(X, y, cv_manifest, c_val=c_val)
                entry = {
                    "resolution_hw": [h, w],
                    "resolution_tag": res_tag,
                    "n_patches": (h // PATCH_SIZE) * (w // PATCH_SIZE),
                    "view": view_name,
                    "dim": int(X.shape[1]),
                    "C": float(c_val),
                    "mean_acc": round(res["mean_acc"], 6),
                    "mean_macro_f1": round(res["mean_macro_f1"], 6),
                    "mean_macro_auc": round(res["mean_macro_auc"], 6),
                    "mean_cancer_to_benign": round(res["mean_cancer_to_benign"], 2),
                    "mean_cancer_to_nonmalignant": round(res["mean_cancer_to_nonmalignant"], 2),
                    "rep_macro_f1s": [round(r["metrics"]["macro_f1"], 6) for r in res["repeats"]],
                    "rep0_metrics": res["repeats"][0]["metrics"],
                }
                entries.append(entry)
                print(
                    f"[{res_tag:7s}] {view_name:18s} C={c_val:<5g} | "
                    f"5x3_F1={entry['mean_macro_f1']:.4f} AUC={entry['mean_macro_auc']:.4f} "
                    f"ACC={entry['mean_acc']:.4f} c->nm={entry['mean_cancer_to_nonmalignant']:.2f}",
                    flush=True,
                )
                key_curr = (
                    entry["mean_macro_f1"],
                    -entry["mean_cancer_to_nonmalignant"],
                    entry["mean_macro_auc"],
                )
                key_best = (
                    (
                        best_res_entry["mean_macro_f1"],
                        -best_res_entry["mean_cancer_to_nonmalignant"],
                        best_res_entry["mean_macro_auc"],
                    )
                    if best_res_entry is not None
                    else None
                )
                if key_best is None or key_curr > key_best:
                    best_res_entry = entry
                    best_res_Full = res

        resolution_summaries[res_tag] = {
            "computed": ext["computed"],
            "skipped": ext["skipped"],
            "best": best_res_entry,
            "all_entries": entries,
        }
        best_by_res[res_tag] = best_res_entry
        best_probs_by_res[res_tag] = best_res_Full["repeats"][0]["oof_probs"]

    # 与 224x224 基准（或第一个分辨率）做配对统计比较，选定供 049-B / 050 使用的最优分辨率
    base_tag = "224x224" if "224x224" in best_by_res else next(iter(best_by_res))
    base_entry = best_by_res[base_tag]
    base_preds = np.argmax(best_probs_by_res[base_tag], axis=1)

    comparisons_vs_base = {}
    selected_tag = base_tag
    for tag, entry in best_by_res.items():
        if tag != base_tag:
            cand_preds = np.argmax(best_probs_by_res[tag], axis=1)
            comparisons_vs_base[tag] = {
                "delta_5x3_mean_macro_f1": round(entry["mean_macro_f1"] - base_entry["mean_macro_f1"], 6),
                "delta_5x3_mean_macro_auc": round(entry["mean_macro_auc"] - base_entry["mean_macro_auc"], 6),
                "rep0_mcnemar": mcnemar_exact(y, cand_preds, base_preds),
                "rep0_bootstrap_macro_f1": paired_macro_f1_bootstrap(y, cand_preds, base_preds, n_boot=2000, seed=0),
            }
        sel_curr = (
            entry["mean_macro_f1"],
            -entry["mean_cancer_to_nonmalignant"],
            entry["mean_macro_auc"],
        )
        sel_best = (
            best_by_res[selected_tag]["mean_macro_f1"],
            -best_by_res[selected_tag]["mean_cancer_to_nonmalignant"],
            best_by_res[selected_tag]["mean_macro_auc"],
        )
        if sel_curr > sel_best:
            selected_tag = tag

    summary = {
        "schema": "exp049a-probe-summary-v1",
        "model_key": model_key,
        "cv_manifest_sha256": sha256(cv_manifest_path),
        "baseline_tag": base_tag,
        "selected_tag": selected_tag,
        "selected_hw": best_by_res[selected_tag]["resolution_hw"],
        "selected_best_entry": best_by_res[selected_tag],
        "best_by_resolution": best_by_res,
        "comparisons_vs_baseline": comparisons_vs_base,
        "resolutions": resolution_summaries,
    }
    atomic_write_json(summary, out_dir / "probe_049a_summary.json")
    return summary


# ==============================================================================
# 子任务 049-B：18,757 张无标签池 12x12 空间特征 memmap + 前景显著性缓存提取
# ==============================================================================


def make_unlabeled_spatial_contract(
    pool_manifest_path,
    manifest,
    model_key,
    input_hw,
    bracs_aspect_mode="preserve_aspect",
    fg_tau=1.0,
    hidden_size=1536,
):
    spec = MODEL_SPECS[model_key]
    h, w = validate_hw(input_hw)
    if bracs_aspect_mode not in ("match_input", "preserve_aspect"):
        raise ValueError(f"未知 bracs_aspect_mode：{bracs_aspect_mode}")
    return {
        "schema": "stage-b-spatial-teacher-v1",
        "pool_manifest_sha256": sha256(pool_manifest_path),
        "model_key": model_key,
        "repo_id": spec["repo_id"],
        "input_hw": [h, w],
        "bracs_aspect_mode": bracs_aspect_mode,
        "interpolate_pos_encoding": True,
        "grid_hw": [TARGET_GRID_H, TARGET_GRID_W],
        "n_spatial_cells": N_SPATIAL_CELLS,
        "spatial_dim": int(hidden_size),
        "global_dim": int(hidden_size * 2),
        "fg_tau": float(fg_tau),
        "n_train": int(manifest["n_train"]),
        "n_val": int(manifest["n_val"]),
        "dtype": "float16",
        "mean": list(spec["mean"]),
        "std": list(spec["std"]),
    }


def open_spatial_memmap(mmap_path, n_items, spatial_dim=1536, mode="r"):
    return np.memmap(
        str(mmap_path),
        dtype=np.float16,
        mode=mode,
        shape=(int(n_items), N_SPATIAL_CELLS, int(spatial_dim)),
    )


def verify_completed_split(split_dir, contract, n_items, verify_mmap_sha=False):
    """核验单个 split (train 或 val) 的三件套产物是否完整、合同一致、无 NaN/Inf、前景权重合规。"""
    split_dir = Path(split_dir)
    meta_path = split_dir / "split_complete.json"
    mmap_path = split_dir / "spatial_tokens.mmap"
    global_path = split_dir / "global_cls_mean.pt"
    fg_path = split_dir / "fg_weights.pt"

    if not (meta_path.is_file() and mmap_path.is_file() and global_path.is_file() and fg_path.is_file()):
        return False

    try:
        csha = canonical_sha256(contract)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("contract_sha256") != csha or int(meta.get("n_items", -1)) != int(n_items):
            return False

        dim = int(contract["spatial_dim"])
        expected_bytes = int(n_items) * N_SPATIAL_CELLS * dim * 2
        if mmap_path.stat().st_size != expected_bytes:
            return False

        g_pack = torch.load(global_path, map_location="cpu", weights_only=True)
        w_pack = torch.load(fg_path, map_location="cpu", weights_only=True)
        if g_pack.get("contract_sha256") != csha or w_pack.get("contract_sha256") != csha:
            return False

        g_feats = g_pack["feats"]
        w_feats = w_pack["weights"]
        if g_feats.dtype != torch.float16 or tuple(g_feats.shape) != (n_items, dim * 2):
            return False
        if w_feats.dtype != torch.float16 or tuple(w_feats.shape) != (n_items, N_SPATIAL_CELLS):
            return False
        if not torch.isfinite(g_feats.float()).all() or not torch.isfinite(w_feats.float()).all():
            return False
        w_f32 = w_feats.float()
        if (w_f32 < 0).any() or (w_f32 > float(N_SPATIAL_CELLS) + 0.5).any():
            return False
        if n_items > 0 and (w_f32.mean(dim=1) - 1.0).abs().max().item() > 1e-2:
            return False

        if verify_mmap_sha:
            if file_sha256_chunked(mmap_path) != meta.get("spatial_mmap_sha256"):
                return False
        return True
    except (OSError, RuntimeError, KeyError, ValueError, EOFError):
        return False


def _group_records_by_target_hw(records, pending_indices, input_hw, bracs_aspect_mode):
    """按目标输入 (H, W) 分桶，保证每个 DataLoader 内尺寸一致且无失真。"""
    h_in, w_in = validate_hw(input_hw)
    target_tokens = (h_in // PATCH_SIZE) * (w_in // PATCH_SIZE)
    buckets = {}
    for idx in pending_indices:
        rec = records[idx]
        if bracs_aspect_mode == "preserve_aspect" and rec.get("source") == "bracs_train":
            with Image.open(rec["path"]) as im:
                hw = compute_aspect_aware_hw(im.size, target_tokens=target_tokens)
        else:
            hw = (h_in, w_in)
        buckets.setdefault(hw, []).append(idx)
    return buckets


def _extract_unlabeled_split(
    split_name,
    records,
    split_dir,
    contract,
    model,
    num_regs,
    spec,
    device,
    batch_size,
    workers,
    log,
):
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    n = len(records)
    dim = int(contract["spatial_dim"])
    csha = canonical_sha256(contract)

    if verify_completed_split(split_dir, contract, n, verify_mmap_sha=False):
        print(f"[{split_name}] 已完成且合同校验通过，跳过 {n} 条。", file=log, flush=True)
        return {"computed": 0, "skipped": n}

    staging_meta_path = split_dir / "staging_contract.json"
    done_mask_path = split_dir / "done_mask.npy"
    tmp_spatial_path = split_dir / "spatial_tokens.mmap.part"
    tmp_global_path = split_dir / "global_cls_mean.mmap.part"
    tmp_fg_path = split_dir / "fg_weights.mmap.part"

    expected_spatial_bytes = n * N_SPATIAL_CELLS * dim * 2
    expected_global_bytes = n * (dim * 2) * 2
    expected_fg_bytes = n * N_SPATIAL_CELLS * 2

    can_resume_partial = (
        staging_meta_path.is_file()
        and done_mask_path.is_file()
        and tmp_spatial_path.is_file()
        and tmp_global_path.is_file()
        and tmp_fg_path.is_file()
        and tmp_spatial_path.stat().st_size == expected_spatial_bytes
        and tmp_global_path.stat().st_size == expected_global_bytes
        and tmp_fg_path.stat().st_size == expected_fg_bytes
    )
    if can_resume_partial:
        try:
            st = json.loads(staging_meta_path.read_text(encoding="utf-8"))
            can_resume_partial = st.get("contract_sha256") == csha and int(st.get("n_items", -1)) == n
        except (OSError, ValueError):
            can_resume_partial = False

    if can_resume_partial:
        done_mask = np.load(done_mask_path)
        if done_mask.shape != (n,) or done_mask.dtype != np.bool_:
            can_resume_partial = False

    if not can_resume_partial:
        done_mask = np.zeros((n,), dtype=np.bool_)
        mm_mode = "w+"
        atomic_write_json({"contract_sha256": csha, "n_items": n}, staging_meta_path)
        np.save(done_mask_path, done_mask)
    else:
        mm_mode = "r+"

    skipped = int(done_mask.sum())
    pending = [i for i, ok in enumerate(done_mask) if not ok]
    computed = 0

    sp_mm = np.memmap(str(tmp_spatial_path), dtype=np.float16, mode=mm_mode, shape=(n, N_SPATIAL_CELLS, dim))
    gl_mm = np.memmap(str(tmp_global_path), dtype=np.float16, mode=mm_mode, shape=(n, dim * 2))
    fg_mm = np.memmap(str(tmp_fg_path), dtype=np.float16, mode=mm_mode, shape=(n, N_SPATIAL_CELLS))

    try:
        use_fp16 = device.startswith("cuda") and spec["dtype"] == "float16"
        buckets = _group_records_by_target_hw(
            records, pending, contract["input_hw"], contract["bracs_aspect_mode"]
        )
        print(
            f"[{split_name}] pending={len(pending)} skipped={skipped} shape_buckets={len(buckets)}",
            file=log,
            flush=True,
        )

        for hw, bucket_idxs in sorted(buckets.items()):
            tf = build_spatial_transform(hw, spec["mean"], spec["std"])
            bucket_paths = [records[i]["path"] for i in bucket_idxs]
            # 小桶使用单进程读取，避免频繁拉起子进程开销
            eff_workers = workers if len(bucket_idxs) >= max(batch_size * 4, 64) else 0
            ds = _IndexedImageDataset(bucket_paths, bucket_idxs, tf)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=eff_workers,
                pin_memory=device.startswith("cuda"),
                persistent_workers=eff_workers > 0,
            )
            for batch_px, orig_idxs in loader:
                out = forward_spatial_teacher(
                    model,
                    batch_px,
                    num_regs,
                    device,
                    use_fp16,
                    mean=spec["mean"],
                    std=spec["std"],
                    fg_tau=contract["fg_tau"],
                )
                sp_fp16 = out["spatial_144"].to(torch.float16)
                gl_fp16 = torch.cat([out["cls"], out["raw_mean"]], dim=1).to(torch.float16)
                fg_fp16 = out["fg_weights"].to(torch.float16)

                for name, t in (("spatial_144", sp_fp16), ("global_cls_mean", gl_fp16), ("fg_weights", fg_fp16)):
                    if not torch.isfinite(t.float()).all():
                        raise ValueError(f"[{split_name}] 批次 {name} 存在 NaN/Inf！")

                idx_np = np.asarray(orig_idxs, dtype=np.int64)
                sp_mm[idx_np] = sp_fp16.numpy()
                gl_mm[idx_np] = gl_fp16.numpy()
                fg_mm[idx_np] = fg_fp16.numpy()
                done_mask[idx_np] = True
                computed += len(idx_np)

                if computed % 1000 < batch_size or (skipped + computed) == n:
                    sp_mm.flush()
                    gl_mm.flush()
                    fg_mm.flush()
                    np.save(done_mask_path, done_mask)
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0
                    print(
                        f"  [{split_name}] progress={skipped + computed}/{n} "
                        f"(computed={computed}, skipped={skipped}) hw={hw} peak_vram_mb={peak_mb:.1f}",
                        file=log,
                        flush=True,
                    )

        if not bool(done_mask.all()):
            raise RuntimeError(f"[{split_name}] 提取结束后仍有未覆盖样本：{int((~done_mask).sum())}")

        # 分块流式核验全量 memmap 零 NaN/Inf（单块 256 条 < 115 MB 系统内存）
        for start in range(0, n, 256):
            end = min(n, start + 256)
            chunk = np.asarray(sp_mm[start:end], dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise ValueError(f"[{split_name}] spatial_tokens 行 {start}..{end} 检出 NaN/Inf！")

        global_tensor = torch.from_numpy(np.array(gl_mm, copy=True))
        fg_tensor = torch.from_numpy(np.array(fg_mm, copy=True))
    finally:
        close_memmap(sp_mm)
        close_memmap(gl_mm)
        close_memmap(fg_mm)
        del sp_mm, gl_mm, fg_mm
        gc.collect()

    final_spatial_path = split_dir / "spatial_tokens.mmap"
    final_global_path = split_dir / "global_cls_mean.pt"
    final_fg_path = split_dir / "fg_weights.pt"

    os.replace(tmp_spatial_path, final_spatial_path)
    atomic_torch_save({"feats": global_tensor, "contract_sha256": csha}, final_global_path)
    atomic_torch_save({"weights": fg_tensor, "contract_sha256": csha}, final_fg_path)

    spatial_sha = file_sha256_chunked(final_spatial_path)
    complete_meta = {
        "contract_sha256": csha,
        "split": split_name,
        "n_items": n,
        "spatial_shape": [n, N_SPATIAL_CELLS, dim],
        "global_shape": [n, dim * 2],
        "fg_weights_shape": [n, N_SPATIAL_CELLS],
        "dtype": "float16",
        "spatial_mmap_bytes": int(final_spatial_path.stat().st_size),
        "spatial_mmap_sha256": spatial_sha,
        "global_pt_sha256": file_sha256_chunked(final_global_path),
        "fg_weights_pt_sha256": file_sha256_chunked(final_fg_path),
    }
    atomic_write_json(complete_meta, split_dir / "split_complete.json")

    for cleanup_p in (tmp_global_path, tmp_fg_path, done_mask_path, staging_meta_path):
        cleanup_p.unlink(missing_ok=True)

    print(
        f"[{split_name}] finalized -> {final_spatial_path.name} ({complete_meta['spatial_mmap_bytes']} bytes, "
        f"sha256={spatial_sha[:12]}...)",
        file=log,
        flush=True,
    )
    return {"computed": computed, "skipped": skipped}


def extract_unlabeled_spatial_pool(
    pool_manifest_path,
    output_dir,
    input_hw=(378, 504),
    bracs_aspect_mode="preserve_aspect",
    model_key="midnight",
    hf_home="G:/hf_cache",
    device="cpu",
    batch_size=16,
    workers=2,
    fg_tau=1.0,
    hidden_size_hint=1536,
    forbid_c_drive=True,
):
    """运行 049-B：提取无标签池 18,757 张图像的 12x12 空间特征 memmap、全局特征与前景显著性权重。"""
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    check_not_c_drive(hf_home, forbid_c_drive=forbid_c_drive)

    pool_manifest_path = Path(pool_manifest_path)
    manifest = json.loads(pool_manifest_path.read_text(encoding="utf-8"))
    verify_unlabeled_pool_isolation(manifest)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    contract_path = out_dir / "contract.json"
    existing_contract = None
    if contract_path.is_file():
        existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        hidden_size_hint = int(existing_contract.get("spatial_dim", hidden_size_hint))

    provisional_contract = make_unlabeled_spatial_contract(
        pool_manifest_path=pool_manifest_path,
        manifest=manifest,
        model_key=model_key,
        input_hw=input_hw,
        bracs_aspect_mode=bracs_aspect_mode,
        fg_tau=fg_tau,
        hidden_size=hidden_size_hint,
    )
    if existing_contract is not None and existing_contract != provisional_contract:
        raise ValueError(f"无标签空间缓存目录合同不匹配，拒绝混用：{out_dir}")

    log_path = _next_attempt_log(out_dir, "extract_attempt")

    # 快速跨进程幂等跳过：无需加载 1.1B 老师进显存即可核验完成状态
    if existing_contract is not None:
        tr_ok = verify_completed_split(out_dir / "train", existing_contract, len(manifest["train"]))
        va_ok = verify_completed_split(out_dir / "val", existing_contract, len(manifest["val"]))
        if tr_ok and va_ok:
            total_n = len(manifest["train"]) + len(manifest["val"])
            with log_path.open("x", encoding="utf-8") as log:
                print(f"Idempotent skip all: computed=0 skipped={total_n}", file=log, flush=True)
            return {
                "computed": 0,
                "skipped": total_n,
                "train": {"computed": 0, "skipped": len(manifest["train"])},
                "val": {"computed": 0, "skipped": len(manifest["val"])},
                "log_path": str(log_path),
            }

    model, num_regs, hidden_size = load_teacher_model(model_key, device, hf_home)
    contract = make_unlabeled_spatial_contract(
        pool_manifest_path=pool_manifest_path,
        manifest=manifest,
        model_key=model_key,
        input_hw=input_hw,
        bracs_aspect_mode=bracs_aspect_mode,
        fg_tau=fg_tau,
        hidden_size=hidden_size,
    )
    if existing_contract is not None and existing_contract != contract:
        raise ValueError(f"模型实际 hidden_size={hidden_size} 与既有合同不一致：{out_dir}")
    if existing_contract is None:
        atomic_write_json(contract, contract_path)

    spec = MODEL_SPECS[model_key]
    with log_path.open("x", encoding="utf-8") as log:
        print(
            f"Loaded {spec['repo_id']} hidden_size={hidden_size} num_regs={num_regs} "
            f"input_hw={contract['input_hw']} bracs_aspect_mode={bracs_aspect_mode} on {device}",
            file=log,
            flush=True,
        )
        tr_res = _extract_unlabeled_split(
            "train",
            manifest["train"],
            out_dir / "train",
            contract,
            model,
            num_regs,
            spec,
            device,
            batch_size,
            workers,
            log,
        )
        va_res = _extract_unlabeled_split(
            "val",
            manifest["val"],
            out_dir / "val",
            contract,
            model,
            num_regs,
            spec,
            device,
            batch_size,
            workers,
            log,
        )
        total_comp = tr_res["computed"] + va_res["computed"]
        total_skip = tr_res["skipped"] + va_res["skipped"]
        print(f"All done! computed={total_comp} skipped={total_skip}", file=log, flush=True)

    return {
        "computed": total_comp,
        "skipped": total_skip,
        "train": tr_res,
        "val": va_res,
        "log_path": str(log_path),
    }


def _parse_hw_pair(text):
    parts = text.lower().replace(",", "x").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"分辨率格式应为 HxW（如 336x336 或 378x504），收到：{text}")
    return int(parts[0]), int(parts[1])


def main():
    parser = argparse.ArgumentParser(description="实验 049：高分辨空间老师探针与 12x12 无标签池空间特征提取")
    parser.add_argument("--hf-home", default="G:/hf_cache")
    parser.add_argument("--offline", action="store_true", help="强制 HuggingFace 离线加载本地缓存")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", choices=list(MODEL_SPECS), default="midnight")

    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe-cv", help="子任务 049-A：BACH 320 张 CV 池高分辨探针对比")
    p_probe.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_probe.add_argument("--output-dir", default=".scratch/exp049-spatial-teacher-20261219/probe_049a")
    p_probe.add_argument("--resolutions", type=_parse_hw_pair, nargs="+", default=[(224, 224), (336, 336), (378, 504)])
    p_probe.add_argument("--c-grid", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    p_probe.add_argument("--batch-size", type=int, default=16)
    p_probe.add_argument("--workers", type=int, default=2)
    p_probe.add_argument("--fg-tau", type=float, default=1.0)
    p_probe.add_argument("--lse-tau", type=float, default=1.0)

    p_pool = sub.add_parser("extract-pool", help="子任务 049-B：18,757 张无标签池 12x12 空间特征 memmap 提取")
    p_pool.add_argument("--pool-manifest", default=".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json")
    p_pool.add_argument("--output-dir", default=".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight")
    p_pool.add_argument("--input-hw", type=_parse_hw_pair, default=(378, 504))
    p_pool.add_argument("--bracs-aspect-mode", choices=["match_input", "preserve_aspect"], default="preserve_aspect")
    p_pool.add_argument("--batch-size", type=int, default=16)
    p_pool.add_argument("--workers", type=int, default=2)
    p_pool.add_argument("--fg-tau", type=float, default=1.0)

    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if args.command == "probe-cv":
        summary = evaluate_cv_probe_resolutions(
            cv_manifest_path=args.cv_manifest,
            output_dir=args.output_dir,
            resolutions=args.resolutions,
            c_grid=args.c_grid,
            model_key=args.model,
            hf_home=args.hf_home,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            fg_tau=args.fg_tau,
            lse_tau=args.lse_tau,
            forbid_c_drive=True,
        )
        print(
            json.dumps(
                {
                    "selected_tag": summary["selected_tag"],
                    "selected_hw": summary["selected_hw"],
                    "best_by_resolution": {
                        k: {
                            "view": v["view"],
                            "C": v["C"],
                            "mean_macro_f1": v["mean_macro_f1"],
                            "mean_macro_auc": v["mean_macro_auc"],
                            "mean_cancer_to_nonmalignant": v["mean_cancer_to_nonmalignant"],
                        }
                        for k, v in summary["best_by_resolution"].items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "extract-pool":
        res = extract_unlabeled_spatial_pool(
            pool_manifest_path=args.pool_manifest,
            output_dir=args.output_dir,
            input_hw=args.input_hw,
            bracs_aspect_mode=args.bracs_aspect_mode,
            model_key=args.model,
            hf_home=args.hf_home,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            fg_tau=args.fg_tau,
            forbid_c_drive=True,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""实验 058：组合 1（B2 零 BRACS 纯 Part B 预蒸馏 15 折 + B1 纯 ImageNet-1k 起点五组 15 折消融）。

设计原则（严格遵守红线 1/2/3 与零选模评估标准）：
1. B2 (`IN1k_B2_PartBOnly_Joint_A3`)：
   - 阶段一完全剔除全部 2,257 张 BRACS 图像，仅使用 BACH Part B 的 15,400 张训练图 + 1,100 张验证图（零 BRACS 图像、零类别文件夹筛选），
     全局与空间目标归一化统计量严格仅在 15,400 张 Part B 训练图上流式重算；
   - 阶段二执行标准 15 折（5 折 x 3 次重复）A3 微调（λ_sp=0.2, bb_wd=0.0, fc_lr=5e-4->5e-5, 50 轮）。
2. B1（纯 ImageNet-1k 起点 2.17M Fusion 五组 15 折统一消融，零 BRACS 有监督标签）：
   - A (`IN1k_A_NoDistill_A3`)   ：ImageNet 起点，不蒸馏，A3 微调（λ_sp=0.2, bb_wd=0.0），15 折；
   - B (`IN1k_B_GlobalOnly_A3`)  ：ImageNet 起点，仅全局蒸馏（30 轮），A3 微调，15 折；
   - C (`IN1k_C_SpatialOnly_A3`) ：ImageNet 起点，仅 12x12 空间蒸馏（30 轮），A3 微调，15 折；
   - D (`IN1k_D_Joint_A3`)       ：ImageNet 起点，联合蒸馏（直接复用 056-C 预蒸馏权重与 rep0 5 折，零改动历史目录，仅补跑 rep1/rep2 10 折）；
   - E (`IN1k_E_Joint_NoL2SP`)   ：复用 D 预蒸馏权重，单因素令 λ_sp=0.0（严格保持 bb_wd=0.0 与 fc_lr=5e-4 不变），15 折。
3. 评测口径：
   - 所有模型同步在固定第 50 轮 `last.pt`（零外层验证集选模，主口径）与 `best.pt`（副口径）上评估 BACH 320、BRACS val 176，
     并对 B/C/D/B2 冻结特征自动补齐 BreakHis 80 患者 Task A（完整线性适配）与 Task B（50 轮少样本适配）。
   - 全程支持阶段一与阶段二逐轮 `last.pt` 断点续训，物理封锁 `bach_test_80` 与 `bracs_test_326`。
"""
import os
from pathlib import Path

_DEFAULT_HF_HOME = os.environ.get("LIGHT_NET_HF_HOME", "G:/hf_cache")
if Path("G:/").exists() or os.environ.get("LIGHT_NET_HF_HOME"):
    os.environ.setdefault("HF_HOME", _DEFAULT_HF_HOME)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ.setdefault("TORCH_HOME", str(Path(os.environ["HF_HOME"]) / "torch"))

import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from cv_grouped_splits import compute_oof_metrics
from eval_051_bracs_val_and_15fold import (
    enumerate_bracs_val_only,
    open_unique_path,
    preload_bracs_val_tensors,
)
from exp052_backbones_and_distill import (
    ARCH_SPECS,
    build_arch_model,
    ensure_g_drive_caches,
    finetune_single_fold_052,
    forward_arch_with_spatial_and_gap,
    run_exp052_pretrain,
)
from exp053_breakhis_external_and_closing import (
    evaluate_breakhis_predictions,
    extract_fusion_gap_features,
    paired_binary_cluster_bootstrap,
)
from exp056_breakhis_calib_and_fusion_in1k import (
    enrich_cluster_bs_with_plus1,
    sample_fewshot_support_indices,
    verify_strict_fusion_ckpt,
)
from exp057_review_audit import (
    compute_binary_decision_rules,
    evaluate_breakhis_with_test_roi_cap,
    exact_mcnemar_two_sided,
    holm_bonferroni,
    infer_tensor_batch,
    load_model_from_checkpoint,
    loco_summary,
    paired_cluster_bootstrap_f1,
    preload_bach_pool_tensors,
)
from experiment_io import file_sha256
from extract_spatial_teacher_features import (
    N_SPATIAL_CELLS,
    check_not_c_drive,
    close_memmap,
    verify_completed_split,
)
from extract_teacher_features import atomic_torch_save, canonical_sha256
from run_cv_baseline_r import summarize_repeat_oof
from exp052_backbones_and_distill import seed_everything
from train_stage_b_pretrain import MLPProjector
from train_stage_b_spatial_pretrain import (
    SpatialProjector1x1,
    UnlabeledSpatialDataset,
    compute_spatial_pretrain_losses,
    prepare_fg_weights,
)

DEFAULT_POOL_MANIFEST = ".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json"
DEFAULT_SPATIAL_FEATS = ".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight_224"
DEFAULT_CV_MANIFEST = ".scratch/cv-5x3-20261214/cv_manifest.json"
DEFAULT_056C_PRETRAIN = ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/pretrain_fusion_in1k_050u/pretrain_best.pt"
DEFAULT_056C_CV_OURS = ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/cv_fusion_in1k_ours"
DEFAULT_BREAKHIS_MANIFEST = ".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json"
DEFAULT_OUT_ROOT = ".scratch/exp058-in1k-ablation-and-nobracs-20261228"


# ---------------------------------------------------------------------------
# B2 专用纯 Part B 过滤与零 BRACS 泄漏统计计算
# ---------------------------------------------------------------------------
def filter_partb_only_indices(records):
    """严格仅保留 source == 'bach_partb_wsi' 的索引，断言零 BRACS 路径残留。"""
    kept = []
    for i, rec in enumerate(records):
        src = str(rec.get("source", ""))
        path_l = str(rec.get("path", "")).lower()
        if src == "bach_partb_wsi":
            if "bracs" in path_l:
                raise RuntimeError(f"严重异常：bach_partb_wsi 记录路径含 bracs：{rec['path']}")
            kept.append(i)
    if not kept:
        raise ValueError("未筛选到任何 bach_partb_wsi 记录。")
    return kept


def standardize_global_subset_strict(tr_feats, va_feats, tr_subset_indices):
    """严格仅用 tr_subset_indices 计算均值/标准差，并对全张量执行标准化 + L2 归一化（避免改写原索引）。"""
    tr_f = tr_feats.float()
    va_f = va_feats.float()
    idx_t = torch.as_tensor(tr_subset_indices, dtype=torch.long)
    sub = tr_f[idx_t]
    mean = sub.mean(dim=0, keepdim=True)
    std = sub.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    tr_norm = F.normalize((tr_f - mean) / std, dim=-1, eps=1e-6)
    va_norm = F.normalize((va_f - mean) / std, dim=-1, eps=1e-6)
    return tr_norm, va_norm, mean.squeeze(0), std.squeeze(0)


def compute_subset_spatial_stats(mmap_path, total_n, subset_indices, spatial_dim=1536, chunk_size=512):
    """严格仅在 subset_indices（Part B 训练集）上流式计算空间特征通道均值与标准差 (1, 1, D)。"""
    mm = np.memmap(str(mmap_path), dtype=np.float16, mode="r", shape=(int(total_n), N_SPATIAL_CELLS, int(spatial_dim)))
    idx_arr = np.asarray(subset_indices, dtype=np.int64)
    sum_c = np.zeros((int(spatial_dim),), dtype=np.float64)
    sum_sq_c = np.zeros((int(spatial_dim),), dtype=np.float64)
    total_tokens = 0
    try:
        for start in range(0, len(idx_arr), int(chunk_size)):
            batch_idx = idx_arr[start : start + int(chunk_size)]
            arr = np.asarray(mm[batch_idx], dtype=np.float64).reshape(-1, int(spatial_dim))
            sum_c += arr.sum(axis=0)
            sum_sq_c += (arr * arr).sum(axis=0)
            total_tokens += arr.shape[0]
    finally:
        close_memmap(mm)
        del mm
    mean = sum_c / max(1, total_tokens)
    var = np.maximum(sum_sq_c / max(1, total_tokens) - mean * mean, 0.0)
    std = np.sqrt(var)
    std = np.maximum(std, 1e-6)
    return (
        torch.from_numpy(mean.astype(np.float32)).view(1, 1, -1),
        torch.from_numpy(std.astype(np.float32)).view(1, 1, -1),
    )


def run_partb_only_pretrain(
    pool_manifest_path=DEFAULT_POOL_MANIFEST,
    spatial_feats_dir=DEFAULT_SPATIAL_FEATS,
    output_dir=f"{DEFAULT_OUT_ROOT}/b2_partb_only/pretrain_partb_only_050u",
    epochs=30,
    warmup_epochs=3,
    batch_size=32,
    lr=2e-4,
    proj_lr=1e-3,
    min_lr_ratio=0.05,
    weight_decay=1e-4,
    input_size=384,
    workers=2,
    seed=0,
    device=None,
    hf_home="G:/hf_cache",
    forbid_c_drive=True,
):
    """B2 阶段一：纯 BACH Part B（15,400 训练 + 1,100 验证，零 BRACS、零类别目录筛选）联合预蒸馏，支持 last.pt 断点续训。"""
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    ensure_g_drive_caches(hf_home=hf_home, forbid_c_drive=forbid_c_drive)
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

    tr_indices = filter_partb_only_indices(manifest["train"])
    va_indices = filter_partb_only_indices(manifest["val"])
    assert len(tr_indices) > 0 and len(va_indices) > 0
    # 双重硬断言：100% 零 BRACS
    assert all(manifest["train"][i]["source"] == "bach_partb_wsi" for i in tr_indices)
    assert all(manifest["val"][i]["source"] == "bach_partb_wsi" for i in va_indices)

    tr_g_pack = torch.load(feats_dir / "train" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    va_g_pack = torch.load(feats_dir / "val" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
    if tr_g_pack.get("contract_sha256") != csha or va_g_pack.get("contract_sha256") != csha:
        raise ValueError("global_cls_mean.pt 合同哈希不匹配。")
    tr_g_norm, va_g_norm, _, _ = standardize_global_subset_strict(tr_g_pack["feats"], va_g_pack["feats"], tr_indices)

    if not verify_completed_split(feats_dir / "train", contract, len(manifest["train"])):
        raise ValueError("train 空间特征缓存校验失败。")
    if not verify_completed_split(feats_dir / "val", contract, len(manifest["val"])):
        raise ValueError("val 空间特征缓存校验失败。")

    spatial_dim = int(contract["spatial_dim"])
    global_dim = int(contract["global_dim"])
    tr_w_pack = torch.load(feats_dir / "train" / "fg_weights.pt", map_location="cpu", weights_only=True)
    va_w_pack = torch.load(feats_dir / "val" / "fg_weights.pt", map_location="cpu", weights_only=True)
    tr_fg = prepare_fg_weights(tr_w_pack["weights"], fg_mode="uniform")
    va_fg = prepare_fg_weights(va_w_pack["weights"], fg_mode="uniform")
    tr_mmap = feats_dir / "train" / "spatial_tokens.mmap"
    va_mmap = feats_dir / "val" / "spatial_tokens.mmap"

    stats_p = out_dir / "partb_only_spatial_train_stats.pt"
    if stats_p.is_file():
        st_pack = torch.load(stats_p, map_location="cpu", weights_only=True)
        if st_pack.get("contract_sha256") == csha and st_pack.get("n_partb_train") == len(tr_indices):
            sp_mean, sp_std = st_pack["sp_mean"], st_pack["sp_std"]
        else:
            sp_mean, sp_std = compute_subset_spatial_stats(tr_mmap, len(manifest["train"]), tr_indices, spatial_dim)
            atomic_torch_save({"contract_sha256": csha, "n_partb_train": len(tr_indices), "sp_mean": sp_mean, "sp_std": sp_std}, stats_p)
    else:
        sp_mean, sp_std = compute_subset_spatial_stats(tr_mmap, len(manifest["train"]), tr_indices, spatial_dim)
        atomic_torch_save({"contract_sha256": csha, "n_partb_train": len(tr_indices), "sp_mean": sp_mean, "sp_std": sp_std}, stats_p)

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

    model = build_arch_model("fusion", num_classes=4, pretrained=True, hf_home=hf_home, forbid_c_drive=forbid_c_drive).to(device)
    spec = ARCH_SPECS["fusion"]
    proj_global = MLPProjector(spec["gap_dim"], 1024, global_dim).to(device)
    proj_spatial = SpatialProjector1x1(spec["spatial_ch"], 768, spatial_dim).to(device)

    optimizer = AdamW([
        {"params": model.parameters(), "lr": float(lr), "weight_decay": float(weight_decay)},
        {"params": proj_global.parameters(), "lr": float(proj_lr), "weight_decay": float(weight_decay)},
        {"params": proj_spatial.parameters(), "lr": float(proj_lr), "weight_decay": float(weight_decay)},
    ])

    def _lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pretrain_contract = {
        "schema": "exp058-partb-only-pretrain-v1",
        "arch": "fusion",
        "distill_method": "global_spatial",
        "init_sha": "imagenet1k",
        "source_filter": "bach_partb_wsi_only_zero_bracs",
        "n_train": len(tr_indices),
        "n_val": len(va_indices),
        "teacher_contract_sha256": csha,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "proj_lr": float(proj_lr),
        "input_size": int(input_size),
        "seed": int(seed),
    }

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = -1
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if ck.get("pretrain_contract") != pretrain_contract:
            raise ValueError(f"PartB-only 预蒸馏断点合同不匹配：{last_ckpt}")
        saved_ep = int(ck["epoch"])
        if saved_ep >= int(epochs) - 1 and best_ckpt.is_file():
            print(f"[Skip] PartB-only pretrain {out_dir} 已完成全部 {epochs} 轮，幂等跳过。", flush=True)
            return {
                "best_epoch": int(ck["best_epoch"]),
                "best_val_loss": float(ck["best_val_loss"]),
                "pretrain_best_path": str(best_ckpt),
                "pretrain_best_sha256": file_sha256(best_ckpt),
                "n_train": len(tr_indices),
                "n_val": len(va_indices),
            }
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

    loader_kw = dict(num_workers=int(workers), pin_memory=use_amp, persistent_workers=(int(workers) > 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=(len(train_ds) >= batch_size), **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    attempt = 0
    while (out_dir / f"pretrain_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = out_dir / f"pretrain_attempt_{attempt:03d}.log"
    metrics_csv = out_dir / "pretrain_metrics.csv"
    write_header = not metrics_csv.is_file()

    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    try:
        with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
            mwriter = csv.writer(mfh)
            if write_header:
                mwriter.writerow(["epoch", "lr", "tr_loss", "tr_gcos", "tr_scos", "va_loss", "va_gcos", "va_scos", "vram_mib"])
            hdr = (
                f"[Exp058 B2 PartB-Only Pretrain] n_tr={len(tr_indices)} (0 BRACS) n_va={len(va_indices)} "
                f"start_ep={start_epoch}/{epochs} init=imagenet1k device={device}"
            )
            print(hdr, file=log, flush=True)
            print(hdr, flush=True)

            for ep in range(start_epoch, int(epochs)):
                model.train()
                proj_global.train()
                proj_spatial.train()
                tr_sums = {"loss": 0.0, "gcos": 0.0, "scos": 0.0}
                n_tr_b = 0
                for batch_data in train_loader:
                    img, g_norm, sp_raw, fg_w = [t.to(device, non_blocking=True) for t in batch_data]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, pre_gap, gap_vec = forward_arch_with_spatial_and_gap(model, "fusion", img)
                        loss, st = compute_spatial_pretrain_losses(
                            pre_gap, gap_vec, g_norm, sp_raw, fg_w,
                            proj_global, proj_spatial, sp_mean_dev, sp_std_dev,
                            alpha_spatial=1.0, beta_rel=0.0,
                        )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss at ep={ep}: {loss}")
                    if use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                    tr_sums["loss"] += float(loss.detach())
                    tr_sums["gcos"] += float(st["global_cos"])
                    tr_sums["scos"] += float(st["spatial_cos"])
                    n_tr_b += 1

                cur_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()
                for k in tr_sums:
                    tr_sums[k] /= max(1, n_tr_b)

                model.eval()
                proj_global.eval()
                proj_spatial.eval()
                va_sums = {"loss": 0.0, "gcos": 0.0, "scos": 0.0}
                n_va_b = 0
                with torch.inference_mode():
                    for batch_data in val_loader:
                        img, g_norm, sp_raw, fg_w = [t.to(device, non_blocking=True) for t in batch_data]
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            _, pre_gap, gap_vec = forward_arch_with_spatial_and_gap(model, "fusion", img)
                            loss, st = compute_spatial_pretrain_losses(
                                pre_gap, gap_vec, g_norm, sp_raw, fg_w,
                                proj_global, proj_spatial, sp_mean_dev, sp_std_dev,
                                alpha_spatial=1.0, beta_rel=0.0,
                            )
                        va_sums["loss"] += float(loss.detach())
                        va_sums["gcos"] += float(st["global_cos"])
                        va_sums["scos"] += float(st["spatial_cos"])
                        n_va_b += 1
                for k in va_sums:
                    va_sums[k] /= max(1, n_va_b)

                vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_amp else 0.0
                is_best = va_sums["loss"] < best_val_loss
                if is_best:
                    best_val_loss = float(va_sums["loss"])
                    best_epoch = int(ep)
                    atomic_torch_save({
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": int(ep),
                        "best_val_loss": best_val_loss,
                        "pretrain_contract": pretrain_contract,
                    }, best_ckpt)

                atomic_torch_save({
                    "epoch": int(ep),
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_val_loss),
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
                    f"{tr_sums['loss']:.6f}", f"{tr_sums['gcos']:.6f}", f"{tr_sums['scos']:.6f}",
                    f"{va_sums['loss']:.6f}", f"{va_sums['gcos']:.6f}", f"{va_sums['scos']:.6f}",
                    f"{vram:.1f}",
                ])
                mfh.flush()
                msg = (
                    f"ep={ep:02d} lr={cur_lr:.2e} tr={tr_sums['loss']:.4f}({tr_sums['gcos']:.4f},{tr_sums['scos']:.4f}) "
                    f"va={va_sums['loss']:.4f}({va_sums['gcos']:.4f},{va_sums['scos']:.4f}) vram={vram:.0f}MiB"
                    + (" *BEST*" if is_best else "")
                )
                print(msg, file=log, flush=True)
                print(msg, flush=True)
    finally:
        train_ds.close()
        val_ds.close()

    n_params = verify_strict_fusion_ckpt(best_ckpt)
    summary = {
        "schema": "exp058-partb-only-pretrain-summary-v1",
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "verified_params": int(n_params),
        "n_partb_train": len(tr_indices),
        "n_partb_val": len(va_indices),
        "pretrain_best_path": str(best_ckpt),
        "pretrain_best_sha256": file_sha256(best_ckpt),
    }
    (out_dir / "pretrain_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 统一只读评估（BACH 320 + BRACS val 176 双口径 last.pt/best.pt + BreakHis 特征评估）
# ---------------------------------------------------------------------------
def resolve_fold_dir(model_dirs_by_rep, rep_idx, fold_idx):
    """支持 D 组零拷贝复用 056-C 的 rep0 目录，同时从 exp058 目录读取 rep1/rep2。"""
    base = Path(model_dirs_by_rep[int(rep_idx)])
    return base / f"rep{int(rep_idx)}_fold{int(fold_idx)}"


def evaluate_exp058_all(
    out_root=DEFAULT_OUT_ROOT,
    cv_manifest_path=DEFAULT_CV_MANIFEST,
    bracs_dir="BRACS_pre2048",
    breakhis_manifest_path=DEFAULT_BREAKHIS_MANIFEST,
    n_boot=10000,
    n_episodes=50,
    batch_size=32,
    device=None,
    forbid_c_drive=True,
):
    check_not_c_drive(out_root, forbid_c_drive=forbid_c_drive)
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(out_root)
    eval_dir = root / "eval_summary"
    eval_dir.mkdir(parents=True, exist_ok=True)

    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    pool = cv_manifest["pool"]
    y_bach = np.array([int(r["label"]) for r in pool], dtype=np.int64)
    g_bach = [str(r["group_id"]) for r in pool]
    known_mask = np.array([r["patient_id"] is not None for r in pool], dtype=bool)
    known_no_p14_mask = np.array([r["patient_id"] is not None and str(r["patient_id"]) != "14" for r in pool], dtype=bool)
    no_p14_mask = np.array([str(r["group_id"]) != "patient:14" for r in pool], dtype=bool)

    print("[Eval 1/3] Preloading BACH 320 dev pool & BRACS val 176 tensors...", flush=True)
    bach_x, _ = preload_bach_pool_tensors(cv_manifest, input_size=384)
    val_items = enumerate_bracs_val_only(bracs_dir, split_name="val", expected_count=176)
    bracs_x, y_bracs = preload_bracs_val_tensors(val_items, input_size=384)
    g_bracs = [str(it["wsi_id"]) for it in val_items]

    group_specs = {
        "IN1k_A_NoDistill_A3": {0: root / "b1_in1k_ablation/cv_A_nodistill_a3", 1: root / "b1_in1k_ablation/cv_A_nodistill_a3", 2: root / "b1_in1k_ablation/cv_A_nodistill_a3"},
        "IN1k_B_GlobalOnly_A3": {0: root / "b1_in1k_ablation/cv_B_global_only_a3", 1: root / "b1_in1k_ablation/cv_B_global_only_a3", 2: root / "b1_in1k_ablation/cv_B_global_only_a3"},
        "IN1k_C_SpatialOnly_A3": {0: root / "b1_in1k_ablation/cv_C_spatial_only_a3", 1: root / "b1_in1k_ablation/cv_C_spatial_only_a3", 2: root / "b1_in1k_ablation/cv_C_spatial_only_a3"},
        "IN1k_D_Joint_A3": {0: Path(DEFAULT_056C_CV_OURS), 1: root / "b1_in1k_ablation/cv_D_joint_a3", 2: root / "b1_in1k_ablation/cv_D_joint_a3"},
        "IN1k_E_Joint_NoL2SP": {0: root / "b1_in1k_ablation/cv_E_joint_nol2sp", 1: root / "b1_in1k_ablation/cv_E_joint_nol2sp", 2: root / "b1_in1k_ablation/cv_E_joint_nol2sp"},
        "IN1k_B2_PartBOnly_Joint_A3": {0: root / "b2_partb_only/cv_partb_only_a3", 1: root / "b2_partb_only/cv_partb_only_a3", 2: root / "b2_partb_only/cv_partb_only_a3"},
    }

    print("[Eval 2/3] Evaluating all 6 groups under fixed Epoch 50 (last.pt) & best.pt...", flush=True)
    eval_modes = {"last_ep50": {"models": {}, "paired": {}}, "best_val_auc": {"models": {}, "paired": {}}}
    probs_cache = {"last_ep50": {}, "best_val_auc": {}}
    bracs_cache = {"last_ep50": {}, "best_val_auc": {}}

    for mode, ckpt_name in (("last_ep50", "last.pt"), ("best_val_auc", "best.pt")):
        for mname, rep_dirs in group_specs.items():
            bach_rep_probs = []
            bach_fold_f1s = []
            bracs_fold_probs = []
            bracs_fold_f1s = []
            fold_epochs = []
            for r in (0, 1, 2):
                oof_p = np.zeros((len(pool), 4), dtype=np.float64)
                for f in cv_manifest["repeats"][r]["folds"]:
                    f_idx = int(f["fold"])
                    va = np.array(f["val_indices"], dtype=np.int64)
                    ckpt_p = resolve_fold_dir(rep_dirs, r, f_idx) / ckpt_name
                    model, ep = load_model_from_checkpoint(ckpt_p, arch="fusion", device=device)
                    fold_epochs.append(int(ep))
                    pb = infer_tensor_batch(model, bach_x[va], device=device, batch_size=batch_size)
                    oof_p[va] = pb
                    bach_fold_f1s.append(float(compute_oof_metrics(y_bach[va], pb)["macro_f1"]))
                    pbr = infer_tensor_batch(model, bracs_x, device=device, batch_size=batch_size)
                    bracs_fold_probs.append(pbr)
                    bracs_fold_f1s.append(float(compute_oof_metrics(y_bracs, pbr)["macro_f1"]))
                    del model
                bach_rep_probs.append(oof_p)

            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

            rep_m = [compute_oof_metrics(y_bach, p) for p in bach_rep_probs]
            ens_b = np.mean(np.stack(bach_rep_probs, axis=0), axis=0)
            ens_bm = compute_oof_metrics(y_bach, ens_b)
            ens_br = np.mean(np.stack(bracs_fold_probs, axis=0), axis=0)
            ens_brm = compute_oof_metrics(y_bracs, ens_br)

            eval_modes[mode]["models"][mname] = {
                "epochs_min_med_max": [int(min(fold_epochs)), float(np.median(fold_epochs)), int(max(fold_epochs))],
                "bach_3rep_mean_f1": round(float(np.mean([m["macro_f1"] for m in rep_m])), 6),
                "bach_3rep_sd_f1": round(float(np.std([m["macro_f1"] for m in rep_m], ddof=1)), 6),
                "bach_fold_mean_f1": round(float(np.mean(bach_fold_f1s)), 6),
                "bach_fold_sd_f1": round(float(np.std(bach_fold_f1s, ddof=1)), 6),
                "bach_ens_f1": round(float(ens_bm["macro_f1"]), 6),
                "bach_3rep_mean_auc": round(float(np.mean([m["macro_auc"] for m in rep_m])), 6),
                "bach_mean_benign_rec": round(float(np.mean([m["per_class_recall"][0] for m in rep_m])), 6),
                "bach_mean_c2b": round(float(np.mean([m["cancer_to_benign"] for m in rep_m])), 4),
                "bach_mean_c2nm": round(float(np.mean([m["cancer_to_nonmalignant"] for m in rep_m])), 4),
                "bach_decision_rules": compute_binary_decision_rules(y_bach, bach_rep_probs),
                "bracs_val_ens_f1": round(float(ens_brm["macro_f1"]), 6),
                "bracs_val_ens_auc": round(float(ens_brm["macro_auc"]), 6),
                "bracs_val_fold_mean_f1": round(float(np.mean(bracs_fold_f1s)), 6),
                "bracs_val_fold_sd_f1": round(float(np.std(bracs_fold_f1s, ddof=1)), 6),
                "bracs_val_ens_per_class_recall": [round(float(x), 6) for x in ens_brm["per_class_recall"]],
                "bracs_val_ens_c2nm": int(ens_brm["cancer_to_nonmalignant"]),
                "bracs_val_ens_cm": confusion_matrix(y_bracs, ens_br.argmax(axis=1), labels=[0, 1, 2, 3]).tolist(),
            }
            probs_cache[mode][mname] = (bach_rep_probs, ens_b)
            bracs_cache[mode][mname] = ens_br
            sm = eval_modes[mode]["models"][mname]
            print(
                f"  [{mode:12s}] {mname:28s} | BACH 3repF1={sm['bach_3rep_mean_f1']:.4f}±{sm['bach_3rep_sd_f1']:.4f} "
                f"ensF1={sm['bach_ens_f1']:.4f} | BRACS ensF1={sm['bracs_val_ens_f1']:.4f} foldF1={sm['bracs_val_fold_mean_f1']:.4f} "
                f"PB_cm={sm['bracs_val_ens_cm'][0]}",
                flush=True,
            )

        # 配对检验
        pairs = [
            ("IN1k_D_Joint_A3", "IN1k_A_NoDistill_A3"),
            ("IN1k_D_Joint_A3", "IN1k_B_GlobalOnly_A3"),
            ("IN1k_D_Joint_A3", "IN1k_C_SpatialOnly_A3"),
            ("IN1k_D_Joint_A3", "IN1k_E_Joint_NoL2SP"),
            ("IN1k_B2_PartBOnly_Joint_A3", "IN1k_A_NoDistill_A3"),
            ("IN1k_D_Joint_A3", "IN1k_B2_PartBOnly_Joint_A3"),
            ("IN1k_B_GlobalOnly_A3", "IN1k_A_NoDistill_A3"),
            ("IN1k_C_SpatialOnly_A3", "IN1k_A_NoDistill_A3"),
        ]
        raw_ps = []
        for a, b in pairs:
            key = f"{a}_vs_{b}"
            pa_r = [p.argmax(axis=1) for p in probs_cache[mode][a][0]]
            pb_r = [p.argmax(axis=1) for p in probs_cache[mode][b][0]]
            pa_e = probs_cache[mode][a][1].argmax(axis=1)
            pb_e = probs_cache[mode][b][1].argmax(axis=1)
            bs3 = paired_cluster_bootstrap_f1(y_bach, pa_r, pb_r, g_bach, n_boot=n_boot, seed=0)
            bse = paired_cluster_bootstrap_f1(y_bach, [pa_e], [pb_e], g_bach, n_boot=n_boot, seed=0)
            bs_np14 = paired_cluster_bootstrap_f1(
                y_bach[no_p14_mask], [p[no_p14_mask] for p in pa_r], [p[no_p14_mask] for p in pb_r],
                [g for g, m in zip(g_bach, no_p14_mask) if m], n_boot=n_boot, seed=0
            )
            bs_k22 = paired_cluster_bootstrap_f1(
                y_bach[known_mask], [p[known_mask] for p in pa_r], [p[known_mask] for p in pb_r],
                [g for g, m in zip(g_bach, known_mask) if m], n_boot=n_boot, seed=0
            )
            bs_k21 = paired_cluster_bootstrap_f1(
                y_bach[known_no_p14_mask], [p[known_no_p14_mask] for p in pa_r], [p[known_no_p14_mask] for p in pb_r],
                [g for g, m in zip(g_bach, known_no_p14_mask) if m], n_boot=n_boot, seed=0
            )
            br_bs = paired_cluster_bootstrap_f1(
                y_bracs, [bracs_cache[mode][a].argmax(axis=1)], [bracs_cache[mode][b].argmax(axis=1)],
                g_bracs, n_boot=n_boot, seed=0
            )
            eval_modes[mode]["paired"][key] = {
                "bach_221cluster_3rep": bs3,
                "bach_221cluster_ens": bse,
                "bach_excl_p14_3rep": bs_np14,
                "bach_known22_3rep": bs_k22,
                "bach_known21_no_p14_3rep": bs_k21,
                "bach_mcnemar_ens320": exact_mcnemar_two_sided(y_bach, pa_e, pb_e),
                "bach_loco_221": loco_summary(y_bach, pa_r, pb_r, g_bach),
                "bracs_33wsi_ens": br_bs,
                "bracs_mcnemar_ens176": exact_mcnemar_two_sided(y_bracs, bracs_cache[mode][a].argmax(axis=1), bracs_cache[mode][b].argmax(axis=1)),
            }
            raw_ps.append((key, bs3["p_two_sided_plus1"]))
        eval_modes[mode]["holm_all8"] = holm_bonferroni(raw_ps)
        np.savez_compressed(
            open_unique_path(eval_dir / f"exp058_oof_probs_{mode}.npz"),
            y_bach=y_bach,
            y_bracs=y_bracs,
            **{f"bach_{m}": np.stack(probs_cache[mode][m][0], axis=0).astype(np.float32) for m in probs_cache[mode]},
            **{f"bracs_{m}": bracs_cache[mode][m].astype(np.float32) for m in bracs_cache[mode]},
        )

    # 3) BreakHis 冻结特征线性适配 + 50 轮少样本适配（A/B/C/D/B2 纯 ImageNet 血统闭环）
    print("[Eval 3/3] Evaluating BreakHis Task A (linear) & Task B (few-shot) on IN1k Stage-I backbones...", flush=True)
    bh_m = json.loads(Path(breakhis_manifest_path).read_text(encoding="utf-8"))
    primary_recs = bh_m["clean_primary"]
    folds = bh_m["folds_primary_5fold"]
    m_sha = bh_m["manifest_sha256"]
    y_bh = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    g_bh = [str(r["patient_id"]) for r in primary_recs]

    feat_map = {}
    for nm, cp in (
        ("IN1k_A_Init", ".scratch/exp053-breakhis-and-closing-20261223/transfer/gap_feats_Init_ImageNet_Fusion.pt"),
        ("IN1k_D_Joint", ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/gap_feats_Init_056C_Fusion_IN1k_050U.pt"),
    ):
        pk = torch.load(cp, map_location="cpu", weights_only=True)
        assert pk.get("manifest_sha256") == m_sha
        feat_map[nm] = pk["feats"].float().numpy()

    new_stage1_ckpts = [
        ("IN1k_B_GlobalOnly", root / "b1_in1k_ablation/pretrain_B_global_only/pretrain_best.pt"),
        ("IN1k_C_SpatialOnly", root / "b1_in1k_ablation/pretrain_C_spatial_only/pretrain_best.pt"),
        ("IN1k_B2_PartBOnly_Joint", root / "b2_partb_only/pretrain_partb_only_050u/pretrain_best.pt"),
    ]
    for nm, ck_p in new_stage1_ckpts:
        cache_p = eval_dir / f"gap_feats_{nm}.pt"
        ck_sha = file_sha256(ck_p)
        if cache_p.is_file():
            pk = torch.load(cache_p, map_location="cpu", weights_only=True)
            if pk.get("manifest_sha256") == m_sha and pk.get("ckpt_sha256") == ck_sha:
                feat_map[nm] = pk["feats"].float().numpy()
                continue
        X = extract_fusion_gap_features(str(ck_p), primary_recs, device=device, batch_size=64, workers=2)
        atomic_torch_save({"manifest_sha256": m_sha, "ckpt_sha256": ck_sha, "feats": torch.from_numpy(X)}, cache_p)
        feat_map[nm] = X

    # Task A: 5-fold 固定 C=0.01 线性适配 + 80 患者簇配对检验
    bh_task_a = {}
    oof_bh = {}
    for nm, X in feat_map.items():
        oof_p = np.zeros(len(primary_recs), dtype=np.float64)
        for f in folds:
            tr = np.array(f["train_indices"], dtype=np.int64)
            va = np.array(f["val_indices"], dtype=np.int64)
            sc = StandardScaler()
            clf = LogisticRegression(C=0.01, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
            clf.fit(sc.fit_transform(X[tr]), y_bh[tr])
            oof_p[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        oof_bh[nm] = oof_p
        ev = evaluate_breakhis_predictions(primary_recs, oof_p, threshold=0.5)
        cap4, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, oof_p, max_test_rois=4, rng_seed=42)
        bh_task_a[nm] = {
            "img_roc_auc": round(float(ev["image_level_all"]["roc_auc"]), 6),
            "pat_roc_auc": round(float(ev["patient_level_all"]["roc_auc"]), 6),
            "pat_roc_auc_test_cap4": round(cap4, 6),
            "pat_macro_f1": round(float(ev["patient_level_all"]["macro_f1"]), 6),
        }
        print(f"  [BreakHis Task A] {nm:26s} | IMG AUC={bh_task_a[nm]['img_roc_auc']:.4f} | PAT AUC={bh_task_a[nm]['pat_roc_auc']:.4f} (cap4={cap4:.4f})", flush=True)

    # 同时按患者均值聚合，输出图像级与患者级双口径 80-患者簇配对检验
    uniq_pids = sorted(set(g_bh))
    pid_to_idx = {pid: [i for i, g in enumerate(g_bh) if g == pid] for pid in uniq_pids}
    y_pat = np.array([int(y_bh[pid_to_idx[pid][0]]) for pid in uniq_pids], dtype=np.int64)
    oof_pat = {
        nm: np.array([float(np.mean(oof_bh[nm][pid_to_idx[pid]])) for pid in uniq_pids], dtype=np.float64)
        for nm in feat_map
    }
    bh_paired = {}
    for a, b in (
        ("IN1k_D_Joint", "IN1k_A_Init"),
        ("IN1k_D_Joint", "IN1k_B_GlobalOnly"),
        ("IN1k_D_Joint", "IN1k_C_SpatialOnly"),
        ("IN1k_B2_PartBOnly_Joint", "IN1k_A_Init"),
        ("IN1k_D_Joint", "IN1k_B2_PartBOnly_Joint"),
    ):
        bs_img = enrich_cluster_bs_with_plus1(
            paired_binary_cluster_bootstrap(y_bh, g_bh, oof_bh[b], oof_bh[a], n_boot=n_boot, seed=0)
        )
        bs_pat = enrich_cluster_bs_with_plus1(
            paired_binary_cluster_bootstrap(y_pat, uniq_pids, oof_pat[b], oof_pat[a], n_boot=n_boot, seed=0)
        )
        bh_paired[f"{a}_vs_{b}"] = {
            "image_level_patient_cluster_bs": bs_img,
            "patient_level_bs": bs_pat,
        }

    # Task B: 50 轮少样本（k=4, 8；max_4_rois_mag_strat）
    bh_task_b = {}
    for k in (4, 8):
        ep_aucs = {nm: [] for nm in feat_map}
        for ep in range(int(n_episodes)):
            oof_ep = {nm: np.zeros(len(primary_recs), dtype=np.float64) for nm in feat_map}
            for f in folds:
                rng = np.random.default_rng([0, int(k), int(ep), int(f["fold"]), 202])
                sup_idx, _ = sample_fewshot_support_indices(primary_recs, f["train_indices"], k, "max_4_rois_mag_strat", rng)
                va = np.array(f["val_indices"], dtype=np.int64)
                for nm, X in feat_map.items():
                    sc = StandardScaler()
                    clf = LogisticRegression(C=0.01, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
                    clf.fit(sc.fit_transform(X[sup_idx]), y_bh[sup_idx])
                    oof_ep[nm][va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
            for nm in feat_map:
                ev = evaluate_breakhis_predictions(primary_recs, oof_ep[nm], threshold=0.5)
                ep_aucs[nm].append(float(ev["patient_level_all"]["roc_auc"]))
        bh_task_b[f"k{k}_max4rois"] = {
            nm: {
                "mean": round(float(np.mean(v)), 6),
                "std": round(float(np.std(v, ddof=1)), 6),
                "median": round(float(np.median(v)), 6),
                "n_ge_090": int(np.sum(np.asarray(v) >= 0.90)),
            }
            for nm, v in ep_aucs.items()
        }

    report = {
        "schema": "exp058-combo1-in1k-ablation-and-nobracs-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "redline1_declaration": "严格零接触 bach_test_80 与 bracs_test_326；B2 阶段一严格 0 张 BRACS 图像。",
        "bach_bracs_15fold": eval_modes,
        "breakhis_stage1_frozen": {"task_a_fixed_c001": bh_task_a, "task_a_paired_bs": bh_paired, "task_b_fewshot": bh_task_b},
    }
    out_json = open_unique_path(eval_dir / "exp058_combo1_summary.json")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json} in {report['elapsed_sec']}s", flush=True)
    return report, out_json


# ---------------------------------------------------------------------------
# 组合 1 总调度器（先跑 B2，再跑 B1，最后全量自动只读评估，每步幂等支持断点续训）
# ---------------------------------------------------------------------------
def run_combo1_all(
    out_root=DEFAULT_OUT_ROOT,
    pool_manifest_path=DEFAULT_POOL_MANIFEST,
    spatial_feats_dir=DEFAULT_SPATIAL_FEATS,
    cv_manifest_path=DEFAULT_CV_MANIFEST,
    pretrain_epochs=30,
    ft_epochs=50,
    workers=2,
    device=None,
    forbid_c_drive=True,
):
    check_not_c_drive(out_root, forbid_c_drive=forbid_c_drive)
    ensure_g_drive_caches(forbid_c_drive=forbid_c_drive)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(out_root)
    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    stats_cache = Path(".scratch/exp050-spatial-pretrain-20261219/050u_unif/spatial_train_stats.pt")
    d_pre_ckpt = Path(DEFAULT_056C_PRETRAIN)
    if not d_pre_ckpt.is_file():
        raise FileNotFoundError(f"缺少已有 056-C D 组预蒸馏权重：{d_pre_ckpt}")

    def _run_cv_group(label, cv_dir, init_mode, init_from, lambda_sp, bb_wd, reps=(0, 1, 2)):
        cv_dir = Path(cv_dir)
        cv_dir.mkdir(parents=True, exist_ok=True)
        for rep_idx in reps:
            for f_idx in range(5):
                fold_d = cv_dir / f"rep{rep_idx}_fold{f_idx}"
                print(f"[CV {label}] rep={rep_idx} fold={f_idx} (lambda_sp={lambda_sp}, bb_wd={bb_wd})", flush=True)
                finetune_single_fold_052(
                    cv_manifest=cv_manifest,
                    repeat_idx=rep_idx,
                    fold_idx=f_idx,
                    fold_dir=fold_d,
                    arch="fusion",
                    init_mode=init_mode,
                    init_from=str(init_from) if init_from is not None else None,
                    lambda_sp=float(lambda_sp),
                    epochs=int(ft_epochs),
                    batch_size=16,
                    lr=2e-5,
                    min_lr=2e-6,
                    fc_lr=5e-4,
                    fc_min_lr=5e-5,
                    weight_decay=1e-4,
                    backbone_weight_decay=float(bb_wd),
                    input_size=384,
                    seed=0,
                    workers=int(workers),
                    device=device,
                    forbid_c_drive=forbid_c_drive,
                )
            summarize_repeat_oof(cv_manifest, rep_idx, cv_dir)

    # ===== PHASE 1: B2 (Zero-BRACS Part-B-Only, 15 folds) =====
    print("================ [PHASE 1/4] B2: Part-B-Only Zero-BRACS Stage I + 15-Fold A3 ================", flush=True)
    b2_pre = run_partb_only_pretrain(
        pool_manifest_path=pool_manifest_path,
        spatial_feats_dir=spatial_feats_dir,
        output_dir=str(root / "b2_partb_only/pretrain_partb_only_050u"),
        epochs=pretrain_epochs,
        workers=workers,
        device=device,
        forbid_c_drive=forbid_c_drive,
    )
    _run_cv_group(
        "B2_PartBOnly_A3", root / "b2_partb_only/cv_partb_only_a3",
        init_mode="ckpt", init_from=b2_pre["pretrain_best_path"], lambda_sp=0.2, bb_wd=0.0, reps=(0, 1, 2),
    )

    # ===== PHASE 2: B1 Stage I (B_GlobalOnly & C_SpatialOnly from ImageNet-1k) =====
    print("================ [PHASE 2/4] B1 Stage I: IN1k GlobalOnly (B) & SpatialOnly (C) ================", flush=True)
    b_pre = run_exp052_pretrain(
        pool_manifest_path=pool_manifest_path,
        spatial_feats_dir=spatial_feats_dir,
        output_dir=str(root / "b1_in1k_ablation/pretrain_B_global_only"),
        arch="fusion",
        distill_method="global_only",
        init_mode="imagenet",
        init_path=None,
        epochs=pretrain_epochs,
        warmup_epochs=3,
        batch_size=32,
        lr=2e-4,
        proj_lr=1e-3,
        weight_decay=1e-4,
        bracs_repeat=2,
        input_size=384,
        workers=workers,
        seed=0,
        device=device,
        forbid_c_drive=forbid_c_drive,
    )
    c_pre = run_exp052_pretrain(
        pool_manifest_path=pool_manifest_path,
        spatial_feats_dir=spatial_feats_dir,
        output_dir=str(root / "b1_in1k_ablation/pretrain_C_spatial_only"),
        arch="fusion",
        distill_method="spatial_only_fitnets",
        init_mode="imagenet",
        init_path=None,
        epochs=pretrain_epochs,
        warmup_epochs=3,
        batch_size=32,
        lr=2e-4,
        proj_lr=1e-3,
        weight_decay=1e-4,
        bracs_repeat=2,
        spatial_stats_cache=str(stats_cache) if stats_cache.is_file() else None,
        input_size=384,
        workers=workers,
        seed=0,
        device=device,
        forbid_c_drive=forbid_c_drive,
    )

    # ===== PHASE 3: B1 Stage II (A/B/C/D/E 15-Fold CV; D reuses 056-C rep0) =====
    print("================ [PHASE 3/4] B1 Stage II: IN1k 5-Group 15-Fold CV (A/B/C/D/E) ================", flush=True)
    _run_cv_group("A_NoDistill_A3", root / "b1_in1k_ablation/cv_A_nodistill_a3", init_mode="imagenet", init_from=None, lambda_sp=0.2, bb_wd=0.0, reps=(0, 1, 2))
    _run_cv_group("B_GlobalOnly_A3", root / "b1_in1k_ablation/cv_B_global_only_a3", init_mode="ckpt", init_from=b_pre["pretrain_best_path"], lambda_sp=0.2, bb_wd=0.0, reps=(0, 1, 2))
    _run_cv_group("C_SpatialOnly_A3", root / "b1_in1k_ablation/cv_C_spatial_only_a3", init_mode="ckpt", init_from=c_pre["pretrain_best_path"], lambda_sp=0.2, bb_wd=0.0, reps=(0, 1, 2))
    _run_cv_group("D_Joint_A3_rep12", root / "b1_in1k_ablation/cv_D_joint_a3", init_mode="ckpt", init_from=str(d_pre_ckpt), lambda_sp=0.2, bb_wd=0.0, reps=(1, 2))
    _run_cv_group("E_Joint_NoL2SP", root / "b1_in1k_ablation/cv_E_joint_nol2sp", init_mode="ckpt", init_from=str(d_pre_ckpt), lambda_sp=0.0, bb_wd=0.0, reps=(0, 1, 2))

    # ===== PHASE 4: Full Read-Only Evaluation =====
    print("================ [PHASE 4/4] Full Dual-Protocol Evaluation (last.pt + best.pt + BreakHis) ================", flush=True)
    evaluate_exp058_all(out_root=str(root), cv_manifest_path=cv_manifest_path, device=device, forbid_c_drive=forbid_c_drive)


def main():
    parser = argparse.ArgumentParser(description="Exp 058: Combo 1 (B2 Zero-BRACS + B1 IN1k 5-Group 15-Fold Ablation)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_all = sub.add_parser("run-all")
    p_all.add_argument("--pretrain-epochs", type=int, default=30)
    p_all.add_argument("--ft-epochs", type=int, default=50)
    p_all.add_argument("--workers", type=int, default=2)
    p_ev = sub.add_parser("eval-only")
    p_ev.add_argument("--n-boot", type=int, default=10000)
    p_ev.add_argument("--n-episodes", type=int, default=50)
    args = parser.parse_args()

    if args.cmd == "run-all":
        run_combo1_all(pretrain_epochs=args.pretrain_epochs, ft_epochs=args.ft_epochs, workers=args.workers)
    elif args.cmd == "eval-only":
        evaluate_exp058_all(n_boot=args.n_boot, n_episodes=args.n_episodes)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""实验 057：投稿前审稿意见全量只读核实与统计清账脚本（零重训）。

包含三个独立只读子命令，严格遵守红线 1（物理封锁 bach_test_80 与 bracs_test_326）与红线 3（独立新目录，不覆盖历史日志）：
1. `fixed-epoch-audit`:
   - 复用磁盘已保存的全部固定第 50 轮权重 `last.pt`（零外层验证集选模），在 BACH 320 折外与 BRACS val 176 上只读推理；
   - 首折执行 `best.pt` 与已存 `rep0_oof_probs.npz` 逐样本数值一致性核验（确保预处理 100% 一致）；
   - 并列输出 `best.pt` 与 `last.pt` 两套口径下的：表 1 全指标、表 2 精确 McNemar（自动生成无抄错）、221 簇 Bootstrap、
     LOCO（含逐簇去一翻转数）、22 名已知患者子集（及去 patient:14 后的 21 人子集）配对检验、完整 Holm 校正、
     3x2 交互 DiD、双判决规则（argmax 与 q_mal>=0.5）特异度/假阳性对账、以及表 3 跨架构 4x4 BRACS 混淆矩阵与 PB 错例分解；
   - 保存逐图明细 CSV（图像 ID、来源簇、重复号、折号、模型、权重轮次、真值、各类概率）。
2. `breakhis-alignment-audit`:
   - 复用已缓存的 BreakHis 80 患者（7,661 图）特征与权重，补齐 `056-C`（纯 ImageNet 起点联合蒸馏）的完整 50 轮少样本适配曲线；
   - 固定同一份 `051-A3`（fold 0 单模型，含 best.pt 与 last.pt）与 `056-C`（fold 0 及 5 折集成）权重，在同一批测试患者上严格对比
     原分类头直接迁移 vs 少样本线性头（8 人 32 图）vs 完整训练折线性头；
   - 保存每次抽样的患者与 ROI 清单、报告 50 次抽样 AUC 分布及 >=0.90 次数，并补充“测试端限制每患者 ROI 数（<=4 张 / 1 张）”敏感性分析。
3. `cpu-e2e-benchmark`:
   - 在 24 线程与 4 线程 CPU 上实测纯前向延迟与真实磁盘读图端到端延迟（含 TIFF/PNG 解码 + 384 缩放归一化 + 前向推理）、
     进程峰值内存（RSS MiB），以及 4 线程 CPU 上提取 32 ROI 特征 + 拟合少样本逻辑回归头的完整耗时。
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
import platform
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

import train
from cv_grouped_splits import compute_oof_metrics
from eval_051_bracs_val_and_15fold import (
    _fast_macro_f1_4cls,
    enumerate_bracs_val_only,
    open_unique_path,
    preload_bracs_val_tensors,
)
from exp052_backbones_and_distill import build_arch_model, ensure_g_drive_caches
from exp053_breakhis_external_and_closing import (
    BreakHisImageDataset,
    eval_transform_384,
    evaluate_breakhis_predictions,
    merge_bach4_to_malignant_prob,
)
from exp056_breakhis_calib_and_fusion_in1k import (
    finite_sample_p_two_sided,
    sample_fewshot_support_indices,
)
from extract_spatial_teacher_features import check_not_c_drive
from image_preprocessing import resize_transform
from model import SqueezeNetSEMautoMobileViT

CLASS_NAMES_4 = ["Benign", "InSitu", "Invasive", "Normal"]
BRACS_CLASS_NAMES_4 = ["1_PB", "5_DCIS", "6_IC", "0_N"]

FUSION_15FOLD_SPECS = [
    ("NoDistill_R", ".scratch/cv-5x3-20261214/baseline_r", (0, 1, 2)),
    ("NoDistill_RA3_055", ".scratch/cv-5x3-20261214/baseline_r_a3_055", (0, 1, 2)),
    ("GlobalOnly_047", ".scratch/cv-5x3-20261214/distill_stage_b_047", (0, 1, 2)),
    ("Spatial_050U", ".scratch/cv-5x3-20261214/distill_050u", (0, 1, 2)),
    ("LogitsKD", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/logits_kd", (0, 1, 2)),
    ("GlobalOnly_047A3", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/global_only_047_a3", (0, 1, 2)),
    ("RKD", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/rkd", (0, 1, 2)),
    ("FitNets_Spatial", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/fitnets_spatial", (0, 1, 2)),
    ("054B_sp0", ".scratch/cv-5x3-20261214/distill_054b_sp0_fclr", (0, 1, 2)),
    ("Ours_051A3", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr", (0, 1, 2)),
]

CROSS_BACKBONE_SPECS = [
    ("MobileViT_XXS_Base", "mobilevit_xxs", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilevit_xxs_base"),
    ("MobileViT_XXS_Ours", "mobilevit_xxs", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilevit_xxs_ours"),
    ("ShuffleNetV2_Base", "shufflenet_v2_x1_0", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/shufflenet_v2_x1_0_base"),
    ("ShuffleNetV2_Ours", "shufflenet_v2_x1_0", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/shufflenet_v2_x1_0_ours"),
    ("MobileNetV3S_Base", "mobilenet_v3_small", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilenet_v3_small_base"),
    ("MobileNetV3S_Ours", "mobilenet_v3_small", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilenet_v3_small_ours"),
    ("Fusion_IN1k_Base", "fusion", ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/cv_fusion_in1k_base"),
    ("Fusion_IN1k_Ours", "fusion", ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/cv_fusion_in1k_ours"),
    ("ConvNeXt_Tiny_Base", "convnext_tiny", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/convnext_tiny_base"),
    ("ConvNeXt_Tiny_Ours", "convnext_tiny", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/convnext_tiny_ours"),
]

TABLE2_PAIRS = [
    ("Ours_051A3", "NoDistill_R"),
    ("Ours_051A3", "NoDistill_RA3_055"),
    ("Ours_051A3", "GlobalOnly_047"),
    ("Ours_051A3", "GlobalOnly_047A3"),
    ("Ours_051A3", "Spatial_050U"),
    ("Ours_051A3", "FitNets_Spatial"),
    ("Ours_051A3", "RKD"),
    ("Ours_051A3", "LogitsKD"),
    ("054B_sp0", "Spatial_050U"),
    ("Ours_051A3", "054B_sp0"),
]


# ---------------------------------------------------------------------------
# 统计基础函数（严格配对、可单测验证）
# ---------------------------------------------------------------------------
def exact_mcnemar_two_sided(y_true, pred_a, pred_b):
    """基于二项分布的精确双侧 McNemar 检验：b = A对B错，c = A错B对。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    ca = np.asarray(pred_a, dtype=np.int64) == y_true
    cb = np.asarray(pred_b, dtype=np.int64) == y_true
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {
        "n": int(len(y_true)),
        "n_both_correct": int(np.sum(ca & cb)),
        "n_both_wrong": int(np.sum(~ca & ~cb)),
        "b_a_only_correct": b,
        "c_b_only_correct": c,
        "net_a_minus_b": b - c,
        "p_two_sided": round(float(p), 6),
    }


def paired_cluster_bootstrap_f1(y_true, preds_a_reps, preds_b_reps, group_ids, n_boot=10000, seed=0):
    """按来源簇同步有放回重采样，计算 (A - B) 跨重复均值宏 F1 差值、95% CI 与有限样本双侧 p 值。

    preds_a_reps / preds_b_reps: list of 1D int arrays, each of shape (N,).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    pa_list = [np.asarray(p, dtype=np.int64) for p in preds_a_reps]
    pb_list = [np.asarray(p, dtype=np.int64) for p in preds_b_reps]
    n_rep = len(pa_list)
    assert n_rep == len(pb_list) and n_rep >= 1

    group_to_idx = defaultdict(list)
    for i, g in enumerate(group_ids):
        group_to_idx[str(g)].append(i)
    clusters = [np.asarray(group_to_idx[g], dtype=np.int64) for g in sorted(group_to_idx.keys())]
    n_clusters = len(clusters)

    f1_a = float(np.mean([_fast_macro_f1_4cls(y_true, pa) for pa in pa_list]))
    f1_b = float(np.mean([_fast_macro_f1_4cls(y_true, pb) for pb in pb_list]))
    point_diff = f1_a - f1_b

    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([clusters[c] for c in drawn])
        yb = y_true[idx]
        fa = sum(_fast_macro_f1_4cls(yb, pa[idx]) for pa in pa_list) / n_rep
        fb = sum(_fast_macro_f1_4cls(yb, pb[idx]) for pb in pb_list) / n_rep
        diffs[bi] = fa - fb

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    k_le = int(np.sum(diffs <= 0.0))
    k_ge = int(np.sum(diffs >= 0.0))
    p_raw = min(1.0, 2.0 * min(k_le, k_ge) / float(n_boot))
    p_plus1 = min(1.0, 2.0 * (min(k_le, k_ge) + 1) / float(int(n_boot) + 1))
    return {
        "n_samples": int(len(y_true)),
        "n_clusters": int(n_clusters),
        "n_repeats": int(n_rep),
        "n_boot": int(n_boot),
        "f1_a": round(f1_a, 6),
        "f1_b": round(f1_b, 6),
        "point_diff_a_minus_b": round(point_diff, 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "p_two_sided_raw": round(float(p_raw), 6),
        "p_two_sided_plus1": round(float(p_plus1), 6),
    }


def paired_cluster_bootstrap_did(y_true, a1_reps, a0_reps, b1_reps, b0_reps, group_ids, n_boot=10000, seed=0):
    """计算 2x2 差中差 DiD = (F1(a1) - F1(a0)) - (F1(b1) - F1(b0)) 的簇级 Bootstrap CI 与双侧 p 值。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    a1 = [np.asarray(p, dtype=np.int64) for p in a1_reps]
    a0 = [np.asarray(p, dtype=np.int64) for p in a0_reps]
    b1 = [np.asarray(p, dtype=np.int64) for p in b1_reps]
    b0 = [np.asarray(p, dtype=np.int64) for p in b0_reps]
    n_rep = len(a1)

    group_to_idx = defaultdict(list)
    for i, g in enumerate(group_ids):
        group_to_idx[str(g)].append(i)
    clusters = [np.asarray(group_to_idx[g], dtype=np.int64) for g in sorted(group_to_idx.keys())]
    n_clusters = len(clusters)

    def _mean_f1(y, plist):
        return sum(_fast_macro_f1_4cls(y, p) for p in plist) / n_rep

    diff_a = _mean_f1(y_true, a1) - _mean_f1(y_true, a0)
    diff_b = _mean_f1(y_true, b1) - _mean_f1(y_true, b0)
    point_did = diff_a - diff_b

    rng = np.random.default_rng(int(seed))
    dids = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([clusters[c] for c in drawn])
        yb = y_true[idx]
        da = sum(_fast_macro_f1_4cls(yb, p[idx]) for p in a1) / n_rep - sum(_fast_macro_f1_4cls(yb, p[idx]) for p in a0) / n_rep
        db = sum(_fast_macro_f1_4cls(yb, p[idx]) for p in b1) / n_rep - sum(_fast_macro_f1_4cls(yb, p[idx]) for p in b0) / n_rep
        dids[bi] = da - db

    lo, hi = np.percentile(dids, [2.5, 97.5])
    k_le = int(np.sum(dids <= 0.0))
    k_ge = int(np.sum(dids >= 0.0))
    p_plus1 = min(1.0, 2.0 * (min(k_le, k_ge) + 1) / float(int(n_boot) + 1))
    return {
        "diff_a": round(float(diff_a), 6),
        "diff_b": round(float(diff_b), 6),
        "did": round(float(point_did), 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "p_two_sided_plus1": round(float(p_plus1), 6),
    }


def holm_bonferroni(named_pvals):
    """按 Holm-Bonferroni 顺序校正一组 (name, p_raw)。"""
    m = len(named_pvals)
    order = sorted(range(m), key=lambda i: float(named_pvals[i][1]))
    out = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        name, p_raw = named_pvals[idx]
        rem = m - rank
        p_adj = min(1.0, max(running_max, float(p_raw) * rem))
        running_max = p_adj
        out[idx] = {
            "name": name,
            "p_raw": round(float(p_raw), 6),
            "remaining": int(rem),
            "p_holm": round(float(p_adj), 6),
        }
    return [out[i] for i in order]


def compute_binary_decision_rules(y_true_4cls, probs_reps):
    """同时按四分类 argmax 与恶性总概率 q_mal>=0.5 两种口径计算灵敏度、特异度、FN/FP 及 Brier，杜绝口径混用。"""
    y_true_4cls = np.asarray(y_true_4cls, dtype=np.int64)
    y_mal = ((y_true_4cls == 1) | (y_true_4cls == 2)).astype(np.int64)
    out = {"argmax": [], "q_mal_05": [], "mal_roc_auc": [], "brier_bin": []}
    for probs in probs_reps:
        probs = np.asarray(probs, dtype=np.float64)
        pred4 = probs.argmax(axis=1)
        pred_mal_argmax = ((pred4 == 1) | (pred4 == 2)).astype(np.int64)
        q_mal = probs[:, 1] + probs[:, 2]
        pred_mal_q05 = (q_mal >= 0.5).astype(np.int64)
        out["mal_roc_auc"].append(float(roc_auc_score(y_mal, q_mal)))
        out["brier_bin"].append(float(np.mean((q_mal - y_mal) ** 2)))
        for key, pm in (("argmax", pred_mal_argmax), ("q_mal_05", pred_mal_q05)):
            tp = int(np.sum((y_mal == 1) & (pm == 1)))
            fn = int(np.sum((y_mal == 1) & (pm == 0)))
            tn = int(np.sum((y_mal == 0) & (pm == 0)))
            fp = int(np.sum((y_mal == 0) & (pm == 1)))
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            out[key].append({"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sens": sens, "spec": spec})

    def _agg(lst):
        return {
            "mean_fn": round(float(np.mean([x["fn"] for x in lst])), 4),
            "mean_fp": round(float(np.mean([x["fp"] for x in lst])), 4),
            "mean_sens": round(float(np.mean([x["sens"] for x in lst])), 6),
            "mean_spec": round(float(np.mean([x["spec"] for x in lst])), 6),
            "per_rep": lst,
        }

    return {
        "argmax": _agg(out["argmax"]),
        "q_mal_05": _agg(out["q_mal_05"]),
        "mean_mal_roc_auc": round(float(np.mean(out["mal_roc_auc"])), 6),
        "mean_brier_bin": round(float(np.mean(out["brier_bin"])), 6),
    }


def loco_summary(y_true, preds_a_reps, preds_b_reps, group_ids):
    """逐簇剔除（LOCO）敏感性：统计所有簇剔除后的符号翻转数、最小差值及去最大簇结果。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    n_rep = len(preds_a_reps)
    full_diff = float(np.mean([_fast_macro_f1_4cls(y_true, a) - _fast_macro_f1_4cls(y_true, b)
                               for a, b in zip(preds_a_reps, preds_b_reps)]))
    g_arr = np.asarray([str(g) for g in group_ids])
    uniq = sorted(set(g_arr.tolist()))
    sign_flips = 0
    min_item = None
    p14_diff = None
    for g in uniq:
        mask = g_arr != g
        d = float(np.mean([_fast_macro_f1_4cls(y_true[mask], a[mask]) - _fast_macro_f1_4cls(y_true[mask], b[mask])
                           for a, b in zip(preds_a_reps, preds_b_reps)]))
        if (full_diff > 0 and d <= 0) or (full_diff < 0 and d >= 0):
            sign_flips += 1
        if min_item is None or d < min_item["diff"]:
            min_item = {"excluded_group": g, "group_size": int(np.sum(~mask)), "diff": round(d, 6)}
        if g == "patient:14":
            p14_diff = round(d, 6)
    return {
        "full_diff": round(full_diff, 6),
        "n_clusters": len(uniq),
        "n_sign_flips": int(sign_flips),
        "min_after_excl": min_item,
        "excl_patient14_diff": p14_diff,
    }


# ---------------------------------------------------------------------------
# 模型加载与张量预加载（复现原管线 100% 预处理）
# ---------------------------------------------------------------------------
def build_eval_transform(input_size=384):
    return transforms.Compose([
        resize_transform(int(input_size), "stretch"),
        transforms.ToTensor(),
        transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
    ])


def _resolve_bach_image_path(data_dir, rel_file):
    d = Path(data_dir)
    for cand in (d / rel_file, d / "Photos" / rel_file):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"无法定位 BACH 图像：{rel_file} (data_dir={data_dir})")


def preload_bach_pool_tensors(cv_manifest, input_size=384):
    """一次性预加载 320 张 BACH 开发池图像至 CPU 张量（物理不接触 test_sealed 80 张）。"""
    data_dir = Path(cv_manifest["data_dir"])
    tf = build_eval_transform(input_size)
    xs, ys = [], []
    for rec in cv_manifest["pool"]:
        p = _resolve_bach_image_path(data_dir, rec["file"])
        with Image.open(p) as im:
            xs.append(tf(im.convert("RGB")))
        ys.append(int(rec["label"]))
    return torch.stack(xs, dim=0), np.array(ys, dtype=np.int64)


def load_model_from_checkpoint(ckpt_path, arch="fusion", device="cuda"):
    """加载 best.pt 或 last.pt（strict=True）用于只读推理。"""
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    epoch_val = int(obj["epoch"]) if isinstance(obj, dict) and "epoch" in obj else -1
    if arch == "fusion":
        model = SqueezeNetSEMautoMobileViT(
            num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
            pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
        )
    else:
        model = build_arch_model(arch, num_classes=4, pretrained=False)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, epoch_val


@torch.inference_mode()
def infer_tensor_batch(model, x_tensor, device="cuda", batch_size=32):
    ds = TensorDataset(x_tensor)
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=0)
    outs = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        outs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# 子命令 1：固定第 50 轮 last.pt 全套 BACH + BRACS 只读审计
# ---------------------------------------------------------------------------
def run_fixed_epoch_audit(
    cv_manifest_path=".scratch/cv-5x3-20261214/cv_manifest.json",
    bracs_dir="BRACS_pre2048",
    output_dir=".scratch/exp057-review-audit-20261228/fixed_epoch_audit",
    n_boot=10000,
    batch_size=32,
    device=None,
    forbid_c_drive=True,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    pool = cv_manifest["pool"]
    y_bach = np.array([int(r["label"]) for r in pool], dtype=np.int64)
    g_bach = [str(r["group_id"]) for r in pool]
    known_mask = np.array([r["patient_id"] is not None for r in pool], dtype=bool)
    known_no_p14_mask = np.array(
        [r["patient_id"] is not None and str(r["patient_id"]) != "14" for r in pool], dtype=bool
    )
    no_p14_mask = np.array([str(r["group_id"]) != "patient:14" for r in pool], dtype=bool)

    print("[1/5] Preloading BACH 320 dev pool & BRACS val 176 tensors...", flush=True)
    bach_x, y_bach_check = preload_bach_pool_tensors(cv_manifest, input_size=384)
    assert np.array_equal(y_bach, y_bach_check)
    val_items = enumerate_bracs_val_only(bracs_dir, split_name="val", expected_count=176)
    bracs_x, y_bracs = preload_bracs_val_tensors(val_items, input_size=384)
    g_bracs = [str(it["wsi_id"]) for it in val_items]

    # 1-fold best.pt 一致性核验（保证我们推理与原始 rep0_oof_probs.npz 逐样本等价）
    print("[2/5] Running best.pt 1-fold parity check against stored rep0_oof_probs.npz...", flush=True)
    ref_root = Path(".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr")
    ref_npz = np.load(ref_root / "rep0_oof_probs.npz")
    va0 = np.array(cv_manifest["repeats"][0]["folds"][0]["val_indices"], dtype=np.int64)
    m_check, ep_check = load_model_from_checkpoint(ref_root / "rep0_fold0" / "best.pt", arch="fusion", device=device)
    p_check = infer_tensor_batch(m_check, bach_x[va0], device=device, batch_size=batch_size)
    max_abs_diff = float(np.max(np.abs(p_check - ref_npz["probs"][va0])))
    del m_check
    print(f"  Parity check Ours_051A3 rep0_fold0 best.pt (ep={ep_check}): max_abs_diff={max_abs_diff:.6e}", flush=True)
    if max_abs_diff > 1e-3:
        raise RuntimeError(f"预处理不一致！max_abs_diff={max_abs_diff}")

    # 辅助：推理单个模型目录在指定 ckpt_name ('last.pt' 或 'best.pt') 下的 BACH OOF + BRACS val
    def _eval_dir(model_name, arch, exp_dir, repeats, ckpt_name):
        exp_path = Path(exp_dir)
        bach_rep_probs = []
        bach_fold_f1s = []
        bracs_fold_probs = []
        bracs_fold_f1s = []
        fold_epochs = []
        records = []

        for r in repeats:
            oof_p = np.zeros((len(pool), 4), dtype=np.float64)
            folds = cv_manifest["repeats"][int(r)]["folds"]
            for f in folds:
                f_idx = int(f["fold"])
                va = np.array(f["val_indices"], dtype=np.int64)
                ckpt_p = exp_path / f"rep{r}_fold{f_idx}" / ckpt_name
                if not ckpt_p.is_file():
                    raise FileNotFoundError(f"缺少权重：{ckpt_p}")
                model, ep = load_model_from_checkpoint(ckpt_p, arch=arch, device=device)
                fold_epochs.append(int(ep))
                pb = infer_tensor_batch(model, bach_x[va], device=device, batch_size=batch_size)
                oof_p[va] = pb
                fm = compute_oof_metrics(y_bach[va], pb)
                bach_fold_f1s.append(float(fm["macro_f1"]))
                for local_i, global_i in enumerate(va.tolist()):
                    pr = pb[local_i]
                    records.append({
                        "image_id": pool[global_i]["source_id"],
                        "group_id": g_bach[global_i],
                        "is_known_patient": int(known_mask[global_i]),
                        "repeat": int(r),
                        "fold": int(f_idx),
                        "model": model_name,
                        "ckpt_type": ckpt_name.replace(".pt", ""),
                        "ckpt_epoch": int(ep),
                        "y_true": int(y_bach[global_i]),
                        "y_pred": int(np.argmax(pr)),
                        "p0": round(float(pr[0]), 6),
                        "p1": round(float(pr[1]), 6),
                        "p2": round(float(pr[2]), 6),
                        "p3": round(float(pr[3]), 6),
                    })
                pbr = infer_tensor_batch(model, bracs_x, device=device, batch_size=batch_size)
                bracs_fold_probs.append(pbr)
                bracs_fold_f1s.append(float(compute_oof_metrics(y_bracs, pbr)["macro_f1"]))
                del model
            bach_rep_probs.append(oof_p)

        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        rep_metrics = [compute_oof_metrics(y_bach, p) for p in bach_rep_probs]
        ens_bach_p = np.mean(np.stack(bach_rep_probs, axis=0), axis=0)
        ens_bach_m = compute_oof_metrics(y_bach, ens_bach_p)
        ens_bracs_p = np.mean(np.stack(bracs_fold_probs, axis=0), axis=0)
        ens_bracs_m = compute_oof_metrics(y_bracs, ens_bracs_p)
        bracs_cm = confusion_matrix(y_bracs, ens_bracs_p.argmax(axis=1), labels=[0, 1, 2, 3]).tolist()
        bach_ens_cm = confusion_matrix(y_bach, ens_bach_p.argmax(axis=1), labels=[0, 1, 2, 3]).tolist()

        rep_f1s = [float(m["macro_f1"]) for m in rep_metrics]
        rep_aucs = [float(m["macro_auc"]) for m in rep_metrics]
        rep_ben = [float(m["per_class_recall"][0]) for m in rep_metrics]
        rep_c2b = [int(m["cancer_to_benign"]) for m in rep_metrics]
        rep_c2nm = [int(m["cancer_to_nonmalignant"]) for m in rep_metrics]
        ddof_r = 1 if len(rep_f1s) > 1 else 0
        ddof_f = 1 if len(bach_fold_f1s) > 1 else 0

        summary = {
            "arch": arch,
            "ckpt_name": ckpt_name,
            "n_folds": len(bach_fold_f1s),
            "epochs_min_med_max": [int(min(fold_epochs)), float(np.median(fold_epochs)), int(max(fold_epochs))],
            "bach_3rep_mean_f1": round(float(np.mean(rep_f1s)), 6),
            "bach_3rep_sd_f1": round(float(np.std(rep_f1s, ddof=ddof_r)), 6),
            "bach_fold_mean_f1": round(float(np.mean(bach_fold_f1s)), 6),
            "bach_fold_sd_f1": round(float(np.std(bach_fold_f1s, ddof=ddof_f)), 6),
            "bach_ens_f1": round(float(ens_bach_m["macro_f1"]), 6),
            "bach_ens_acc": round(float(ens_bach_m["acc"]), 6),
            "bach_3rep_mean_auc": round(float(np.mean(rep_aucs)), 6),
            "bach_ens_auc": round(float(ens_bach_m["macro_auc"]), 6),
            "bach_mean_benign_rec": round(float(np.mean(rep_ben)), 6),
            "bach_mean_c2b": round(float(np.mean(rep_c2b)), 4),
            "bach_mean_c2nm": round(float(np.mean(rep_c2nm)), 4),
            "bach_ens_cm": bach_ens_cm,
            "bach_decision_rules": compute_binary_decision_rules(y_bach, bach_rep_probs),
            "bracs_val_ens_f1": round(float(ens_bracs_m["macro_f1"]), 6),
            "bracs_val_ens_auc": round(float(ens_bracs_m["macro_auc"]), 6),
            "bracs_val_ens_acc": round(float(ens_bracs_m["acc"]), 6),
            "bracs_val_fold_mean_f1": round(float(np.mean(bracs_fold_f1s)), 6),
            "bracs_val_fold_sd_f1": round(float(np.std(bracs_fold_f1s, ddof=ddof_f)), 6),
            "bracs_val_ens_per_class_recall": [round(float(x), 6) for x in ens_bracs_m["per_class_recall"]],
            "bracs_val_ens_c2b": int(ens_bracs_m["cancer_to_benign"]),
            "bracs_val_ens_c2nm": int(ens_bracs_m["cancer_to_nonmalignant"]),
            "bracs_val_ens_cm": bracs_cm,
        }
        return summary, bach_rep_probs, ens_bach_p, ens_bracs_p, bracs_fold_probs, records

    # 3) 跑 10 个 15 折 Fusion 模型（last.pt 与 best.pt 并列；best.pt 从已存 npz + best.pt 读 BRACS val）
    print("[3/5] Running fixed Epoch 50 (last.pt) & best.pt audit across 10 15-fold Fusion models...", flush=True)
    results_by_mode = {"last_ep50": {"models": {}, "paired": {}}, "best_val_auc": {"models": {}, "paired": {}}}
    probs_cache = {"last_ep50": {}, "best_val_auc": {}}
    bracs_probs_cache = {"last_ep50": {}, "best_val_auc": {}}
    all_records = {"last_ep50": [], "best_val_auc": []}

    for mode, ckpt_name in (("last_ep50", "last.pt"), ("best_val_auc", "best.pt")):
        for mname, mdir, reps in FUSION_15FOLD_SPECS:
            s, b_reps, b_ens, br_ens, br_folds, recs = _eval_dir(mname, "fusion", mdir, reps, ckpt_name)
            results_by_mode[mode]["models"][mname] = s
            probs_cache[mode][mname] = (b_reps, b_ens)
            bracs_probs_cache[mode][mname] = (br_ens, br_folds)
            all_records[mode].extend(recs)
            print(
                f"  [{mode:12s}] {mname:18s} | BACH 3repF1={s['bach_3rep_mean_f1']:.4f} foldF1={s['bach_fold_mean_f1']:.4f} "
                f"ensF1={s['bach_ens_f1']:.4f} | BRACS ensF1={s['bracs_val_ens_f1']:.4f} foldF1={s['bracs_val_fold_mean_f1']:.4f} "
                f"PBrec={s['bracs_val_ens_per_class_recall'][0]:.3f}",
                flush=True,
            )

    # 4) 计算两套口径下的全套统计检验（表 2 10 对、已知患者 22 人子集、去 p14 21 人子集、LOCO、Holm、3x2 DiD、BRACS 33-WSI 检验）
    print("[4/5] Computing paired cluster bootstrap, exact McNemar, known-patient, LOCO, Holm & 3x2 DiD...", flush=True)
    for mode in ("last_ep50", "best_val_auc"):
        pc = probs_cache[mode]
        brc = bracs_probs_cache[mode]
        paired_out = {}
        raw_p_list = []
        ens_p_list = []
        for a, b in TABLE2_PAIRS:
            key = f"{a}_vs_{b}"
            pa_reps = [p.argmax(axis=1) for p in pc[a][0]]
            pb_reps = [p.argmax(axis=1) for p in pc[b][0]]
            pa_ens = pc[a][1].argmax(axis=1)
            pb_ens = pc[b][1].argmax(axis=1)

            bs_3rep = paired_cluster_bootstrap_f1(y_bach, pa_reps, pb_reps, g_bach, n_boot=n_boot, seed=0)
            bs_ens = paired_cluster_bootstrap_f1(y_bach, [pa_ens], [pb_ens], g_bach, n_boot=n_boot, seed=0)
            bs_no_p14 = paired_cluster_bootstrap_f1(
                y_bach[no_p14_mask],
                [p[no_p14_mask] for p in pa_reps],
                [p[no_p14_mask] for p in pb_reps],
                [g for g, m in zip(g_bach, no_p14_mask) if m],
                n_boot=n_boot,
                seed=0,
            )
            bs_known22 = paired_cluster_bootstrap_f1(
                y_bach[known_mask],
                [p[known_mask] for p in pa_reps],
                [p[known_mask] for p in pb_reps],
                [g for g, m in zip(g_bach, known_mask) if m],
                n_boot=n_boot,
                seed=0,
            )
            bs_known21 = paired_cluster_bootstrap_f1(
                y_bach[known_no_p14_mask],
                [p[known_no_p14_mask] for p in pa_reps],
                [p[known_no_p14_mask] for p in pb_reps],
                [g for g, m in zip(g_bach, known_no_p14_mask) if m],
                n_boot=n_boot,
                seed=0,
            )
            mcn = exact_mcnemar_two_sided(y_bach, pa_ens, pb_ens)
            loco = loco_summary(y_bach, pa_reps, pb_reps, g_bach)
            bracs_bs = paired_cluster_bootstrap_f1(
                y_bracs, [brc[a][0].argmax(axis=1)], [brc[b][0].argmax(axis=1)], g_bracs, n_boot=n_boot, seed=0
            )
            bracs_mcn = exact_mcnemar_two_sided(y_bracs, brc[a][0].argmax(axis=1), brc[b][0].argmax(axis=1))

            paired_out[key] = {
                "bach_221cluster_3rep": bs_3rep,
                "bach_221cluster_ens": bs_ens,
                "bach_excl_p14_3rep": bs_no_p14,
                "bach_known22_3rep": bs_known22,
                "bach_known21_no_p14_3rep": bs_known21,
                "bach_mcnemar_ens320": mcn,
                "bach_loco_221": loco,
                "bracs_33wsi_ens": bracs_bs,
                "bracs_mcnemar_ens176": bracs_mcn,
            }
            raw_p_list.append((key, bs_3rep["p_two_sided_plus1"]))
            ens_p_list.append((key, bs_ens["p_two_sided_plus1"]))

        # 3x2 DiD 交互检验
        did_vs_r = paired_cluster_bootstrap_did(
            y_bach,
            [p.argmax(axis=1) for p in pc["Ours_051A3"][0]],
            [p.argmax(axis=1) for p in pc["Spatial_050U"][0]],
            [p.argmax(axis=1) for p in pc["NoDistill_RA3_055"][0]],
            [p.argmax(axis=1) for p in pc["NoDistill_R"][0]],
            g_bach, n_boot=n_boot, seed=0,
        )
        did_vs_047 = paired_cluster_bootstrap_did(
            y_bach,
            [p.argmax(axis=1) for p in pc["Ours_051A3"][0]],
            [p.argmax(axis=1) for p in pc["Spatial_050U"][0]],
            [p.argmax(axis=1) for p in pc["GlobalOnly_047A3"][0]],
            [p.argmax(axis=1) for p in pc["GlobalOnly_047"][0]],
            g_bach, n_boot=n_boot, seed=0,
        )
        # 2-comparison primary family Holm + full-10 Holm
        prim2_keys = ["Ours_051A3_vs_GlobalOnly_047A3", "Ours_051A3_vs_FitNets_Spatial"]
        holm_prim2_3rep = holm_bonferroni([(k, paired_out[k]["bach_221cluster_3rep"]["p_two_sided_plus1"]) for k in prim2_keys])
        holm_full10_3rep = holm_bonferroni(raw_p_list)
        holm_full10_ens = holm_bonferroni(ens_p_list)

        results_by_mode[mode]["paired"] = paired_out
        results_by_mode[mode]["did_3x2"] = {
            "Spatial_vs_NoDistill_A3_minus_Orig": did_vs_r,
            "Spatial_vs_GlobalOnly_A3_minus_Orig": did_vs_047,
        }
        results_by_mode[mode]["holm"] = {
            "primary2_3rep": holm_prim2_3rep,
            "full10_3rep": holm_full10_3rep,
            "full10_ens": holm_full10_ens,
        }

    # 5) 跑 5 种 ImageNet-1k 架构对照（rep0 5 折，last.pt 与 best.pt 并列，含完整 BRACS 4x4 混淆矩阵）
    print("[5/5] Running fixed Epoch 50 (last.pt) & best.pt audit across 5 ImageNet-1k architectures (rep0)...", flush=True)
    cross_out = {"last_ep50": {"models": {}, "paired": {}}, "best_val_auc": {"models": {}, "paired": {}}}
    for mode, ckpt_name in (("last_ep50", "last.pt"), ("best_val_auc", "best.pt")):
        c_probs = {}
        c_bracs = {}
        for mname, arch, mdir in CROSS_BACKBONE_SPECS:
            s, b_reps, b_ens, br_ens, br_folds, recs = _eval_dir(mname, arch, mdir, (0,), ckpt_name)
            cross_out[mode]["models"][mname] = s
            c_probs[mname] = b_reps[0].argmax(axis=1)
            c_bracs[mname] = br_ens.argmax(axis=1)
            print(
                f"  [{mode:12s}] {mname:20s} | BACH rep0 F1={s['bach_3rep_mean_f1']:.4f} | "
                f"BRACS ensF1={s['bracs_val_ens_f1']:.4f} PB_cm={s['bracs_val_ens_cm'][0]}",
                flush=True,
            )
        # 5 组 Ours vs Base 配对检验 + Holm + Fusion_028_051A3_rep0 vs Fusion_IN1k_Ours
        bach_ps, bracs_ps = [], []
        for base_prefix in ("MobileViT_XXS", "ShuffleNetV2", "MobileNetV3S", "Fusion_IN1k", "ConvNeXt_Tiny"):
            k = f"{base_prefix}_Ours_vs_Base"
            b_bs = paired_cluster_bootstrap_f1(
                y_bach, [c_probs[f"{base_prefix}_Ours"]], [c_probs[f"{base_prefix}_Base"]], g_bach, n_boot=n_boot, seed=0
            )
            br_bs = paired_cluster_bootstrap_f1(
                y_bracs, [c_bracs[f"{base_prefix}_Ours"]], [c_bracs[f"{base_prefix}_Base"]], g_bracs, n_boot=n_boot, seed=0
            )
            cross_out[mode]["paired"][k] = {"bach_221cluster": b_bs, "bracs_33wsi": br_bs}
            bach_ps.append((k, b_bs["p_two_sided_plus1"]))
            bracs_ps.append((k, br_bs["p_two_sided_plus1"]))
        # 051-A3 rep0 vs Fusion_IN1k_Ours rep0
        a3_rep0_pred = probs_cache[mode]["Ours_051A3"][0][0].argmax(axis=1)
        a3_rep0_bracs = np.mean(np.stack(bracs_probs_cache[mode]["Ours_051A3"][1][:5], axis=0), axis=0).argmax(axis=1)
        cross_out[mode]["paired"]["Ours_051A3_rep0_vs_Fusion_IN1k_Ours"] = {
            "bach_221cluster": paired_cluster_bootstrap_f1(y_bach, [a3_rep0_pred], [c_probs["Fusion_IN1k_Ours"]], g_bach, n_boot=n_boot, seed=0),
            "bracs_33wsi": paired_cluster_bootstrap_f1(y_bracs, [a3_rep0_bracs], [c_bracs["Fusion_IN1k_Ours"]], g_bracs, n_boot=n_boot, seed=0),
        }
        cross_out[mode]["holm_bach_5arch"] = holm_bonferroni(bach_ps)
        cross_out[mode]["holm_bracs_5arch"] = holm_bonferroni(bracs_ps)

    # 保存所有 npz 与逐图明细 CSV
    for mode in ("last_ep50", "best_val_auc"):
        npz_p = open_unique_path(out_dir / f"fusion15_oof_probs_{mode}.npz")
        np.savez_compressed(
            npz_p,
            y_bach=y_bach,
            y_bracs=y_bracs,
            **{f"bach_{m}": np.stack(probs_cache[mode][m][0], axis=0).astype(np.float32) for m in probs_cache[mode]},
            **{f"bracs_{m}": bracs_probs_cache[mode][m][0].astype(np.float32) for m in bracs_probs_cache[mode]},
        )
        csv_p = open_unique_path(out_dir / f"bach_oof_records_{mode}.csv")
        if all_records[mode]:
            with open(csv_p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_records[mode][0].keys()))
                w.writeheader()
                w.writerows(all_records[mode])

    report = {
        "schema": "exp057-fixed-epoch-and-stats-audit-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parity_check_best_pt_max_abs_diff": max_abs_diff,
        "redline1_declaration": "严格零接触 bach_test_80 与 bracs_test_326，仅评估 BACH 320 开发池折外与 BRACS val 176。",
        "bach_cluster_breakdown": {
            "n_images": len(pool),
            "n_clusters": len(set(g_bach)),
            "n_known_patients": len({str(r["patient_id"]) for r in pool if r["patient_id"] is not None}),
            "n_known_patient_images": int(known_mask.sum()),
            "n_unknown_patient_images": int((~known_mask).sum()),
            "n_known_no_p14_images": int(known_no_p14_mask.sum()),
        },
        "fusion_15fold": results_by_mode,
        "cross_backbones_rep0": cross_out,
    }
    out_json = open_unique_path(out_dir / "fixed_epoch_audit_summary.json")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json} in {report['elapsed_sec']}s", flush=True)
    return report, out_json


# ---------------------------------------------------------------------------
# 子命令 2：BreakHis 同权重对齐 + 056-C 少样本曲线 + 测试端少图敏感性
# ---------------------------------------------------------------------------
@torch.inference_mode()
def infer_single_ckpt_breakhis(ckpt_path, records, device="cuda", batch_size=64, workers=2):
    """用单个部署权重（best.pt 或 last.pt）直接推理 BreakHis，返回 4 类概率与合并恶性概率。"""
    model, ep = load_model_from_checkpoint(ckpt_path, arch="fusion", device=device)
    ds = BreakHisImageDataset(records, eval_transform_384())
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=int(workers),
                        pin_memory=str(device).startswith("cuda"))
    outs = []
    for batch in loader:
        xb = batch[0]
        logits = model(xb.to(device))
        outs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    del model
    p4 = np.concatenate(outs, axis=0)
    return p4, merge_bach4_to_malignant_prob(p4), ep


def evaluate_breakhis_with_test_roi_cap(records, p_mal, max_test_rois=None, rng_seed=42):
    """在测试端限制每位患者最多保留 max_test_rois 张图（分层倍率抽样或单张），评估组级 AUC。"""
    if max_test_rois is None:
        ev = evaluate_breakhis_predictions(records, p_mal, threshold=0.5)
        return float(ev["patient_level_all"]["roc_auc"]), float(ev["image_level_all"]["roc_auc"])
    by_pid = defaultdict(list)
    for idx, r in enumerate(records):
        by_pid[str(r["patient_id"])].append(idx)
    rng = np.random.default_rng(int(rng_seed))
    kept = []
    for pid in sorted(by_pid.keys()):
        idxs = sorted(by_pid[pid])
        if max_test_rois == 1:
            kept.append(idxs[int(rng.choice(len(idxs)))])
        else:
            by_mag = defaultdict(list)
            for ii in idxs:
                by_mag[str(records[ii]["magnification"])].append(ii)
            picked = []
            for mag in ("40", "100", "200", "400"):
                if by_mag.get(mag):
                    c = by_mag[mag]
                    picked.append(c[int(rng.choice(len(c)))])
            if len(picked) < min(int(max_test_rois), len(idxs)):
                rem = [ii for ii in idxs if ii not in set(picked)]
                need = min(int(max_test_rois), len(idxs)) - len(picked)
                extra = rng.choice(len(rem), size=need, replace=False)
                for ei in sorted(extra.tolist()):
                    picked.append(rem[int(ei)])
            kept.extend(sorted(picked[: int(max_test_rois)]))
    kept = sorted(kept)
    sub_recs = [records[i] for i in kept]
    ev = evaluate_breakhis_predictions(sub_recs, p_mal[kept], threshold=0.5)
    return float(ev["patient_level_all"]["roc_auc"]), float(ev["image_level_all"]["roc_auc"])


def run_breakhis_alignment_audit(
    manifest_path=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json",
    output_dir=".scratch/exp057-review-audit-20261228/breakhis_alignment",
    n_episodes=50,
    c_val=0.01,
    batch_size=64,
    workers=2,
    device=None,
    forbid_c_drive=True,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    primary_recs = manifest["clean_primary"]
    folds = manifest["folds_primary_5fold"]
    m_sha = manifest["manifest_sha256"]
    y_all = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    n_samples = len(primary_recs)

    # 1) 加载全部已缓存冻结特征（含 056-C！）
    cache_paths = {
        "Init_ImageNet_Fusion": ".scratch/exp053-breakhis-and-closing-20261223/transfer/gap_feats_Init_ImageNet_Fusion.pt",
        "Init_028_BRACS": ".scratch/exp053-breakhis-and-closing-20261223/transfer/gap_feats_Init_028_BRACS.pt",
        "Init_047_GlobalOnly": ".scratch/exp053-breakhis-and-closing-20261223/transfer/gap_feats_Init_047_GlobalOnly.pt",
        "Init_050U_GlobalSpatial": ".scratch/exp053-breakhis-and-closing-20261223/transfer/gap_feats_Init_050U_GlobalSpatial.pt",
        "Init_056C_IN1k_JointDistill": ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/gap_feats_Init_056C_Fusion_IN1k_050U.pt",
        "Deployed_NoDistill_RA3_055_f0": ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fewshot_calibration/gap_feats_Deployed_NoDistill_RA3_055_f0.pt",
        "Deployed_Ours_051A3_f0": ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fewshot_calibration/gap_feats_Deployed_Ours_051A3_f0.pt",
    }
    feature_map = {}
    for name, cp in cache_paths.items():
        pk = torch.load(cp, map_location="cpu", weights_only=True)
        if pk.get("manifest_sha256") != m_sha:
            raise ValueError(f"{cp} manifest_sha256 不匹配")
        feature_map[name] = pk["feats"].float().numpy()

    # 额外提取 Deployed_Ours_051A3_f0_last50 与 Deployed_056C_IN1k_f0_best 的 GAP 特征 & 原分类头直接迁移
    print("[1/3] Computing same-weight direct transfer on BreakHis (7,661 imgs / 80 patients)...", flush=True)
    direct_transfer_same_weight = {}
    ckpts_for_direct = [
        ("Deployed_Ours_051A3_f0_best", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_fold0/best.pt"),
        ("Deployed_Ours_051A3_f0_last50", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_fold0/last.pt"),
        ("Deployed_NoDistill_RA3_055_f0_best", ".scratch/cv-5x3-20261214/baseline_r_a3_055/rep0_fold0/best.pt"),
        ("Deployed_056C_IN1k_Ours_f0_best", ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/cv_fusion_in1k_ours/rep0_fold0/best.pt"),
        ("Deployed_056C_IN1k_Ours_f0_last50", ".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k/cv_fusion_in1k_ours/rep0_fold0/last.pt"),
    ]
    for name, cpath in ckpts_for_direct:
        _, p_mal, ep = infer_single_ckpt_breakhis(cpath, primary_recs, device=device, batch_size=batch_size, workers=workers)
        ev = evaluate_breakhis_predictions(primary_recs, p_mal, threshold=0.5)
        auc_cap4, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, p_mal, max_test_rois=4, rng_seed=42)
        auc_cap1, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, p_mal, max_test_rois=1, rng_seed=42)
        direct_transfer_same_weight[name] = {
            "epoch": int(ep),
            "img_roc_auc": round(float(ev["image_level_all"]["roc_auc"]), 6),
            "pat_roc_auc_all_test_rois": round(float(ev["patient_level_all"]["roc_auc"]), 6),
            "pat_roc_auc_test_cap4": round(auc_cap4, 6),
            "pat_roc_auc_test_cap1": round(auc_cap1, 6),
            "img_macro_f1": round(float(ev["image_level_all"]["macro_f1"]), 6),
            "pat_macro_f1": round(float(ev["patient_level_all"]["macro_f1"]), 6),
        }
        print(
            f"  [DirectTransfer] {name:34s} (ep={ep:2d}) | IMG AUC={ev['image_level_all']['roc_auc']:.4f} "
            f"| PAT AUC={ev['patient_level_all']['roc_auc']:.4f} (cap4={auc_cap4:.4f}, cap1={auc_cap1:.4f})",
            flush=True,
        )

    # 2) 全训练折线性头（同一固定 C=0.01，含测试端 ROI 限制）
    print("[2/3] Running full-train-fold linear head (fixed C=0.01) across all 7 frozen backbones (incl. 056-C)...", flush=True)
    full_ceiling = {}
    for name, X in feature_map.items():
        oof_p = np.zeros(n_samples, dtype=np.float64)
        for f in folds:
            tr = np.array(f["train_indices"], dtype=np.int64)
            va = np.array(f["val_indices"], dtype=np.int64)
            sc = StandardScaler()
            X_tr = sc.fit_transform(X[tr])
            X_va = sc.transform(X[va])
            clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
            clf.fit(X_tr, y_all[tr])
            oof_p[va] = clf.predict_proba(X_va)[:, 1]
        ev = evaluate_breakhis_predictions(primary_recs, oof_p, threshold=0.5)
        auc_cap4, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, oof_p, max_test_rois=4, rng_seed=42)
        auc_cap1, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, oof_p, max_test_rois=1, rng_seed=42)
        full_ceiling[name] = {
            "img_roc_auc": round(float(ev["image_level_all"]["roc_auc"]), 6),
            "pat_roc_auc_all_test_rois": round(float(ev["patient_level_all"]["roc_auc"]), 6),
            "pat_roc_auc_test_cap4": round(auc_cap4, 6),
            "pat_roc_auc_test_cap1": round(auc_cap1, 6),
            "pat_macro_f1": round(float(ev["patient_level_all"]["macro_f1"]), 6),
        }

    # 3) 50 轮配对 Few-Shot 适配（含 056-C + 完整清单 + >=0.90 次数 + 测试端限图敏感性）
    print("[3/3] Running 50 paired few-shot episodes (incl. 056-C, episode manifests, >=0.90 counts, test-ROI cap)...", flush=True)
    regime_seed_codes = {"max_4_rois_mag_strat": 202, "max_1_roi": 303}
    k_values = (1, 2, 4, 8)
    fewshot_out = {}
    episode_manifests = {}
    model_names = list(feature_map.keys())

    for regime, r_code in regime_seed_codes.items():
        fewshot_out[regime] = {}
        episode_manifests[regime] = {}
        for k in k_values:
            k_key = f"k{k}_per_class"
            ep_pat_all = {m: [] for m in model_names}
            ep_pat_cap4 = {m: [] for m in model_names}
            ep_pat_cap1 = {m: [] for m in model_names}
            ep_img_all = {m: [] for m in model_names}
            manifest_list = []

            for ep in range(int(n_episodes)):
                oof_ep = {m: np.zeros(n_samples, dtype=np.float64) for m in model_names}
                ep_draws = []
                for f in folds:
                    f_idx = int(f["fold"])
                    rng = np.random.default_rng([0, int(k), int(ep), f_idx, int(r_code)])
                    sup_idx, sup_pids = sample_fewshot_support_indices(
                        primary_recs, f["train_indices"], k_patients_per_class=k, roi_regime=regime, rng=rng
                    )
                    va = np.array(f["val_indices"], dtype=np.int64)
                    ep_draws.append({
                        "fold": f_idx,
                        "benign_patients": sup_pids[0],
                        "malignant_patients": sup_pids[1],
                        "support_roi_paths": [primary_recs[int(i)]["rel_path"] for i in sup_idx],
                    })
                    y_sup = y_all[sup_idx]
                    for m in model_names:
                        X = feature_map[m]
                        sc = StandardScaler()
                        X_sup = sc.fit_transform(X[sup_idx])
                        X_va = sc.transform(X[va])
                        clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
                        clf.fit(X_sup, y_sup)
                        oof_ep[m][va] = clf.predict_proba(X_va)[:, 1]
                manifest_list.append({"episode": int(ep), "folds": ep_draws})
                for m in model_names:
                    ev = evaluate_breakhis_predictions(primary_recs, oof_ep[m], threshold=0.5)
                    ep_pat_all[m].append(float(ev["patient_level_all"]["roc_auc"]))
                    ep_img_all[m].append(float(ev["image_level_all"]["roc_auc"]))
                    if k == 4:
                        a4, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, oof_ep[m], max_test_rois=4, rng_seed=1000 + ep)
                        a1, _ = evaluate_breakhis_with_test_roi_cap(primary_recs, oof_ep[m], max_test_rois=1, rng_seed=2000 + ep)
                        ep_pat_cap4[m].append(a4)
                        ep_pat_cap1[m].append(a1)

            def _dist(vals):
                arr = np.asarray(vals, dtype=np.float64)
                q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
                return {
                    "mean": round(float(arr.mean()), 6),
                    "std": round(float(arr.std(ddof=1)), 6),
                    "median": round(float(q50), 6),
                    "iqr": round(float(q75 - q25), 6),
                    "min": round(float(arr.min()), 6),
                    "max": round(float(arr.max()), 6),
                    "n_ge_090": int(np.sum(arr >= 0.90)),
                    "pct_ge_090": round(float(np.mean(arr >= 0.90) * 100.0), 1),
                }

            k_node = {"k_per_class": k, "total_patients": 2 * k, "models": {}}
            for m in model_names:
                mn = {"pat_auc_all_test": _dist(ep_pat_all[m]), "img_auc_all_test": _dist(ep_img_all[m])}
                if k == 4:
                    mn["pat_auc_test_cap4"] = _dist(ep_pat_cap4[m])
                    mn["pat_auc_test_cap1"] = _dist(ep_pat_cap1[m])
                k_node["models"][m] = mn
            fewshot_out[regime][k_key] = k_node
            if k == 4:
                episode_manifests[regime][k_key] = manifest_list
                print(f"  [{regime} k=4 (8 patients)]", flush=True)
                for m in ("Init_050U_GlobalSpatial", "Init_056C_IN1k_JointDistill", "Deployed_Ours_051A3_f0", "Deployed_NoDistill_RA3_055_f0"):
                    d = k_node["models"][m]
                    print(
                        f"    {m:30s} | allTest={d['pat_auc_all_test']['mean']:.4f}±{d['pat_auc_all_test']['std']:.4f} "
                        f"(>=0.90: {d['pat_auc_all_test']['n_ge_090']}/50) | testCap4={d['pat_auc_test_cap4']['mean']:.4f} | testCap1={d['pat_auc_test_cap1']['mean']:.4f}",
                        flush=True,
                    )

    ep_manifest_path = open_unique_path(out_dir / "breakhis_fewshot_k4_episode_manifests.json")
    ep_manifest_path.write_text(json.dumps(episode_manifests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema": "exp057-breakhis-alignment-audit-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "manifest_sha256": m_sha,
        "c_val": float(c_val),
        "n_episodes": int(n_episodes),
        "episode_manifest_file": str(ep_manifest_path),
        "direct_transfer_same_weight": direct_transfer_same_weight,
        "full_train_ceiling_fixed_c": full_ceiling,
        "fewshot_regimes": fewshot_out,
    }
    out_json = open_unique_path(out_dir / "breakhis_alignment_summary.json")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json} in {summary['elapsed_sec']}s", flush=True)
    return summary, out_json


# ---------------------------------------------------------------------------
# 子命令 3：4 线程 & 24 线程 CPU 端到端延迟（含解码）+ 峰值内存 + 线性头拟合耗时
# ---------------------------------------------------------------------------
def _get_process_rss_mib():
    try:
        import psutil
        return round(float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)), 2)
    except Exception:
        # Windows ctypes fallback via GetProcessMemoryInfo
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize / (1024 ** 2)), 2)
        return -1.0


@torch.inference_mode()
def run_cpu_e2e_benchmark(
    cv_manifest_path=".scratch/cv-5x3-20261214/cv_manifest.json",
    breakhis_manifest_path=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json",
    output_dir=".scratch/exp057-review-audit-20261228/cpu_e2e_benchmark",
    threads_list=(4, 24),
    n_warmup=10,
    n_iters=50,
    forbid_c_drive=True,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tf = build_eval_transform(384)

    # 选取真实 BACH .tif (2048x1536) 与 BreakHis .png (700x460) 样本用于端到端实测
    cv_m = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    bach_paths = [str(_resolve_bach_image_path(cv_m["data_dir"], r["file"])) for r in cv_m["pool"][:n_iters]]
    bh_m = json.loads(Path(breakhis_manifest_path).read_text(encoding="utf-8"))
    bh_paths = [str(r["path"]) for r in bh_m["clean_primary"][:n_iters]]

    def _stats(times_sec):
        ms = np.asarray(times_sec, dtype=np.float64) * 1000.0
        q25, q50, q75, q95 = np.percentile(ms, [25.0, 50.0, 75.0, 95.0])
        return {
            "median_ms": round(float(q50), 3),
            "mean_ms": round(float(ms.mean()), 3),
            "iqr_ms": round(float(q75 - q25), 3),
            "p95_ms": round(float(q95), 3),
        }

    models_to_bench = [
        ("Fusion_2.17M", "fusion"),
        ("MobileViT_XXS_0.95M", "mobilevit_xxs"),
        ("ConvNeXt_Tiny_27.82M", "convnext_tiny"),
    ]
    results = {
        "schema": "exp057-cpu-e2e-benchmark-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": {
            "cpu": platform.processor(),
            "os": platform.platform(),
            "torch": torch.__version__,
        },
        "benchmarks": {},
        "fewshot_linear_head_fit_cpu": {},
    }

    for n_th in threads_list:
        torch.set_num_threads(int(n_th))
        th_key = f"threads_{n_th}"
        results["benchmarks"][th_key] = {}
        print(f"=== CPU Benchmark ({n_th} threads) ===", flush=True)
        for label, arch in models_to_bench:
            if arch == "fusion":
                model = SqueezeNetSEMautoMobileViT(
                    num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
                    pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
                ).eval()
            else:
                model = build_arch_model(arch, num_classes=4, pretrained=False).eval()

            # 1) 纯前向延迟（不含解码）
            x = torch.randn(1, 3, 384, 384)
            for _ in range(int(n_warmup)):
                _ = model(x)
            t_fwd = []
            for _ in range(int(n_iters)):
                ts = time.perf_counter()
                _ = model(x)
                t_fwd.append(time.perf_counter() - ts)

            # 2) 真实 BACH 2048x1536 TIFF 端到端（磁盘解码 + 缩放归一化 + 前向）
            t_bach_decode, t_bach_e2e = [], []
            for p in bach_paths:
                ts = time.perf_counter()
                with Image.open(p) as im:
                    inp = tf(im.convert("RGB")).unsqueeze(0)
                t_dec = time.perf_counter() - ts
                _ = model(inp)
                t_tot = time.perf_counter() - ts
                t_bach_decode.append(t_dec)
                t_bach_e2e.append(t_tot)

            # 3) 真实 BreakHis 700x460 PNG 端到端（磁盘解码 + 缩放归一化 + 前向）
            t_bh_decode, t_bh_e2e = [], []
            for p in bh_paths:
                ts = time.perf_counter()
                with Image.open(p) as im:
                    inp = tf(im.convert("RGB")).unsqueeze(0)
                t_dec = time.perf_counter() - ts
                _ = model(inp)
                t_tot = time.perf_counter() - ts
                t_bh_decode.append(t_dec)
                t_bh_e2e.append(t_tot)

            rss_mib = _get_process_rss_mib()
            entry = {
                "forward_only": _stats(t_fwd),
                "bach_tif_decode_preprocess": _stats(t_bach_decode),
                "bach_tif_e2e_total": _stats(t_bach_e2e),
                "breakhis_png_decode_preprocess": _stats(t_bh_decode),
                "breakhis_png_e2e_total": _stats(t_bh_e2e),
                "process_rss_or_peak_ws_mib": rss_mib,
            }
            results["benchmarks"][th_key][label] = entry
            print(
                f"  {label:22s} | fwd={entry['forward_only']['median_ms']:.2f}ms "
                f"| BACH_e2e={entry['bach_tif_e2e_total']['median_ms']:.2f}ms (dec={entry['bach_tif_decode_preprocess']['median_ms']:.2f}ms) "
                f"| BH_e2e={entry['breakhis_png_e2e_total']['median_ms']:.2f}ms | RSS={rss_mib} MiB",
                flush=True,
            )
            del model

    # 4) 测量少样本线性头拟合耗时（32 ROIs / 64 ROIs，512 维特征，重复 100 次取中位数）
    rng = np.random.default_rng(0)
    for n_rois in (32, 64):
        X_syn = rng.standard_normal((n_rois, 512)).astype(np.float32)
        y_syn = np.array([0] * (n_rois // 2) + [1] * (n_rois - n_rois // 2), dtype=np.int64)
        t_fit = []
        for _ in range(100):
            ts = time.perf_counter()
            sc = StandardScaler()
            Xs = sc.fit_transform(X_syn)
            clf = LogisticRegression(C=0.01, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
            clf.fit(Xs, y_syn)
            t_fit.append(time.perf_counter() - ts)
        results["fewshot_linear_head_fit_cpu"][f"n_{n_rois}_rois"] = _stats(t_fit)
        print(
            f"  [LinearHeadFit n={n_rois}] median={results['fewshot_linear_head_fit_cpu'][f'n_{n_rois}_rois']['median_ms']:.3f} ms",
            flush=True,
        )

    out_json = open_unique_path(out_dir / "cpu_e2e_benchmark_summary.json")
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json}", flush=True)
    return results, out_json


def main():
    parser = argparse.ArgumentParser(description="Exp 057: Pre-submission review read-only audit suite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("fixed-epoch-audit")
    p1.add_argument("--n-boot", type=int, default=10000)
    p1.add_argument("--batch-size", type=int, default=32)
    p2 = sub.add_parser("breakhis-alignment-audit")
    p2.add_argument("--n-episodes", type=int, default=50)
    p2.add_argument("--batch-size", type=int, default=64)
    p3 = sub.add_parser("cpu-e2e-benchmark")
    p3.add_argument("--n-iters", type=int, default=50)
    args = parser.parse_args()

    if args.cmd == "fixed-epoch-audit":
        run_fixed_epoch_audit(n_boot=args.n_boot, batch_size=args.batch_size)
    elif args.cmd == "breakhis-alignment-audit":
        run_breakhis_alignment_audit(n_episodes=args.n_episodes, batch_size=args.batch_size)
    elif args.cmd == "cpu-e2e-benchmark":
        run_cpu_e2e_benchmark(n_iters=args.n_iters)


if __name__ == "__main__":
    main()

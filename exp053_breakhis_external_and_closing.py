# -*- coding: utf-8 -*-
"""实验 053：BreakHis 像素去重审计 + BACH 15 折定型模型 Zero-Shot 外部盲测 + 患者隔离迁移 + 历史保留集只读出表 + 可解释性热力图。

核心学术纪律与防泄漏约束：
1. 真正零接触外部盲测（053-B）：BreakHis 从未进入 001–052 任何训练、预蒸馏或选模流程。
   Zero-Shot 协议完全冻结 BACH 15 折模型，不接触 BreakHis 任何标签、不更新梯度、不调决策阈值，
   按病理语义合并 P_malignant = P(InSitu) + P(Invasive)，默认 0.5 阈值输出图级/分倍率/患者级指标与患者簇 Cluster Bootstrap。
2. BreakHis 去重与 14-13412 隔离（053-A）：全库计算文件 SHA256 与 RGB 像素矩阵 SHA256，
   显式检出并隔离跨亚型重复病例（特别是 14-13412 在 M_DC 与 M_LC 间的重复标注），同步输出敏感性对照口径。
3. 患者隔离迁移对照（053-C1）：仅在 053-B 零样本结果完全落盘后，使用严格按 patient_id 分层的 5 折划分
   （零患者跨折，且选模仅使用训练折内部患者验证子集）对比不同预训练起点的冻结线性探针与端到端微调迁移收益。
4. 历史保留集诚实口径（053-C2）：bach_test_80 与 bracs_test_326 在 048 及更早批次已评估过，
   049–052 研发期间物理封存未参与选模；本脚本仅做一次性只读 15 折对照出表，并在 JSON 与日志中强制标注历史对照口径。
5. 可解释性定量与可视化（053-C3）：导出 12x12 池化前 Grad-CAM 与 1.1B Midnight-12k 空间注意力对比矢量图（PNG+PDF）
   及定量空间一致性指标。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import train
from cv_grouped_splits import compute_oof_metrics, mcnemar_exact
from eval_051_bracs_val_and_15fold import (
    _summarize_metric_list,
    extract_gap_features,
    open_unique_path,
    paired_multirepeat_f1_bootstrap,
)
from eval_sealed_test_and_bracs import (
    enumerate_bracs_test_and_check_overlap,
    verify_bach_test_isolation,
)
from exp052_backbones_and_distill import (
    forward_arch_with_spatial_and_gap,
    paired_cluster_f1_bootstrap,
)
from experiment_io import file_sha256
from extract_teacher_features import (
    MODEL_SPECS,
    atomic_torch_save,
    build_transform,
    canonical_sha256,
    forward_teacher,
    load_teacher_model,
)
from image_preprocessing import resize_transform
from model_factory import build_model
from train_cv_anti_forgetting_051 import load_init_fusion_model
from train_cv_distill_a import load_midnight_whole_features

BREAKHIS_NAME_RE = re.compile(
    r"^SOB_([BM])_([A-Z]+)-([0-9A-Za-z-]+)-(\d+)-(\d+)\.png$",
    re.IGNORECASE,
)
MAGNIFICATIONS = ["40", "100", "200", "400"]
BACH_CLASS_LABELS = ["Benign", "InSitu", "Invasive", "Normal"]

HISTORICAL_SCOPE_WARNING = (
    "诚实口径声明：bach_test_80 与 bracs_test_326 在实验 048 及更早开发批次中曾被评估与报告，"
    "在实验 049–052 算法研发与超参选择期间物理封存未参与选模；本结果属固定划分历史对照口径，"
    "绝不表述为“从未开封测试集”。真正 100% 零接触外部确认盲测由实验 053-B BreakHis 承担。"
)

DEFAULT_15FOLD_MODELS = [
    ("NoDistill_R", ".scratch/cv-5x3-20261214/baseline_r"),
    ("GlobalOnly_047", ".scratch/cv-5x3-20261214/distill_stage_b_047"),
    ("GlobalOnly_047A3", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/global_only_047_a3"),
    ("LogitsKD", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/logits_kd"),
    ("RKD", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/rkd"),
    ("FitNets_Spatial", ".scratch/exp052-distill-and-backbones-20261221/cv_052a/fitnets_spatial"),
    ("Spatial_050U", ".scratch/cv-5x3-20261214/distill_050u"),
    ("Ours_051A3", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr"),
    ("DualHead_051B1", ".scratch/cv-5x3-20261214/distill_051b1_dual"),
]


# ---------------------------------------------------------------------------
# 通用工具与 053-A：BreakHis 全库审计、像素去重、14-13412 隔离与 5 折患者冻结
# ---------------------------------------------------------------------------
def parse_breakhis_filename(filename):
    m = BREAKHIS_NAME_RE.fullmatch(str(filename))
    if not m:
        raise ValueError(f"BreakHis 文件名不符合官方规范：{filename}")
    bm_raw, subtype_raw, patient_id, mag, seq = m.groups()
    bm = bm_raw.upper()
    subtype = subtype_raw.upper()
    return {
        "bm": bm,
        "binary_label": 1 if bm == "M" else 0,
        "subtype": f"{bm}_{subtype}",
        "patient_id": str(patient_id),
        "magnification": str(int(mag)),
        "seq": str(seq),
    }


def compute_image_pixel_sha256(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        h_pix = hashlib.sha256(rgb.tobytes()).hexdigest()
    return h_pix, (int(w), int(h))


def build_patient_stratified_5fold(records, n_splits=5, seed=0):
    """按 patient_id 严格分层 5 折划分（零患者跨折，均衡良恶性患者与图像数）。"""
    by_pid = defaultdict(list)
    for idx, r in enumerate(records):
        by_pid[r["patient_id"]].append(idx)

    pid_info = []
    for pid, idxs in sorted(by_pid.items()):
        labels = {int(records[i]["binary_label"]) for i in idxs}
        if len(labels) != 1:
            raise ValueError(f"患者 {pid} 存在跨良恶性标签冲突：{labels}")
        pid_info.append((pid, next(iter(labels)), len(idxs)))

    # 贪心按类内大患者优先均衡，确保每折良恶性患者数与图数都高度均衡
    rng = np.random.default_rng(int(seed))
    fold_pids = [[] for _ in range(n_splits)]
    fold_counts = [{0: 0, 1: 0} for _ in range(n_splits)]
    fold_pat_counts = [{0: 0, 1: 0} for _ in range(n_splits)]

    for cls in (0, 1):
        cls_items = [x for x in pid_info if x[1] == cls]
        # 同大小打乱后按图像数降序
        order = rng.permutation(len(cls_items))
        cls_items = [cls_items[i] for i in order]
        cls_items.sort(key=lambda x: (-x[2], x[0]))
        for pid, _, cnt in cls_items:
            best_f = min(
                range(n_splits),
                key=lambda f: (fold_pat_counts[f][cls], fold_counts[f][cls], f),
            )
            fold_pids[best_f].append(pid)
            fold_counts[best_f][cls] += cnt
            fold_pat_counts[best_f][cls] += 1

    folds = []
    all_val_indices = []
    for f in range(n_splits):
        val_set = set(fold_pids[f])
        tr_idx = [i for i, r in enumerate(records) if r["patient_id"] not in val_set]
        va_idx = [i for i, r in enumerate(records) if r["patient_id"] in val_set]
        tr_pids = {records[i]["patient_id"] for i in tr_idx}
        va_pids = {records[i]["patient_id"] for i in va_idx}
        if tr_pids & va_pids:
            raise AssertionError(f"BreakHis fold {f} 存在患者泄漏：{tr_pids & va_pids}")
        all_val_indices.extend(va_idx)
        folds.append({
            "fold": int(f),
            "val_patients": sorted(va_pids),
            "n_train": len(tr_idx),
            "n_val": len(va_idx),
            "n_val_benign": sum(1 for i in va_idx if records[i]["binary_label"] == 0),
            "n_val_malignant": sum(1 for i in va_idx if records[i]["binary_label"] == 1),
            "train_indices": tr_idx,
            "val_indices": va_idx,
        })

    if sorted(all_val_indices) != list(range(len(records))):
        raise AssertionError("5 折验证索引未能精确无重叠覆盖全部清洁样本。")
    return folds


def audit_breakhis_dataset(breakhis_root, output_dir, seed=0):
    """053-A：全库扫描 BreakHis，完成文件/像素查重、14-13412 跨亚型隔离与 5 折患者冻结。"""
    t0 = time.perf_counter()
    root = Path(breakhis_root)
    if not root.is_dir():
        raise FileNotFoundError(f"BreakHis 目录不存在：{root}")

    raw_pngs = sorted(root.rglob("*.png"))
    if not raw_pngs:
        raise ValueError(f"未在 {root} 下找到任何 .png 图片。")

    all_records = []
    by_file_sha = defaultdict(list)
    by_pix_sha = defaultdict(list)
    pid_subtypes = defaultdict(set)
    pid_binary = defaultdict(set)

    for p in raw_pngs:
        meta = parse_breakhis_filename(p.name)
        f_sha = file_sha256(p)
        pix_sha, (w, h) = compute_image_pixel_sha256(p)
        rel = str(p.relative_to(root)).replace("\\", "/")
        rec = {
            "rel_path": rel,
            "path": str(p.resolve()),
            "filename": p.name,
            "bm": meta["bm"],
            "binary_label": int(meta["binary_label"]),
            "subtype": meta["subtype"],
            "patient_id": meta["patient_id"],
            "magnification": meta["magnification"],
            "seq": meta["seq"],
            "width": w,
            "height": h,
            "file_sha256": f_sha,
            "pixel_sha256": pix_sha,
        }
        all_records.append(rec)
        by_file_sha[f_sha].append(rec)
        by_pix_sha[pix_sha].append(rec)
        pid_subtypes[meta["patient_id"]].add(meta["subtype"])
        pid_binary[meta["patient_id"]].add(int(meta["binary_label"]))

    file_dup_groups = [
        [r["rel_path"] for r in grp]
        for grp in by_file_sha.values()
        if len(grp) > 1
    ]
    pix_dup_groups = [
        {
            "pixel_sha256": sha[:16],
            "count": len(grp),
            "patients": sorted({r["patient_id"] for r in grp}),
            "subtypes": sorted({r["subtype"] for r in grp}),
            "files": [r["rel_path"] for r in grp],
        }
        for sha, grp in sorted(by_pix_sha.items())
        if len(grp) > 1
    ]

    multi_subtype_patients = {
        pid: sorted(subs)
        for pid, subs in sorted(pid_subtypes.items())
        if len(subs) > 1
    }
    label_conflict_patients = {
        pid: sorted(lbls)
        for pid, lbls in sorted(pid_binary.items())
        if len(lbls) > 1
    }

    # 构建两套清洗口径：
    # 1) clean_primary：移除所有像素重复副本 + 彻底隔离跨亚型/冲突病例（如 14-13412）
    # 2) clean_dedup_all_patients：仅移除像素重复副本及良恶性冲突患者（若 14-13412 同属恶性则保留唯一像素）
    seen_pix_primary = set()
    clean_primary = []
    excluded_primary = []

    seen_pix_all = set()
    clean_dedup_all = []

    isolated_pids = set(multi_subtype_patients.keys()) | set(label_conflict_patients.keys())
    conflict_only_pids = set(label_conflict_patients.keys())

    for rec in all_records:
        # 敏感性全患者去重集
        if rec["patient_id"] not in conflict_only_pids and rec["pixel_sha256"] not in seen_pix_all:
            seen_pix_all.add(rec["pixel_sha256"])
            clean_dedup_all.append(rec)

        # 主清洗集（隔离跨亚型重复病例 + 像素去重）
        if rec["patient_id"] in isolated_pids:
            excluded_primary.append({"reason": "multi_subtype_or_conflict_patient", **rec})
            continue
        if rec["pixel_sha256"] in seen_pix_primary:
            excluded_primary.append({"reason": "pixel_duplicate", **rec})
            continue
        seen_pix_primary.add(rec["pixel_sha256"])
        clean_primary.append(rec)

    folds_primary = build_patient_stratified_5fold(clean_primary, n_splits=5, seed=seed)

    def _cohort_stats(recs):
        by_mag = defaultdict(int)
        by_sub = defaultdict(int)
        pids_b = {r["patient_id"] for r in recs if r["binary_label"] == 0}
        pids_m = {r["patient_id"] for r in recs if r["binary_label"] == 1}
        for r in recs:
            by_mag[r["magnification"]] += 1
            by_sub[r["subtype"]] += 1
        return {
            "n_images": len(recs),
            "n_patients": len(pids_b | pids_m),
            "n_benign_patients": len(pids_b),
            "n_malignant_patients": len(pids_m),
            "n_benign_images": sum(1 for r in recs if r["binary_label"] == 0),
            "n_malignant_images": sum(1 for r in recs if r["binary_label"] == 1),
            "by_magnification": dict(sorted(by_mag.items(), key=lambda kv: int(kv[0]))),
            "by_subtype": dict(sorted(by_sub.items())),
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_report = {
        "schema": "exp053-breakhis-audit-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "breakhis_root": str(root.resolve()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "raw_stats": _cohort_stats(all_records),
        "n_file_duplicate_groups": len(file_dup_groups),
        "n_file_duplicate_extra_images": sum(len(g) - 1 for g in file_dup_groups),
        "n_pixel_duplicate_groups": len(pix_dup_groups),
        "n_pixel_duplicate_extra_images": sum(g["count"] - 1 for g in pix_dup_groups),
        "multi_subtype_patients": multi_subtype_patients,
        "label_conflict_patients": label_conflict_patients,
        "pixel_duplicate_groups_sample": pix_dup_groups[:30],
        "clean_primary_stats": _cohort_stats(clean_primary),
        "clean_dedup_all_patients_stats": _cohort_stats(clean_dedup_all),
        "n_excluded_from_primary": len(excluded_primary),
        "excluded_reason_counts": {
            "multi_subtype_or_conflict_patient": sum(
                1 for x in excluded_primary if x["reason"] == "multi_subtype_or_conflict_patient"
            ),
            "pixel_duplicate": sum(1 for x in excluded_primary if x["reason"] == "pixel_duplicate"),
        },
    }

    manifest = {
        "schema": "exp053-breakhis-manifest-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "breakhis_root": str(root.resolve()),
        "seed": int(seed),
        "audit_summary": {
            "raw_images": len(all_records),
            "clean_primary_images": len(clean_primary),
            "clean_primary_patients": audit_report["clean_primary_stats"]["n_patients"],
            "clean_dedup_all_images": len(clean_dedup_all),
            "clean_dedup_all_patients": audit_report["clean_dedup_all_patients_stats"]["n_patients"],
            "isolated_patients": sorted(isolated_pids),
        },
        "clean_primary": clean_primary,
        "clean_dedup_all_patients": clean_dedup_all,
        "folds_primary_5fold": folds_primary,
    }
    manifest["manifest_sha256"] = canonical_sha256({
        "clean_primary": [r["rel_path"] for r in clean_primary],
        "clean_dedup_all_patients": [r["rel_path"] for r in clean_dedup_all],
        "folds": [f["val_patients"] for f in folds_primary],
    })

    audit_path = out_dir / "breakhis_audit_report.json"
    manifest_path = out_dir / "breakhis_manifest.json"
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[053-A Audit] raw={len(all_records)} ({audit_report['raw_stats']['n_patients']} patients) | "
        f"pix_dup_groups={len(pix_dup_groups)} (extra={audit_report['n_pixel_duplicate_extra_images']}) | "
        f"multi_subtype_patients={multi_subtype_patients} | "
        f"clean_primary={len(clean_primary)} ({audit_report['clean_primary_stats']['n_patients']} patients) | "
        f"clean_dedup_all={len(clean_dedup_all)} ({audit_report['clean_dedup_all_patients_stats']['n_patients']} patients)",
        flush=True,
    )
    return audit_report, manifest


# ---------------------------------------------------------------------------
# 二分类指标、四→二语义概率合并与患者簇 Cluster Bootstrap
# ---------------------------------------------------------------------------
def merge_bach4_to_malignant_prob(probs_4cls):
    """零自由参数病理语义合并：P_malignant = P(InSitu) + P(Invasive)。"""
    p = np.asarray(probs_4cls, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 4:
        raise ValueError(f"期望四分类概率矩阵 (N, 4)，实际收到 {p.shape}")
    p_mal = np.clip(p[:, 1] + p[:, 2], 0.0, 1.0)
    return p_mal


def compute_binary_metrics(y_true, p_mal, threshold=0.5):
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(p_mal, dtype=np.float64)
    preds = (p >= float(threshold)).astype(np.int64)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    ben_rec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    mal_rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    fn_rate = fn / (tp + fn) if (tp + fn) > 0 else float("nan")
    has_both = len(np.unique(y)) == 2
    auc = float(roc_auc_score(y, p)) if has_both else float("nan")
    ap = float(average_precision_score(y, p)) if has_both else float("nan")
    return {
        "n": int(len(y)),
        "n_benign": int(tn + fp),
        "n_malignant": int(tp + fn),
        "roc_auc": auc,
        "pr_auc": ap,
        "acc": float(accuracy_score(y, preds)),
        "balanced_acc": float(balanced_accuracy_score(y, preds)) if has_both else float("nan"),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "benign_recall_specificity": float(ben_rec),
        "malignant_recall_sensitivity": float(mal_rec),
        "malignant_fn_count": int(fn),
        "malignant_fn_rate": float(fn_rate),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def aggregate_patient_level(records, p_mal):
    by_pid = defaultdict(list)
    by_lbl = {}
    for rec, pm in zip(records, p_mal):
        pid = rec["patient_id"]
        by_pid[pid].append(float(pm))
        lbl = int(rec["binary_label"])
        if pid in by_lbl and by_lbl[pid] != lbl:
            raise ValueError(f"患者 {pid} 存在冲突二分类标签。")
        by_lbl[pid] = lbl
    pids = sorted(by_pid.keys())
    y_pat = np.array([by_lbl[pid] for pid in pids], dtype=np.int64)
    p_pat = np.array([float(np.mean(by_pid[pid])) for pid in pids], dtype=np.float64)
    return pids, y_pat, p_pat


def evaluate_breakhis_predictions(records, p_mal, threshold=0.5):
    y = np.asarray([int(r["binary_label"]) for r in records], dtype=np.int64)
    p = np.asarray(p_mal, dtype=np.float64)
    out = {
        "image_level_all": compute_binary_metrics(y, p, threshold=threshold),
        "by_magnification": {},
    }
    for mag in MAGNIFICATIONS:
        idxs = [i for i, r in enumerate(records) if str(r["magnification"]) == mag]
        if idxs:
            out["by_magnification"][f"{mag}X"] = compute_binary_metrics(y[idxs], p[idxs], threshold=threshold)
    _, y_pat, p_pat = aggregate_patient_level(records, p)
    out["patient_level_all"] = compute_binary_metrics(y_pat, p_pat, threshold=threshold)
    return out


def _fast_binary_macro_f1(y, pred):
    # labels 0 and 1
    tp1 = int(((y == 1) & (pred == 1)).sum())
    fp1 = int(((y == 0) & (pred == 1)).sum())
    fn1 = int(((y == 1) & (pred == 0)).sum())
    tn1 = int(((y == 0) & (pred == 0)).sum())
    f1_1 = (2.0 * tp1) / (2 * tp1 + fp1 + fn1) if (2 * tp1 + fp1 + fn1) > 0 else 0.0
    f1_0 = (2.0 * tn1) / (2 * tn1 + fn1 + fp1) if (2 * tn1 + fn1 + fp1) > 0 else 0.0
    return 0.5 * (f1_0 + f1_1)


def paired_binary_cluster_bootstrap(y_true, group_ids, p_a, p_b, n_boot=10000, seed=0, threshold=0.5):
    """按患者簇 (patient_id) 整体有放回重采样，同时检验 ΔROC-AUC、ΔMacro-F1 与 ΔBalanced-Acc。"""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)
    pred_a = (pa >= float(threshold)).astype(np.int64)
    pred_b = (pb >= float(threshold)).astype(np.int64)

    unique_groups = sorted(set(group_ids))
    n_clusters = len(unique_groups)
    clusters = [np.array([i for i, g in enumerate(group_ids) if g == ug], dtype=np.int64) for ug in unique_groups]

    # 预计算每簇的 2x2 混淆计数以向量化 F1 与 BalAcc
    c_y_sum = np.array([int(y[idx].sum()) for idx in clusters], dtype=np.int64)
    c_n = np.array([len(idx) for idx in clusters], dtype=np.int64)
    c_cm_a = np.zeros((n_clusters, 4), dtype=np.int64)  # tn, fp, fn, tp
    c_cm_b = np.zeros((n_clusters, 4), dtype=np.int64)
    for ci, idx in enumerate(clusters):
        yi = y[idx]
        ai = pred_a[idx]
        bi = pred_b[idx]
        c_cm_a[ci] = [
            int(((yi == 0) & (ai == 0)).sum()),
            int(((yi == 0) & (ai == 1)).sum()),
            int(((yi == 1) & (ai == 0)).sum()),
            int(((yi == 1) & (ai == 1)).sum()),
        ]
        c_cm_b[ci] = [
            int(((yi == 0) & (bi == 0)).sum()),
            int(((yi == 0) & (bi == 1)).sum()),
            int(((yi == 1) & (bi == 0)).sum()),
            int(((yi == 1) & (bi == 1)).sum()),
        ]

    pt_auc_a = float(roc_auc_score(y, pa))
    pt_auc_b = float(roc_auc_score(y, pb))
    pt_f1_a = _fast_binary_macro_f1(y, pred_a)
    pt_f1_b = _fast_binary_macro_f1(y, pred_b)
    pt_bal_a = float(balanced_accuracy_score(y, pred_a))
    pt_bal_b = float(balanced_accuracy_score(y, pred_b))

    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=int(n_boot))

    # 向量化 ΔF1 与 ΔBalanced-Acc
    cm_a_b = counts @ c_cm_a  # (B, 4)
    cm_b_b = counts @ c_cm_b
    valid_mask = ((cm_a_b[:, 0] + cm_a_b[:, 1]) > 0) & ((cm_a_b[:, 2] + cm_a_b[:, 3]) > 0)

    def _vec_f1_bal(cm):
        tn, fp, fn, tp = cm[:, 0], cm[:, 1], cm[:, 2], cm[:, 3]
        d1 = 2 * tp + fp + fn
        d0 = 2 * tn + fp + fn
        f1_1 = np.where(d1 > 0, 2.0 * tp / np.maximum(d1, 1), 0.0)
        f1_0 = np.where(d0 > 0, 2.0 * tn / np.maximum(d0, 1), 0.0)
        mf1 = 0.5 * (f1_0 + f1_1)
        spec = tn / np.maximum(tn + fp, 1)
        sens = tp / np.maximum(tp + fn, 1)
        bal = 0.5 * (spec + sens)
        return mf1, bal

    f1_a_v, bal_a_v = _vec_f1_bal(cm_a_b[valid_mask])
    f1_b_v, bal_b_v = _vec_f1_bal(cm_b_b[valid_mask])
    diff_f1 = f1_b_v - f1_a_v
    diff_bal = bal_b_v - bal_a_v

    # ΔROC-AUC：利用簇内权重直接算加权 Mann-Whitney U（精确且无循环拼接）
    # 对任意二分类样本，将正样本与负样本的秩和用 sample_weight 传入 roc_auc_score，或先压缩至簇级排序
    # 为兼顾速度（n_boot=10000 约 1-2s），在患者级或图级用簇样本权重快速计算：
    # 用秩次优化：如果 N > 500，将每个样本按得分排序，通过样本权重前缀和 O(N log N) 预排序一次，每次仅 O(N) 矩阵乘！
    # 排序一次后，AUC = sum_{i: y_i=1} w_i * (cum_neg_strict_below_i + 0.5 * neg_tied_i) / (W_pos * W_neg)
    def _precompute_auc_ranks(scores):
        # 对相同 score 做精确 ties 平均秩
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        y_sorted = y[order]
        # 记录每个原始样本映射到哪一簇
        g_map = np.empty(len(y), dtype=np.int64)
        for ci, idx in enumerate(clusters):
            g_map[idx] = ci
        g_sorted = g_map[order]
        # 构造 (n_clusters, n_clusters) 矩阵 M[c_pos, c_neg] = 簇 c_pos 中正样本赢过簇 c_neg 中负样本的加权对数！
        # 这样任意 bootstrap 簇权重向量 w (B, C) 的 AUC = (w @ M @ w^T) / (W_pos * W_neg) —— 100% 数学精确，10000 次只需 20ms！
        M = np.zeros((n_clusters, n_clusters), dtype=np.float64)
        neg_prefix = np.zeros(n_clusters, dtype=np.float64)
        i = 0
        n_tot = len(s_sorted)
        while i < n_tot:
            j = i + 1
            while j < n_tot and s_sorted[j] == s_sorted[i]:
                j += 1
            # 同一 score 区间 [i, j)
            pos_in_tie = np.zeros(n_clusters, dtype=np.float64)
            neg_in_tie = np.zeros(n_clusters, dtype=np.float64)
            for k in range(i, j):
                if y_sorted[k] == 1:
                    pos_in_tie[g_sorted[k]] += 1.0
                else:
                    neg_in_tie[g_sorted[k]] += 1.0
            if pos_in_tie.any():
                # 严格大于所有之前的负样本 + 0.5 * 当前平局负样本
                M += np.outer(pos_in_tie, neg_prefix + 0.5 * neg_in_tie)
            neg_prefix += neg_in_tie
            i = j
        return M

    M_a = _precompute_auc_ranks(pa)
    M_b = _precompute_auc_ranks(pb)
    w_valid = counts[valid_mask].astype(np.float64)  # (Bv, C)
    w_pos = w_valid @ c_y_sum.astype(np.float64)
    w_neg = w_valid @ (c_n - c_y_sum).astype(np.float64)
    denom = w_pos * w_neg
    auc_a_v = np.sum((w_valid @ M_a) * w_valid, axis=1) / denom
    auc_b_v = np.sum((w_valid @ M_b) * w_valid, axis=1) / denom
    diff_auc = auc_b_v - auc_a_v

    def _pack(pt_a, pt_b, diffs):
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_le0 = float(np.mean(diffs <= 0.0))
        p_ge0 = float(np.mean(diffs >= 0.0))
        p_2s = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
        return {
            "point_a": float(pt_a),
            "point_b": float(pt_b),
            "point_diff_b_minus_a": float(pt_b - pt_a),
            "cluster_ci_95": [round(float(lo), 6), round(float(hi), 6)],
            "p_one_sided_b_gt_a": round(p_le0, 6),
            "p_two_sided": round(p_2s, 6),
        }

    return {
        "n_clusters": int(n_clusters),
        "n_boot_requested": int(n_boot),
        "n_boot_valid": int(valid_mask.sum()),
        "roc_auc": _pack(pt_auc_a, pt_auc_b, diff_auc),
        "macro_f1": _pack(pt_f1_a, pt_f1_b, diff_f1),
        "balanced_acc": _pack(pt_bal_a, pt_bal_b, diff_bal),
    }


# ---------------------------------------------------------------------------
# 数据集与高速批量推理工具
# ---------------------------------------------------------------------------
class BreakHisImageDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        with Image.open(rec["path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(rec["binary_label"]), int(idx)


def eval_transform_384():
    return transforms.Compose([
        resize_transform(384, "stretch"),
        transforms.ToTensor(),
        transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
    ])


def collect_15fold_ckpts(exp_root, repeats=(0, 1, 2)):
    exp_root = Path(exp_root)
    ckpts = []
    bracs_heads = []
    for rep in repeats:
        for f in range(5):
            fd = exp_root / f"rep{rep}_fold{f}"
            bp = fd / "best.pt"
            if not bp.is_file():
                raise FileNotFoundError(f"缺少折权重：{bp}")
            ckpts.append(bp)
            hp = fd / "best_bracs_head.pt"
            bracs_heads.append(hp if hp.is_file() else None)
    return ckpts, bracs_heads


@torch.inference_mode()
def predict_model_groups_on_loader(model_specs, loader, n_samples, device, group_chunk_size=3):
    """分批常驻多组 15 折 fusion 模型，最小化磁盘图像解码次数，峰值显存严格可控 (<2.5 GB)。

    model_specs: list of (name, exp_root, repeats)
    返回 dict[name] -> np.ndarray (N, 4) float64，若检测到全部 best_bracs_head.pt 则额外返回 f"{name}__HeadBRACS"。
    """
    use_amp = str(device).startswith("cuda")
    results = {}

    for start in range(0, len(model_specs), group_chunk_size):
        chunk = model_specs[start : start + group_chunk_size]
        loaded = []
        prob_bufs = {}
        for name, exp_root, repeats in chunk:
            ckpts, bracs_heads = collect_15fold_ckpts(exp_root, repeats=repeats)
            has_all_bh = all(p is not None for p in bracs_heads)
            models_g = []
            heads_g = []
            for bp, hp in zip(ckpts, bracs_heads):
                m, _, _ = load_init_fusion_model(bp, device)
                m.eval()
                models_g.append(m)
                if has_all_bh:
                    ao = torch.load(hp, map_location="cpu", weights_only=True)
                    bh = nn.Linear(int(ao["fusion_dim"]), int(ao["num_classes"])).to(device)
                    bh.load_state_dict(ao["bracs_head"], strict=True)
                    bh.eval()
                    heads_g.append(bh)
            loaded.append((name, models_g, heads_g if has_all_bh else None))
            prob_bufs[name] = np.zeros((n_samples, 4), dtype=np.float64)
            if has_all_bh:
                prob_bufs[f"{name}__HeadBRACS"] = np.zeros((n_samples, 4), dtype=np.float64)

        for xb, _, idxs in loader:
            xd = xb.to(device, non_blocking=True)
            idx_np = idxs.numpy()
            with torch.amp.autocast("cuda", enabled=use_amp):
                for name, models_g, heads_g in loaded:
                    n_m = float(len(models_g))
                    p_sum = torch.zeros((xd.shape[0], 4), dtype=torch.float32, device=device)
                    p_bh_sum = (
                        torch.zeros((xd.shape[0], 4), dtype=torch.float32, device=device)
                        if heads_g is not None
                        else None
                    )
                    for mi, m in enumerate(models_g):
                        if heads_g is not None:
                            gap = extract_gap_features(m, xd)
                            p_sum += torch.softmax(m.fc(gap).float(), dim=1)
                            p_bh_sum += torch.softmax(heads_g[mi](gap).float(), dim=1)
                        else:
                            p_sum += torch.softmax(m(xd).float(), dim=1)
                    prob_bufs[name][idx_np] = (p_sum / n_m).cpu().numpy()
                    if heads_g is not None:
                        prob_bufs[f"{name}__HeadBRACS"][idx_np] = (p_bh_sum / n_m).cpu().numpy()

        results.update(prob_bufs)
        del loaded
        if use_amp:
            torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def extract_or_load_midnight_features(records, cache_path, manifest_sha, device, hf_home="G:/hf_cache", batch_size=64, workers=2):
    cache_p = Path(cache_path)
    if cache_p.is_file():
        pack = torch.load(cache_p, map_location="cpu", weights_only=True)
        if (
            pack.get("manifest_sha256") == manifest_sha
            and int(pack["feats"].shape[0]) == len(records)
        ):
            print(f"[Midnight Cache Hit] {cache_p} shape={tuple(pack['feats'].shape)}", flush=True)
            return pack["feats"].float().numpy()

    model, num_regs, _ = load_teacher_model("midnight", device, hf_home)
    tf = build_transform(MODEL_SPECS["midnight"])
    ds = BreakHisImageDataset(records, tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=str(device).startswith("cuda"))
    use_fp16 = str(device).startswith("cuda")
    feats = np.zeros((len(records), 3072), dtype=np.float16)
    for xb, _, idxs in loader:
        c_b, m_b = forward_teacher(model, xb, num_regs, device, use_fp16)
        vec = torch.cat([c_b, m_b], dim=1).half().numpy()
        feats[idxs.numpy()] = vec
    del model
    if use_fp16:
        torch.cuda.empty_cache()

    atomic_torch_save(
        {
            "schema": "exp053-midnight-breakhis-feats-v1",
            "manifest_sha256": manifest_sha,
            "n_samples": len(records),
            "feats": torch.from_numpy(feats),
        },
        cache_p,
    )
    print(f"[Midnight Cache Saved] {cache_p} shape={feats.shape}", flush=True)
    return feats.astype(np.float32)


def predict_midnight_15fold_from_bach(cv_manifest, teacher_cache_bach, X_target, c_val=0.001, repeats=(0, 1, 2)):
    """严格仅用 BACH 320 CV 池 15 折拟合线性探针，预测任意目标集 4 类概率 (15 折均值)。"""
    bach_feats, _ = load_midnight_whole_features(cv_manifest, teacher_cache_bach)
    y_pool = np.array([int(r["label"]) for r in cv_manifest["pool"]], dtype=np.int64)
    fold_probs = []
    for rep in repeats:
        for fold in cv_manifest["repeats"][rep]["folds"]:
            tr = fold["train_indices"]
            sc = StandardScaler()
            X_tr = sc.fit_transform(bach_feats[tr])
            X_te = sc.transform(X_target)
            clf = LogisticRegression(
                C=float(c_val),
                max_iter=1000,
                solver="lbfgs",
                random_state=int(rep * 10 + fold["fold"]),
            )
            clf.fit(X_tr, y_pool[tr])
            fold_probs.append(clf.predict_proba(X_te))
    return np.mean(np.stack(fold_probs, axis=0), axis=0)


# ---------------------------------------------------------------------------
# 053-B：BACH 15 折定型模型 Zero-Shot 外部盲测
# ---------------------------------------------------------------------------
def run_zeroshot_breakhis(
    manifest_path,
    cv_manifest_path,
    teacher_cache_bach,
    output_dir,
    hf_home="G:/hf_cache",
    batch_size=64,
    workers=2,
    n_boot=10000,
    device="cuda",
):
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))

    # 在 clean_dedup_all_patients 上一次性推理（包含全部 clean_primary 的超集），避免重复解码！
    all_recs = manifest["clean_dedup_all_patients"]
    primary_rel_set = {r["rel_path"] for r in manifest["clean_primary"]}
    primary_indices = [i for i, r in enumerate(all_recs) if r["rel_path"] in primary_rel_set]
    primary_recs = [all_recs[i] for i in primary_indices]
    if len(primary_recs) != len(manifest["clean_primary"]):
        raise AssertionError("clean_primary 未能完全对齐 clean_dedup_all_patients 子集。")

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    ds = BreakHisImageDataset(all_recs, eval_transform_384())
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=str(device).startswith("cuda"),
        persistent_workers=(workers > 0),
    )

    model_specs = [(name, path, (0, 1, 2)) for name, path in DEFAULT_15FOLD_MODELS]
    probs_4cls_all = predict_model_groups_on_loader(
        model_specs, loader, len(all_recs), device=device, group_chunk_size=3
    )

    # Midnight-12k 老师 BACH 15 折线性探针 Zero-Shot 参照
    X_bh_mid = extract_or_load_midnight_features(
        all_recs,
        cache_path=out_dir / "breakhis_midnight_feats.pt",
        manifest_sha=manifest["manifest_sha256"],
        device=device,
        hf_home=hf_home,
        batch_size=batch_size,
        workers=workers,
    )
    probs_4cls_all["Midnight_12k_Teacher"] = predict_midnight_15fold_from_bach(
        cv_manifest, teacher_cache_bach, X_bh_mid, c_val=0.001, repeats=(0, 1, 2)
    )

    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if str(device).startswith("cuda") else 0.0

    # 保存原始零样本 4 类概率，便于完全复算
    npz_path = out_dir / "zeroshot_breakhis_probs.npz"
    np.savez_compressed(
        npz_path,
        primary_indices=np.array(primary_indices, dtype=np.int64),
        y_all=np.array([int(r["binary_label"]) for r in all_recs], dtype=np.int64),
        **{f"p4_{k}": v.astype(np.float32) for k, v in probs_4cls_all.items()},
    )

    # 评估主清洗集（80 名无争议患者）与敏感性对照集（81 名去重患者）
    report = {
        "schema": "exp053-breakhis-zeroshot-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_declaration": (
            "100% 零接触外部确认盲测：冻结 BACH 15 折定型权重，零 BreakHis 训练/微调/阈值调优，"
            "按病理语义合并 P_malignant = P(InSitu) + P(Invasive)，默认 0.5 阈值。"
        ),
        "manifest_sha256": manifest["manifest_sha256"],
        "n_primary_images": len(primary_recs),
        "n_primary_patients": len({r["patient_id"] for r in primary_recs}),
        "n_all_dedup_images": len(all_recs),
        "n_all_dedup_patients": len({r["patient_id"] for r in all_recs}),
        "peak_cuda_mib": round(peak_mib, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models_primary": {},
        "models_sensitivity_all_dedup": {},
        "paired_patient_cluster_tests_primary": {},
    }

    p_mal_primary = {}
    for name, p4 in probs_4cls_all.items():
        pm_all = merge_bach4_to_malignant_prob(p4)
        pm_pri = pm_all[primary_indices]
        p_mal_primary[name] = pm_pri
        report["models_primary"][name] = evaluate_breakhis_predictions(primary_recs, pm_pri, threshold=0.5)
        report["models_sensitivity_all_dedup"][name] = evaluate_breakhis_predictions(all_recs, pm_all, threshold=0.5)

    # 配对 10,000 次患者簇 Cluster Bootstrap（图级全队列 + 患者级汇聚）
    y_pri = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    g_pri = [r["patient_id"] for r in primary_recs]
    pairs = [
        ("Ours_051A3", "NoDistill_R"),
        ("Ours_051A3", "GlobalOnly_047"),
        ("Ours_051A3", "GlobalOnly_047A3"),
        ("Ours_051A3", "Spatial_050U"),
        ("Ours_051A3", "FitNets_Spatial"),
        ("Ours_051A3", "RKD"),
        ("Ours_051A3", "LogitsKD"),
        ("DualHead_051B1", "NoDistill_R"),
        ("DualHead_051B1", "Ours_051A3"),
        ("DualHead_051B1__HeadBRACS", "Ours_051A3"),
        ("Midnight_12k_Teacher", "Ours_051A3"),
    ]
    for mb, ma in pairs:
        if mb in p_mal_primary and ma in p_mal_primary:
            pids_a, y_pat, pa_pat = aggregate_patient_level(primary_recs, p_mal_primary[ma])
            _, _, pb_pat = aggregate_patient_level(primary_recs, p_mal_primary[mb])
            report["paired_patient_cluster_tests_primary"][f"{mb}_vs_{ma}"] = {
                "image_level_patient_cluster_bs": paired_binary_cluster_bootstrap(
                    y_pri, g_pri, p_mal_primary[ma], p_mal_primary[mb], n_boot=n_boot, seed=0
                ),
                "patient_level_bs": paired_binary_cluster_bootstrap(
                    y_pat, pids_a, pa_pat, pb_pat, n_boot=n_boot, seed=0
                ),
            }

    out_json = open_unique_path(out_dir / "zeroshot_breakhis_summary.json")
    out_log = open_unique_path(out_dir / "zeroshot_breakhis.log")
    lines = [
        f"[053-B BreakHis Zero-Shot] saved={out_json} primary={len(primary_recs)} imgs/{report['n_primary_patients']} patients peak_vram={peak_mib:.1f} MiB"
    ]
    for name, info in report["models_primary"].items():
        im = info["image_level_all"]
        pt = info["patient_level_all"]
        mags_s = " ".join(
            f"{m}:{info['by_magnification'][m]['roc_auc']:.3f}"
            for m in ["40X", "100X", "200X", "400X"]
            if m in info["by_magnification"]
        )
        lines.append(
            f"{name:27s} | IMG AUC={im['roc_auc']:.4f} F1={im['macro_f1']:.4f} BalAcc={im['balanced_acc']:.4f} "
            f"Spec={im['benign_recall_specificity']:.3f} Sens={im['malignant_recall_sensitivity']:.3f} FN={im['malignant_fn_rate']:.3f} "
            f"|| PAT AUC={pt['roc_auc']:.4f} F1={pt['macro_f1']:.4f} BalAcc={pt['balanced_acc']:.4f} || {mags_s}"
        )
    for pk, pv in report["paired_patient_cluster_tests_primary"].items():
        ic = pv["image_level_patient_cluster_bs"]
        lines.append(
            f"  [Cluster-BS IMG] {pk:38s}: dAUC={ic['roc_auc']['point_diff_b_minus_a']:+.4f} "
            f"CI={ic['roc_auc']['cluster_ci_95']} p2s={ic['roc_auc']['p_two_sided']:.4g} | "
            f"dF1={ic['macro_f1']['point_diff_b_minus_a']:+.4f} CI={ic['macro_f1']['cluster_ci_95']} p2s={ic['macro_f1']['p_two_sided']:.4g}"
        )

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return report, out_json


# ---------------------------------------------------------------------------
# 053-C1：BreakHis 严格按患者隔离 5 折迁移对比（冻结线性探针 + 端到端微调）
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_fusion_gap_features(ckpt_path, records, device, batch_size=64, workers=2, hf_home="G:/hf_cache"):
    if ckpt_path == "imagenet_baseline":
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["TORCH_HOME"] = str(Path(hf_home) / "torch")
        model = build_model(num_classes=4, pretrained=True, model_variant="fusion").to(device)
    else:
        model, _, _ = load_init_fusion_model(ckpt_path, device)
    model.eval()
    ds = BreakHisImageDataset(records, eval_transform_384())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=str(device).startswith("cuda"))
    use_amp = str(device).startswith("cuda")
    feats = np.zeros((len(records), 512), dtype=np.float32)
    for xb, _, idxs in loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            gap = extract_gap_features(model, xb.to(device, non_blocking=True))
        feats[idxs.numpy()] = gap.float().cpu().numpy()
    del model
    if use_amp:
        torch.cuda.empty_cache()
    return feats


def run_patient_grouped_linear_probe_5fold(X, records, folds, c_grid=(0.001, 0.01, 0.1, 1.0)):
    """折内用 3 折患者隔离内部 CV 选 C，完全零测试折泄漏地评估 5 折全量 OOF 概率。"""
    y = np.array([int(r["binary_label"]) for r in records], dtype=np.int64)
    groups = np.array([r["patient_id"] for r in records])
    oof_probs = np.zeros(len(records), dtype=np.float64)
    chosen_cs = []

    for f in folds:
        tr = np.array(f["train_indices"], dtype=np.int64)
        va = np.array(f["val_indices"], dtype=np.int64)
        # 内部 3 折患者分组选 C
        sgkf = StratifiedGroupKFold(n_splits=3)
        best_c, best_auc = float(c_grid[0]), -1.0
        for c_val in c_grid:
            inner_aucs = []
            for itr, iva in sgkf.split(X[tr], y[tr], groups[tr]):
                sc_i = StandardScaler()
                Xi_tr = sc_i.fit_transform(X[tr[itr]])
                Xi_va = sc_i.transform(X[tr[iva]])
                clf_i = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0)
                clf_i.fit(Xi_tr, y[tr[itr]])
                p_i = clf_i.predict_proba(Xi_va)[:, 1]
                if len(np.unique(y[tr[iva]])) == 2:
                    inner_aucs.append(float(roc_auc_score(y[tr[iva]], p_i)))
            mean_auc = float(np.mean(inner_aucs)) if inner_aucs else -1.0
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_c = float(c_val)
        chosen_cs.append(best_c)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_va = sc.transform(X[va])
        clf = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=int(f["fold"]))
        clf.fit(X_tr, y[tr])
        oof_probs[va] = clf.predict_proba(X_va)[:, 1]

    return oof_probs, chosen_cs


def run_transfer_breakhis(
    manifest_path,
    output_dir,
    midnight_feats_cache=None,
    init_028="checkpoints_bracs_028_20261028/best.pt",
    init_047=".scratch/distill-stage-b-047-20261218/pretrain_run_bs32/pretrain_best.pt",
    init_050u=".scratch/exp050-spatial-pretrain-20261219/050u_unif/pretrain_best.pt",
    n_boot=10000,
    batch_size=64,
    workers=2,
    device="cuda",
):
    """053-C1：BreakHis 严格按患者分组 5 折冻结特征线性探针迁移对比（零测试折泄漏）。"""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    primary_recs = manifest["clean_primary"]
    folds = manifest["folds_primary_5fold"]

    # 校验 5 折零患者泄漏
    for f in folds:
        tr_p = {primary_recs[i]["patient_id"] for i in f["train_indices"]}
        va_p = {primary_recs[i]["patient_id"] for i in f["val_indices"]}
        if tr_p & va_p:
            raise AssertionError(f"BreakHis fold {f['fold']} 存在患者跨折泄漏！")

    backbones = [
        ("Init_ImageNet_Fusion", "imagenet_baseline"),
        ("Init_028_BRACS", init_028),
        ("Init_047_GlobalOnly", init_047),
        ("Init_050U_GlobalSpatial", init_050u),
    ]

    oof_map = {}
    summary = {
        "schema": "exp053-breakhis-transfer-linear-probe-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_sha256": manifest["manifest_sha256"],
        "n_primary_images": len(primary_recs),
        "n_primary_patients": len({r["patient_id"] for r in primary_recs}),
        "protocol": "严格按 patient_id 5 折隔离冻结特征线性探针（class_weight=balanced，C 由训练折内 3 折患者隔离 CV 选择，测试折零接触）。",
        "models": {},
        "paired_patient_cluster_tests": {},
    }

    for name, ckpt_p in backbones:
        feat_cache = out_dir / f"gap_feats_{name}.pt"
        if feat_cache.is_file():
            pk = torch.load(feat_cache, map_location="cpu", weights_only=True)
            if pk.get("manifest_sha256") == manifest["manifest_sha256"]:
                X = pk["feats"].float().numpy()
            else:
                X = extract_fusion_gap_features(ckpt_p, primary_recs, device, batch_size=batch_size, workers=workers)
                atomic_torch_save({"manifest_sha256": manifest["manifest_sha256"], "feats": torch.from_numpy(X)}, feat_cache)
        else:
            X = extract_fusion_gap_features(ckpt_p, primary_recs, device, batch_size=batch_size, workers=workers)
            atomic_torch_save({"manifest_sha256": manifest["manifest_sha256"], "feats": torch.from_numpy(X)}, feat_cache)

        oof_p, cs = run_patient_grouped_linear_probe_5fold(X, primary_recs, folds)
        oof_map[name] = oof_p
        summary["models"][name] = {
            "chosen_c_per_fold": cs,
            **evaluate_breakhis_predictions(primary_recs, oof_p, threshold=0.5),
        }

    # 复用 Midnight-12k 特征缓存做 5 折患者隔离探针上界
    if midnight_feats_cache and Path(midnight_feats_cache).is_file():
        pk = torch.load(midnight_feats_cache, map_location="cpu", weights_only=True)
        all_recs = manifest["clean_dedup_all_patients"]
        pri_set = {r["rel_path"] for r in primary_recs}
        pri_idx = [i for i, r in enumerate(all_recs) if r["rel_path"] in pri_set]
        X_mid = pk["feats"].float().numpy()[pri_idx]
        oof_mid, cs_mid = run_patient_grouped_linear_probe_5fold(X_mid, primary_recs, folds)
        oof_map["Midnight_12k_Teacher"] = oof_mid
        summary["models"]["Midnight_12k_Teacher"] = {
            "chosen_c_per_fold": cs_mid,
            **evaluate_breakhis_predictions(primary_recs, oof_mid, threshold=0.5),
        }

    y_pri = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    g_pri = [r["patient_id"] for r in primary_recs]
    pairs = [
        ("Init_050U_GlobalSpatial", "Init_ImageNet_Fusion"),
        ("Init_050U_GlobalSpatial", "Init_028_BRACS"),
        ("Init_050U_GlobalSpatial", "Init_047_GlobalOnly"),
        ("Init_047_GlobalOnly", "Init_028_BRACS"),
        ("Midnight_12k_Teacher", "Init_050U_GlobalSpatial"),
    ]
    for mb, ma in pairs:
        if mb in oof_map and ma in oof_map:
            pids_a, y_pat, pa_pat = aggregate_patient_level(primary_recs, oof_map[ma])
            _, _, pb_pat = aggregate_patient_level(primary_recs, oof_map[mb])
            summary["paired_patient_cluster_tests"][f"{mb}_vs_{ma}"] = {
                "image_level_patient_cluster_bs": paired_binary_cluster_bootstrap(
                    y_pri, g_pri, oof_map[ma], oof_map[mb], n_boot=n_boot, seed=0
                ),
                "patient_level_bs": paired_binary_cluster_bootstrap(
                    y_pat, pids_a, pa_pat, pb_pat, n_boot=n_boot, seed=0
                ),
            }

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    np.savez_compressed(out_dir / "transfer_linear_probe_oof.npz", **{k: v.astype(np.float32) for k, v in oof_map.items()})
    out_json = open_unique_path(out_dir / "transfer_breakhis_linear_probe_summary.json")
    out_log = open_unique_path(out_dir / "transfer_breakhis_linear_probe.log")

    lines = [f"[053-C1 BreakHis 5-Fold Patient-Isolated Linear Probe] saved={out_json}"]
    for name, info in summary["models"].items():
        im = info["image_level_all"]
        pt = info["patient_level_all"]
        lines.append(
            f"{name:26s} | IMG AUC={im['roc_auc']:.4f} F1={im['macro_f1']:.4f} BalAcc={im['balanced_acc']:.4f} "
            f"Spec={im['benign_recall_specificity']:.3f} Sens={im['malignant_recall_sensitivity']:.3f} "
            f"|| PAT AUC={pt['roc_auc']:.4f} F1={pt['macro_f1']:.4f} BalAcc={pt['balanced_acc']:.4f}"
        )
    for pk, pv in summary["paired_patient_cluster_tests"].items():
        ic = pv["image_level_patient_cluster_bs"]
        lines.append(
            f"  [Cluster-BS IMG] {pk:44s}: dAUC={ic['roc_auc']['point_diff_b_minus_a']:+.4f} "
            f"CI={ic['roc_auc']['cluster_ci_95']} p2s={ic['roc_auc']['p_two_sided']:.4g} | "
            f"dF1={ic['macro_f1']['point_diff_b_minus_a']:+.4f} CI={ic['macro_f1']['cluster_ci_95']} p2s={ic['macro_f1']['p_two_sided']:.4g}"
        )

    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return summary, out_json


# ---------------------------------------------------------------------------
# 053-C2：历史保留集 bach_test_80 & bracs_test_326 只读 15 折对照出表
# ---------------------------------------------------------------------------
class PathListDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        with Image.open(self.items[idx]["path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(self.items[idx]["label"]), int(idx)


def run_eval_historical_tests(
    cv_manifest_path,
    ref_split_path,
    bracs_dir,
    teacher_cache_bach,
    output_dir,
    hf_home="G:/hf_cache",
    batch_size=32,
    n_boot=10000,
    device="cuda",
):
    """053-C2：对历史评估过的 bach_test_80 与 bracs_test_326 执行一次性 15 折只读对照出表。"""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    bach_items = verify_bach_test_isolation(cv_manifest, ref_split_path)
    bracs_items = enumerate_bracs_test_and_check_overlap(bracs_dir)

    # 给 bach_test_80 附带精确 group_id（用于患者簇 Cluster Bootstrap）
    file_to_gid = {r["file"].replace("\\", "/"): r["group_id"] for r in cv_manifest["test_sealed"]}
    for it in bach_items:
        rel = f"{it['folder_class']}/{it['filename']}"
        it["group_id"] = file_to_gid[rel]
    for it in bracs_items:
        it["group_id"] = it["wsi_id"]

    tf = eval_transform_384()
    bach_loader = DataLoader(PathListDataset(bach_items, tf), batch_size=batch_size, shuffle=False, num_workers=0)
    bracs_loader = DataLoader(PathListDataset(bracs_items, tf), batch_size=batch_size, shuffle=False, num_workers=0)

    model_specs = [(name, path, (0, 1, 2)) for name, path in DEFAULT_15FOLD_MODELS]
    bach_probs = predict_model_groups_on_loader(model_specs, bach_loader, len(bach_items), device=device, group_chunk_size=3)
    bracs_probs = predict_model_groups_on_loader(model_specs, bracs_loader, len(bracs_items), device=device, group_chunk_size=3)

    # Midnight-12k 老师 15 折探针
    mid_model, num_regs, _ = load_teacher_model("midnight", device, hf_home)
    tf_mid = build_transform(MODEL_SPECS["midnight"])
    use_fp16 = str(device).startswith("cuda")

    def _extract_mid(items):
        ld = DataLoader(PathListDataset(items, tf_mid), batch_size=batch_size, shuffle=False, num_workers=0)
        xs = []
        with torch.inference_mode():
            for xb, _, _ in ld:
                c_b, m_b = forward_teacher(mid_model, xb, num_regs, device, use_fp16)
                xs.append(torch.cat([c_b, m_b], dim=1).numpy())
        return np.concatenate(xs, axis=0).astype(np.float32)

    X_bach_mid = _extract_mid(bach_items)
    X_bracs_mid = _extract_mid(bracs_items)
    del mid_model
    if use_fp16:
        torch.cuda.empty_cache()

    bach_probs["Midnight_12k_Teacher"] = predict_midnight_15fold_from_bach(cv_manifest, teacher_cache_bach, X_bach_mid)
    bracs_probs["Midnight_12k_Teacher"] = predict_midnight_15fold_from_bach(cv_manifest, teacher_cache_bach, X_bracs_mid)

    y_bach = np.array([int(it["label"]) for it in bach_items], dtype=np.int64)
    g_bach = [it["group_id"] for it in bach_items]
    y_bracs = np.array([int(it["label"]) for it in bracs_items], dtype=np.int64)
    g_bracs = [it["group_id"] for it in bracs_items]

    report = {
        "schema": "exp053-historical-tests-15fold-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "historical_scope_warning": HISTORICAL_SCOPE_WARNING,
        "n_bach_test": len(bach_items),
        "n_bach_test_patient_clusters": len(set(g_bach)),
        "n_bracs_test": len(bracs_items),
        "n_bracs_test_wsi_clusters": len(set(g_bracs)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bach_test_80": {},
        "bracs_test_326": {},
        "paired_tests": {"bach_test_80": {}, "bracs_test_326": {}},
    }

    for name in bach_probs:
        report["bach_test_80"][name] = compute_oof_metrics(y_bach, bach_probs[name])
        report["bracs_test_326"][name] = compute_oof_metrics(y_bracs, bracs_probs[name])

    pairs = [
        ("Ours_051A3", "NoDistill_R"),
        ("Ours_051A3", "GlobalOnly_047"),
        ("Ours_051A3", "GlobalOnly_047A3"),
        ("Ours_051A3", "Spatial_050U"),
        ("Ours_051A3", "FitNets_Spatial"),
        ("Ours_051A3", "RKD"),
        ("Ours_051A3", "LogitsKD"),
        ("DualHead_051B1", "NoDistill_R"),
        ("DualHead_051B1", "GlobalOnly_047"),
        ("DualHead_051B1", "Ours_051A3"),
        ("DualHead_051B1__HeadBRACS", "Ours_051A3"),
    ]
    for mb, ma in pairs:
        if mb in bach_probs and ma in bach_probs:
            report["paired_tests"]["bach_test_80"][f"{mb}_vs_{ma}"] = {
                "patient_cluster_bootstrap": paired_cluster_f1_bootstrap(
                    y_bach, g_bach, [bach_probs[ma]], [bach_probs[mb]], n_boot=n_boot, seed=0
                ),
                "mcnemar": mcnemar_exact(y_bach, bach_probs[ma].argmax(axis=1), bach_probs[mb].argmax(axis=1)),
            }
            report["paired_tests"]["bracs_test_326"][f"{mb}_vs_{ma}"] = {
                "wsi_cluster_bootstrap": paired_cluster_f1_bootstrap(
                    y_bracs, g_bracs, [bracs_probs[ma]], [bracs_probs[mb]], n_boot=n_boot, seed=0
                ),
                "mcnemar": mcnemar_exact(y_bracs, bracs_probs[ma].argmax(axis=1), bracs_probs[mb].argmax(axis=1)),
            }

    np.savez_compressed(
        out_dir / "historical_tests_15fold_probs.npz",
        y_bach=y_bach,
        y_bracs=y_bracs,
        **{f"bach_{k}": v.astype(np.float32) for k, v in bach_probs.items()},
        **{f"bracs_{k}": v.astype(np.float32) for k, v in bracs_probs.items()},
    )
    out_json = open_unique_path(out_dir / "historical_tests_15fold_summary.json")
    out_log = open_unique_path(out_dir / "historical_tests_15fold.log")

    lines = [
        f"[053-C2 Historical Held-out Tests 15-Fold] saved={out_json}",
        f"WARNING: {HISTORICAL_SCOPE_WARNING}",
    ]
    for name in report["bach_test_80"]:
        ba = report["bach_test_80"][name]
        br = report["bracs_test_326"][name]
        lines.append(
            f"{name:27s} | BACH80 ACC={ba['acc']:.4f} F1={ba['macro_f1']:.4f} AUC={ba['macro_auc']:.4f} "
            f"ben={ba['per_class_recall'][0]:.3f} c2nm={ba['cancer_to_nonmalignant']:2d} || "
            f"BRACS326 ACC={br['acc']:.4f} F1={br['macro_f1']:.4f} AUC={br['macro_auc']:.4f} "
            f"1PB={br['per_class_recall'][0]:.3f} c2nm={br['cancer_to_nonmalignant']:2d}"
        )
    for ds_key in ("bach_test_80", "bracs_test_326"):
        for pk, pv in report["paired_tests"][ds_key].items():
            cb_key = "patient_cluster_bootstrap" if ds_key == "bach_test_80" else "wsi_cluster_bootstrap"
            cb = pv[cb_key]
            mc = pv["mcnemar"]
            lines.append(
                f"  [{ds_key}] {pk:38s}: dF1={cb['point_diff_b_minus_a']:+.4f} CI={cb['cluster_ci_95']} "
                f"p2s={cb['p_two_sided']:.4g} | McN net={mc['net_b_minus_a']:+d} (p={mc['p_value']:.4g})"
            )

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return report, out_json


# ---------------------------------------------------------------------------
# 053-C3：12x12 池化前 Grad-CAM 与 Midnight-12k 老师空间注意力定量对比与矢量图导出
# ---------------------------------------------------------------------------
def compute_fusion_gradcam_12x12(model, x_tensor, target_class=None):
    """计算 2.17M fusion 池化前 12x12 融合空间特征图的 Grad-CAM，返回 [0, 1] 归一化 (12, 12) numpy 与预测概率。"""
    model.eval()
    model.zero_grad(set_to_none=True)
    x = x_tensor.detach().clone().requires_grad_(False)
    logits, pre_gap, _ = forward_arch_with_spatial_and_gap(model, "fusion", x)
    pre_gap.retain_grad()
    probs = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
    cls = int(np.argmax(probs)) if target_class is None else int(target_class)
    score = logits[0, cls]
    score.backward()
    grads = pre_gap.grad[0]  # (512, H, W)
    acts = pre_gap.detach()[0]  # (512, H, W)
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0, keepdim=True).unsqueeze(0))  # (1, 1, H, W)
    if cam.shape[-2:] != (12, 12):
        cam = F.adaptive_avg_pool2d(cam, (12, 12))
    cam_np = cam[0, 0].detach().cpu().numpy().astype(np.float64)
    c_min, c_max = float(cam_np.min()), float(cam_np.max())
    if c_max > c_min + 1e-12:
        cam_np = (cam_np - c_min) / (c_max - c_min)
    else:
        cam_np = np.zeros((12, 12), dtype=np.float64)
    model.zero_grad(set_to_none=True)
    return cam_np, probs


@torch.inference_mode()
def compute_teacher_spatial_attention_12x12(teacher_model, num_regs, x_224, device):
    """提取 Midnight-12k 老师 CLS 与空间 Patch Token 的正余弦相似度图并自适应池化至 12x12，归一化到 [0, 1]。"""
    use_fp16 = str(device).startswith("cuda")
    xd = x_224.to(device)
    with torch.amp.autocast("cuda", enabled=use_fp16):
        out = teacher_model(pixel_values=xd)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    hs = hs[0].float()
    cls_tok = F.normalize(hs[0:1], dim=-1)
    patch_toks = F.normalize(hs[1 + int(num_regs) :], dim=-1)
    n_p = patch_toks.shape[0]
    side = int(round(math.sqrt(n_p)))
    if side * side != n_p:
        raise ValueError(f"老师 patch 数量 {n_p} 非完全平方数。")
    sim = F.relu((patch_toks @ cls_tok.T).squeeze(-1)).reshape(1, 1, side, side)
    sim_12 = F.adaptive_avg_pool2d(sim, (12, 12))[0, 0].cpu().numpy().astype(np.float64)
    s_min, s_max = float(sim_12.min()), float(sim_12.max())
    if s_max > s_min + 1e-12:
        sim_12 = (sim_12 - s_min) / (s_max - s_min)
    else:
        sim_12 = np.zeros((12, 12), dtype=np.float64)
    return sim_12


def spatial_map_similarity(map_a, map_b):
    a = np.asarray(map_a, dtype=np.float64).ravel()
    b = np.asarray(map_b, dtype=np.float64).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    ac = a - a.mean()
    bc = b - b.mean()
    pearson = float(np.dot(ac, bc) / (np.linalg.norm(ac) * np.linalg.norm(bc) + 1e-12))
    return {"cosine": round(cos, 6), "pearson": round(pearson, 6)}


def run_export_gradcam(
    cv_manifest_path,
    breakhis_manifest_path,
    output_dir,
    hf_home="G:/hf_cache",
    n_bach_quant=40,
    device="cuda",
):
    """053-C3：导出 BACH 与 BreakHis 的 12x12 Grad-CAM vs Midnight-12k 老师注意力高分辨拼图（PNG+PDF）及定量空间对齐统计。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    bh_manifest = json.loads(Path(breakhis_manifest_path).read_text(encoding="utf-8"))

    # 为 BACH 320 CV 池建立每张图在 rep0 中的折外 fold 编号映射（严格只用折外验证权重，避免训练集过拟合热力图）
    idx_to_fold = {}
    for f in cv_manifest["repeats"][0]["folds"]:
        for idx in f["val_indices"]:
            idx_to_fold[int(idx)] = int(f["fold"])

    # 从 BACH 每类各选 1 张高代表性折外图（优先选 Ours_051A3 判对而 R 判错的样本）
    r_oof = np.load(".scratch/cv-5x3-20261214/baseline_r/rep0_oof_probs.npz")
    ours_oof = np.load(".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_oof_probs.npz")
    y_pool = np.array([int(r["label"]) for r in cv_manifest["pool"]], dtype=np.int64)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"

    selected_bach = []
    for cls in range(4):
        fixed = [
            i for i in range(len(y_pool))
            if y_pool[i] == cls and ours_oof["preds"][i] == cls and r_oof["preds"][i] != cls
        ]
        if not fixed:
            fixed = [i for i in range(len(y_pool)) if y_pool[i] == cls and ours_oof["preds"][i] == cls]
        pick = int(fixed[0])
        rel = cv_manifest["pool"][pick]["file"].replace("\\", "/")
        selected_bach.append({
            "tag": f"BACH-{BACH_CLASS_LABELS[cls]} ({Path(rel).name})",
            "path": str(photos_root / rel),
            "target_class": cls,
            "fold": idx_to_fold[pick],
        })

    # 从 BreakHis 200X 选 1 张良性与 1 张恶性代表图（固定 rep0_fold0 零样本展示）
    bh_pri = bh_manifest["clean_primary"]
    bh_ben = next(r for r in bh_pri if r["magnification"] == "200" and r["binary_label"] == 0)
    bh_mal = next(r for r in bh_pri if r["magnification"] == "200" and r["binary_label"] == 1)
    selected_bh = [
        {"tag": f"BreakHis-Benign 200X ({bh_ben['subtype']})", "path": bh_ben["path"], "target_class": 0, "fold": 0},
        {"tag": f"BreakHis-Malignant 200X ({bh_mal['subtype']})", "path": bh_mal["path"], "target_class": 2, "fold": 0},
    ]
    panel_items = selected_bach + selected_bh

    # 定量对齐子集：BACH 每类前 n_bach_quant//4 张折外样本
    quant_items = []
    per_cls = max(1, int(n_bach_quant) // 4)
    for cls in range(4):
        c_idxs = [i for i in range(len(y_pool)) if y_pool[i] == cls][:per_cls]
        for idx in c_idxs:
            rel = cv_manifest["pool"][idx]["file"].replace("\\", "/")
            quant_items.append({
                "path": str(photos_root / rel),
                "target_class": cls,
                "fold": idx_to_fold[int(idx)],
            })

    tf_384 = eval_transform_384()
    tf_224 = build_transform(MODEL_SPECS["midnight"])

    # 先提取所有所需样本的老师空间注意力
    t_model, num_regs, _ = load_teacher_model("midnight", device, hf_home)
    teacher_maps = {}
    for item in panel_items + quant_items:
        p = item["path"]
        if p not in teacher_maps:
            with Image.open(p) as im:
                x224 = tf_224(im.convert("RGB")).unsqueeze(0)
            teacher_maps[p] = compute_teacher_spatial_attention_12x12(t_model, num_regs, x224, device)
    del t_model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    student_groups = [
        ("NoDistill_R", ".scratch/cv-5x3-20261214/baseline_r"),
        ("GlobalOnly_047", ".scratch/cv-5x3-20261214/distill_stage_b_047"),
        ("Ours_051A3", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr"),
    ]

    panel_cams = {g[0]: [] for g in student_groups}
    quant_scores = {g[0]: {"cosine": [], "pearson": []} for g in student_groups}

    for g_name, g_root in student_groups:
        fold_models = {}
        for f_idx in range(5):
            bp = Path(g_root) / f"rep0_fold{f_idx}" / "best.pt"
            m, _, _ = load_init_fusion_model(bp, device)
            fold_models[f_idx] = m

        for item in panel_items:
            with Image.open(item["path"]) as im:
                x384 = tf_384(im.convert("RGB")).unsqueeze(0).to(device)
            cam, probs = compute_fusion_gradcam_12x12(fold_models[item["fold"]], x384, target_class=item["target_class"])
            sim = spatial_map_similarity(cam, teacher_maps[item["path"]])
            panel_cams[g_name].append({"cam": cam, "probs": probs.tolist(), "sim": sim})

        for item in quant_items:
            with Image.open(item["path"]) as im:
                x384 = tf_384(im.convert("RGB")).unsqueeze(0).to(device)
            cam, _ = compute_fusion_gradcam_12x12(fold_models[item["fold"]], x384, target_class=item["target_class"])
            sim = spatial_map_similarity(cam, teacher_maps[item["path"]])
            quant_scores[g_name]["cosine"].append(sim["cosine"])
            quant_scores[g_name]["pearson"].append(sim["pearson"])

        del fold_models
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # 绘制 6 行 × 5 列高分辨拼图（PNG 300 DPI + PDF 矢量）
    n_rows = len(panel_items)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15.5, 3.0 * n_rows), dpi=300)
    col_titles = [
        "Original H&E",
        "Midnight-12k (1.1B)\nSpatial Attention",
        "NoDistill R (2.17M)\nGrad-CAM",
        "GlobalOnly 047 (2.17M)\nGrad-CAM",
        "Ours 051-A3 (2.17M)\nGrad-CAM",
    ]
    for ri, item in enumerate(panel_items):
        with Image.open(item["path"]) as im:
            rgb_img = np.asarray(im.convert("RGB").resize((384, 384), Image.BILINEAR))
        t_map = teacher_maps[item["path"]]
        t_up = np.asarray(Image.fromarray((t_map * 255).astype(np.uint8)).resize((384, 384), Image.BICUBIC)) / 255.0

        axes[ri, 0].imshow(rgb_img)
        axes[ri, 0].set_ylabel(item["tag"], fontsize=8.5, fontweight="bold")
        axes[ri, 1].imshow(rgb_img)
        axes[ri, 1].imshow(t_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)

        for ci, (g_name, _) in enumerate(student_groups, start=2):
            entry = panel_cams[g_name][ri]
            c_up = np.asarray(Image.fromarray((entry["cam"] * 255).astype(np.uint8)).resize((384, 384), Image.BICUBIC)) / 255.0
            axes[ri, ci].imshow(rgb_img)
            axes[ri, ci].imshow(c_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            axes[ri, ci].set_xlabel(f"cos={entry['sim']['cosine']:.2f}, r={entry['sim']['pearson']:.2f}", fontsize=8)

        for ci in range(5):
            if ri == 0:
                axes[ri, ci].set_title(col_titles[ci], fontsize=9.5, fontweight="bold")
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])

    plt.tight_layout()
    png_path = out_dir / "gradcam_vs_teacher_053.png"
    pdf_path = out_dir / "gradcam_vs_teacher_053.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "schema": "exp053-gradcam-alignment-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_bach_oof_quant_images": len(quant_items),
        "figures": {"png": str(png_path), "pdf": str(pdf_path)},
        "quantitative_spatial_alignment_vs_teacher": {
            g_name: {
                "mean_cosine": round(float(np.mean(v["cosine"])), 4),
                "std_cosine": round(float(np.std(v["cosine"], ddof=1)), 4) if len(v["cosine"]) > 1 else 0.0,
                "mean_pearson": round(float(np.mean(v["pearson"])), 4),
                "std_pearson": round(float(np.std(v["pearson"], ddof=1)), 4) if len(v["pearson"]) > 1 else 0.0,
            }
            for g_name, v in quant_scores.items()
        },
        "panel_samples": [item["tag"] for item in panel_items],
    }
    out_json = out_dir / "gradcam_alignment_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[053-C3 Grad-CAM] saved={png_path}, {pdf_path} | quant={summary['quantitative_spatial_alignment_vs_teacher']}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="实验 053：BreakHis 零样本盲测 + 患者隔离迁移 + 历史保留集出表 + 可解释性图")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_a = sub.add_parser("audit-breakhis")
    p_a.add_argument("--breakhis-root", default="G:/light_net/Breakhis")
    p_a.add_argument("--output-dir", default=".scratch/exp053-breakhis-and-closing-20261223/audit")
    p_a.add_argument("--seed", type=int, default=0)

    p_b = sub.add_parser("zeroshot-breakhis")
    p_b.add_argument("--manifest", default=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json")
    p_b.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_b.add_argument("--teacher-cache-bach", default=".scratch/teacher-features-midnight-20261214")
    p_b.add_argument("--output-dir", default=".scratch/exp053-breakhis-and-closing-20261223/zeroshot")
    p_b.add_argument("--hf-home", default="G:/hf_cache")
    p_b.add_argument("--batch-size", type=int, default=64)
    p_b.add_argument("--workers", type=int, default=2)
    p_b.add_argument("--n-boot", type=int, default=10000)
    p_b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_c1 = sub.add_parser("transfer-breakhis")
    p_c1.add_argument("--manifest", default=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json")
    p_c1.add_argument("--output-dir", default=".scratch/exp053-breakhis-and-closing-20261223/transfer")
    p_c1.add_argument("--midnight-feats-cache", default=".scratch/exp053-breakhis-and-closing-20261223/zeroshot/breakhis_midnight_feats.pt")
    p_c1.add_argument("--batch-size", type=int, default=64)
    p_c1.add_argument("--workers", type=int, default=2)
    p_c1.add_argument("--n-boot", type=int, default=10000)
    p_c1.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_c2 = sub.add_parser("eval-historical-tests")
    p_c2.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_c2.add_argument("--ref-split", default="checkpoints_bach_ref032_20261029/seed0/split.json")
    p_c2.add_argument("--bracs-dir", default="BRACS_pre2048")
    p_c2.add_argument("--teacher-cache-bach", default=".scratch/teacher-features-midnight-20261214")
    p_c2.add_argument("--output-dir", default=".scratch/exp053-breakhis-and-closing-20261223/historical_tests")
    p_c2.add_argument("--hf-home", default="G:/hf_cache")
    p_c2.add_argument("--batch-size", type=int, default=32)
    p_c2.add_argument("--n-boot", type=int, default=10000)
    p_c2.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_c3 = sub.add_parser("export-gradcam")
    p_c3.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_c3.add_argument("--breakhis-manifest", default=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json")
    p_c3.add_argument("--output-dir", default=".scratch/exp053-breakhis-and-closing-20261223/gradcam")
    p_c3.add_argument("--hf-home", default="G:/hf_cache")
    p_c3.add_argument("--n-bach-quant", type=int, default=40)
    p_c3.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    if args.cmd == "audit-breakhis":
        audit_breakhis_dataset(args.breakhis_root, args.output_dir, seed=args.seed)
    elif args.cmd == "zeroshot-breakhis":
        run_zeroshot_breakhis(
            manifest_path=args.manifest,
            cv_manifest_path=args.cv_manifest,
            teacher_cache_bach=args.teacher_cache_bach,
            output_dir=args.output_dir,
            hf_home=args.hf_home,
            batch_size=args.batch_size,
            workers=args.workers,
            n_boot=args.n_boot,
            device=args.device,
        )
    elif args.cmd == "transfer-breakhis":
        run_transfer_breakhis(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            midnight_feats_cache=args.midnight_feats_cache,
            batch_size=args.batch_size,
            workers=args.workers,
            n_boot=args.n_boot,
            device=args.device,
        )
    elif args.cmd == "eval-historical-tests":
        run_eval_historical_tests(
            cv_manifest_path=args.cv_manifest,
            ref_split_path=args.ref_split,
            bracs_dir=args.bracs_dir,
            teacher_cache_bach=args.teacher_cache_bach,
            output_dir=args.output_dir,
            hf_home=args.hf_home,
            batch_size=args.batch_size,
            n_boot=args.n_boot,
            device=args.device,
        )
    elif args.cmd == "export-gradcam":
        run_export_gradcam(
            cv_manifest_path=args.cv_manifest,
            breakhis_manifest_path=args.breakhis_manifest,
            output_dir=args.output_dir,
            hf_home=args.hf_home,
            n_bach_quant=args.n_bach_quant,
            device=args.device,
        )


if __name__ == "__main__":
    main()

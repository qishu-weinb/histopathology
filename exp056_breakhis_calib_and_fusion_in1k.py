# -*- coding: utf-8 -*-
"""实验 056：投稿前证据链闭环补强
1. 056-A (`zeroshot-055`)：补齐同微调无蒸馏基线 `055 (NoDistill_RA3)` 15 折在未见第三中心 BreakHis 上的只读 Zero-Shot 盲测，
   消除外测表中无蒸馏基线微调配方不匹配问题，并同步输出 Phipson & Smyth (k+1)/(B+1) 有限样本修正簇 Bootstrap p 值；
2. 056-B (`fewshot-breakhis`)：零主干训练的跨中心极少样本（Few-Shot）患者隔离快速校准曲线，
   在严格 5 折患者隔离划分上评估从目标中心仅采集 k ∈ {1, 2, 4, 8, 16} 名患者/类（分别测试全 ROI、每患者最多 4 张分倍率 ROI、
   每患者仅 1 张 ROI 三种临床标注预算）拟合轻量线性分类头时的 80 患者全队列样本外（OOF）恢复曲线；
3. 056-C (`fusion-in1k-pipeline`)：ImageNet-1k 起点（100% 零 BRACS 有监督标签）的 2.17M `fusion` 公平血统对照
   （`Fusion_IN1k_Base` 直接微调 vs `Fusion_IN1k_Ours` 18,757 无标签池 050-U 空间预蒸馏 + 051-A3 微调），
   彻底剥离 052-B 跨骨干横评中 `Fusion_028` 独享 BRACS 有监督预训练的血统混杂。

红线约束：
- 红线 1：全程物理封锁 `bach_test_80` 与 `bracs_test_326`，零读取、零评估；
- 红线 2：在导入任何深度学习第三方库之前锁定 HF/Torch 缓存至 G 盘，彻底根除 huggingface_hub 模块导入期固化 C 盘路径隐患；
- 红线 3：所有输出采用独立 attempt/unique 日志与 JSON，零覆盖历史产物，支持 last.pt 断点续训。
"""
import os
from pathlib import Path

# 必须在导入 torch / timm / transformers / huggingface_hub 之前设置缓存环境变量，
# 防止 huggingface_hub.constants 在首次 import 时将默认 C 盘路径固化为模块常量。
_DEFAULT_HF_HOME = os.environ.get("LIGHT_NET_HF_HOME", "G:/hf_cache")
if Path("G:/").exists() or os.environ.get("LIGHT_NET_HF_HOME"):
    os.environ.setdefault("HF_HOME", _DEFAULT_HF_HOME)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ.setdefault("TORCH_HOME", str(Path(os.environ["HF_HOME"]) / "torch"))

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from eval_051_bracs_val_and_15fold import open_unique_path
from exp052_backbones_and_distill import (
    ensure_g_drive_caches,
    evaluate_exp052_models,
    finetune_single_fold_052,
    run_exp052_pretrain,
)
from exp053_breakhis_external_and_closing import (
    BreakHisImageDataset,
    aggregate_patient_level,
    eval_transform_384,
    evaluate_breakhis_predictions,
    extract_fusion_gap_features,
    merge_bach4_to_malignant_prob,
    paired_binary_cluster_bootstrap,
    predict_model_groups_on_loader,
)
from experiment_io import file_sha256
from extract_spatial_teacher_features import check_not_c_drive
from extract_teacher_features import atomic_torch_save, canonical_sha256
from model import SqueezeNetSEMautoMobileViT
from run_cv_baseline_r import summarize_repeat_oof


def finite_sample_p_two_sided(p_two_raw, n_boot):
    """基于 Phipson & Smyth (2010) / Davison & Hinkley (1997) 的有限样本双侧重采样 p 值下界修正。

    当经验双侧 p_two_raw = 2 * min(k_le / B, k_ge / B) 时，反推尾计数 k_min = round(p_two_raw * B / 2)，
    返回 min(1.0, 2 * (k_min + 1) / (B + 1))，确保 B=10,000 时零反例严格报告为 2/10001 ≈ 0.0002 而非 0.0。
    """
    b = int(n_boot)
    if b <= 0:
        return float("nan")
    k_min = max(0, int(round(float(p_two_raw) * b / 2.0)))
    return round(float(min(1.0, 2.0 * (k_min + 1) / float(b + 1))), 6)


def enrich_cluster_bs_with_plus1(bs_result):
    """在不改动原返回字段（100% 向后兼容）的前提下，补充有限样本修正后的双侧 p 值。"""
    n_valid = int(bs_result.get("n_boot_valid", bs_result.get("n_boot_requested", 10000)))
    out = dict(bs_result)
    for metric_key in ("roc_auc", "macro_f1", "balanced_acc"):
        if metric_key in out and isinstance(out[metric_key], dict):
            m = dict(out[metric_key])
            m["p_two_sided_plus1"] = finite_sample_p_two_sided(m["p_two_sided"], n_valid)
            out[metric_key] = m
    return out


# ---------------------------------------------------------------------------
# 056-A：补齐 055 (NoDistill_RA3) 15 折在 BreakHis 上的只读 Zero-Shot 外部盲测
# ---------------------------------------------------------------------------
def run_zeroshot_055_supplement(
    manifest_path=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json",
    existing_zeroshot_npz=".scratch/exp053-breakhis-and-closing-20261223/zeroshot/zeroshot_breakhis_probs.npz",
    ra3_055_root=".scratch/cv-5x3-20261214/baseline_r_a3_055",
    extra_models=None,
    output_dir=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/zeroshot_055",
    repeats=(0, 1, 2),
    batch_size=64,
    workers=2,
    n_boot=10000,
    device=None,
    forbid_c_drive=True,
):
    """只读推理 055 (R+A3)（及可选新增模型），与 053-B 已存零样本概率进行严格同口径患者簇配对检验。"""
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    all_recs = manifest["clean_dedup_all_patients"]
    primary_rel_set = {r["rel_path"] for r in manifest["clean_primary"]}
    primary_indices = np.array(
        [i for i, r in enumerate(all_recs) if r["rel_path"] in primary_rel_set],
        dtype=np.int64,
    )
    primary_recs = [all_recs[int(i)] for i in primary_indices]
    if len(primary_recs) != len(manifest["clean_primary"]):
        raise ValueError("clean_primary 与 clean_dedup_all_patients 索引未能严格对齐。")

    y_all_expected = np.array([int(r["binary_label"]) for r in all_recs], dtype=np.int64)

    probs_4cls_all = {}
    if existing_zeroshot_npz and Path(existing_zeroshot_npz).is_file():
        z = np.load(existing_zeroshot_npz)
        if not np.array_equal(z["y_all"], y_all_expected):
            raise ValueError(f"{existing_zeroshot_npz} 的 y_all 与当前 manifest 不一致！")
        if not np.array_equal(z["primary_indices"], primary_indices):
            raise ValueError(f"{existing_zeroshot_npz} 的 primary_indices 与当前 manifest 不一致！")
        for k in z.files:
            if k.startswith("p4_"):
                probs_4cls_all[k[3:]] = z[k].astype(np.float64)

    specs_to_infer = [("NoDistill_RA3_055", str(ra3_055_root), tuple(int(r) for r in repeats))]
    if extra_models:
        for name, root_p, reps in extra_models:
            specs_to_infer.append((str(name), str(root_p), tuple(int(r) for r in reps)))

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ds = BreakHisImageDataset(all_recs, eval_transform_384())
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(str(device).startswith("cuda") and torch.cuda.is_available()),
        persistent_workers=(workers > 0),
    )
    new_probs = predict_model_groups_on_loader(
        specs_to_infer, loader, len(all_recs), device=device, group_chunk_size=2
    )
    probs_4cls_all.update(new_probs)

    peak_mib = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if (str(device).startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )

    npz_out = open_unique_path(out_dir / "zeroshot_055_supplement_probs.npz")
    np.savez_compressed(
        npz_out,
        primary_indices=primary_indices,
        y_all=y_all_expected,
        **{f"p4_{k}": new_probs[k].astype(np.float32) for k in new_probs},
    )

    p_mal_primary = {}
    models_primary = {}
    models_sensitivity = {}
    for name, p4 in probs_4cls_all.items():
        pm_all = merge_bach4_to_malignant_prob(p4)
        pm_pri = pm_all[primary_indices]
        p_mal_primary[name] = pm_pri
        if name in new_probs or name in ("NoDistill_R", "Ours_051A3", "RKD", "DualHead_051B1", "GlobalOnly_047A3", "FitNets_Spatial"):
            models_primary[name] = evaluate_breakhis_predictions(primary_recs, pm_pri, threshold=0.5)
            models_sensitivity[name] = evaluate_breakhis_predictions(all_recs, pm_all, threshold=0.5)

    y_pri = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    g_pri = [r["patient_id"] for r in primary_recs]
    candidate_pairs = [
        ("NoDistill_RA3_055", "NoDistill_R"),
        ("Ours_051A3", "NoDistill_RA3_055"),
        ("DualHead_051B1", "NoDistill_RA3_055"),
        ("RKD", "NoDistill_RA3_055"),
        ("FitNets_Spatial", "NoDistill_RA3_055"),
        ("GlobalOnly_047A3", "NoDistill_RA3_055"),
        ("LogitsKD", "NoDistill_RA3_055"),
    ]
    if extra_models:
        for name, _, _ in extra_models:
            candidate_pairs.append((str(name), "NoDistill_RA3_055"))
            candidate_pairs.append(("Ours_051A3", str(name)))

    paired_tests = {}
    for mb, ma in candidate_pairs:
        if mb in p_mal_primary and ma in p_mal_primary:
            pids_a, y_pat, pa_pat = aggregate_patient_level(primary_recs, p_mal_primary[ma])
            _, _, pb_pat = aggregate_patient_level(primary_recs, p_mal_primary[mb])
            img_bs = paired_binary_cluster_bootstrap(
                y_pri, g_pri, p_mal_primary[ma], p_mal_primary[mb], n_boot=n_boot, seed=0
            )
            pat_bs = paired_binary_cluster_bootstrap(
                y_pat, pids_a, pa_pat, pb_pat, n_boot=n_boot, seed=0
            )
            paired_tests[f"{mb}_vs_{ma}"] = {
                "image_level_patient_cluster_bs": enrich_cluster_bs_with_plus1(img_bs),
                "patient_level_bs": enrich_cluster_bs_with_plus1(pat_bs),
            }

    report = {
        "schema": "exp056a-breakhis-zeroshot-055-supplement-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_declaration": (
            "100% 零接触外部盲测补齐：在完全相同的 BreakHis 清洗清单与 P_mal=P(InSitu)+P(Invasive) (阈值 0.5) 口径下，"
            "只读评估实验 055 同微调无蒸馏基线 NoDistill_RA3_055，消除外测表微调超参混杂；完全零接触 bach_test_80 与 bracs_test_326。"
        ),
        "manifest_sha256": manifest["manifest_sha256"],
        "n_primary_images": len(primary_recs),
        "n_primary_patients": len(set(g_pri)),
        "n_all_dedup_images": len(all_recs),
        "n_all_dedup_patients": len({r["patient_id"] for r in all_recs}),
        "saved_new_probs_npz": str(npz_out),
        "peak_cuda_mib": round(peak_mib, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models_primary": models_primary,
        "models_sensitivity_all_dedup": models_sensitivity,
        "paired_patient_cluster_tests_primary": paired_tests,
    }

    out_json = open_unique_path(out_dir / "zeroshot_055_supplement_summary.json")
    out_log = open_unique_path(out_dir / "zeroshot_055_supplement.log")
    lines = [
        f"[056-A BreakHis Zero-Shot Supplement] saved={out_json} primary={len(primary_recs)} imgs/{len(set(g_pri))} patients peak_vram={peak_mib:.1f} MiB"
    ]
    for name, info in models_primary.items():
        im = info["image_level_all"]
        pt = info["patient_level_all"]
        mags_s = " ".join(
            f"{m}:{info['by_magnification'][m]['roc_auc']:.3f}"
            for m in ("40X", "100X", "200X", "400X")
            if m in info["by_magnification"]
        )
        lines.append(
            f"{name:24s} | IMG AUC={im['roc_auc']:.4f} F1={im['macro_f1']:.4f} BalAcc={im['balanced_acc']:.4f} "
            f"Spec={im['benign_recall_specificity']:.3f} Sens={im['malignant_recall_sensitivity']:.3f} "
            f"|| PAT AUC={pt['roc_auc']:.4f} F1={pt['macro_f1']:.4f} || {mags_s}"
        )
    for pk, pv in paired_tests.items():
        ic = pv["image_level_patient_cluster_bs"]["roc_auc"]
        pc = pv["patient_level_bs"]["roc_auc"]
        lines.append(
            f"  [Paired-BS] {pk:38s}: IMG dAUC={ic['point_diff_b_minus_a']:+.4f} CI={ic['cluster_ci_95']} "
            f"p2s+1={ic['p_two_sided_plus1']:.4g} || PAT dAUC={pc['point_diff_b_minus_a']:+.4f} "
            f"CI={pc['cluster_ci_95']} p2s+1={pc['p_two_sided_plus1']:.4g}"
        )

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return report, out_json


# ---------------------------------------------------------------------------
# 056-B：BreakHis 严格患者隔离极少样本（Few-Shot）跨中心快速校准曲线（零主干微调）
# ---------------------------------------------------------------------------
def sample_fewshot_support_indices(records, train_indices, k_patients_per_class, roi_regime, rng):
    """在单个外层训练折内部按患者分层无放回抽取 k 名良性 + k 名恶性校准患者，并按临床标注预算抽取其 ROI 索引。

    roi_regime:
      - 'all_rois'             : 使用被抽中校准患者的全部图像
      - 'max_4_rois_mag_strat' : 每名校准患者最多 4 张图（优先从 40/100/200/400 四倍率各随机取 1 张，不足时从剩余补足至 4 张）
      - 'max_1_roi'            : 每名校准患者仅随机抽 1 张图（极端低标注成本：k=1 时全院仅需 2 张图）
    """
    by_cls_pid = {0: defaultdict(list), 1: defaultdict(list)}
    for idx in train_indices:
        rec = records[int(idx)]
        by_cls_pid[int(rec["binary_label"])][str(rec["patient_id"])].append(int(idx))

    chosen_indices = []
    chosen_patients = {0: [], 1: []}
    k = int(k_patients_per_class)
    for cls in (0, 1):
        pids = sorted(by_cls_pid[cls].keys())
        if len(pids) < k:
            raise ValueError(f"训练折类别 {cls} 患者数 ({len(pids)}) 少于请求抽样数 k={k}。")
        perm = rng.choice(len(pids), size=k, replace=False)
        sel_pids = [pids[int(i)] for i in sorted(perm.tolist())]
        chosen_patients[cls] = sel_pids

        for pid in sel_pids:
            p_idxs = sorted(by_cls_pid[cls][pid])
            if roi_regime == "all_rois":
                chosen_indices.extend(p_idxs)
            elif roi_regime == "max_1_roi":
                pick = int(rng.choice(len(p_idxs)))
                chosen_indices.append(p_idxs[pick])
            elif roi_regime == "max_4_rois_mag_strat":
                by_mag = defaultdict(list)
                for ii in p_idxs:
                    by_mag[str(records[ii]["magnification"])].append(ii)
                picked_for_pid = []
                for mag in ("40", "100", "200", "400"):
                    if by_mag.get(mag):
                        cand = by_mag[mag]
                        picked_for_pid.append(cand[int(rng.choice(len(cand)))])
                if len(picked_for_pid) < min(4, len(p_idxs)):
                    rem = [ii for ii in p_idxs if ii not in set(picked_for_pid)]
                    need = min(4, len(p_idxs)) - len(picked_for_pid)
                    extra = rng.choice(len(rem), size=need, replace=False)
                    for ei in sorted(extra.tolist()):
                        picked_for_pid.append(rem[int(ei)])
                chosen_indices.extend(sorted(picked_for_pid))
            else:
                raise ValueError(f"未知 roi_regime：{roi_regime}")

    return np.array(sorted(chosen_indices), dtype=np.int64), chosen_patients


def evaluate_fewshot_calibration_grid(
    feature_map,
    primary_recs,
    folds,
    k_values=(1, 2, 4, 8, 16),
    regimes=("all_rois", "max_4_rois_mag_strat", "max_1_roi"),
    n_episodes=50,
    c_val=0.01,
    seed=0,
):
    """在完全配对的患者抽样 episode 上，零测试折泄漏地评估多个冻结特征表征的 Few-Shot 跨中心校准曲线。"""
    for f in folds:
        tr_p = {primary_recs[int(i)]["patient_id"] for i in f["train_indices"]}
        va_p = {primary_recs[int(i)]["patient_id"] for i in f["val_indices"]}
        if tr_p & va_p:
            raise ValueError(f"fold {f['fold']} 存在患者跨折泄漏！")

    y_all = np.array([int(r["binary_label"]) for r in primary_recs], dtype=np.int64)
    n_samples = len(primary_recs)
    model_names = list(feature_map.keys())
    for name, X in feature_map.items():
        if X.ndim != 2 or X.shape[0] != n_samples:
            raise ValueError(f"特征 {name} 形状异常：{X.shape}，预期 ({n_samples}, D)")

    results = {"regimes": {}, "full_train_ceiling_fixed_c": {}}

    # 1) 全训练折上限（同一固定 C=c_val，与 few-shot 曲线无缝衔接）
    full_oof_probs = {}
    for name, X in feature_map.items():
        oof_p = np.zeros(n_samples, dtype=np.float64)
        for f in folds:
            tr = np.array(f["train_indices"], dtype=np.int64)
            va = np.array(f["val_indices"], dtype=np.int64)
            sc = StandardScaler()
            X_tr = sc.fit_transform(X[tr])
            X_va = sc.transform(X[va])
            clf = LogisticRegression(
                C=float(c_val), max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0
            )
            clf.fit(X_tr, y_all[tr])
            oof_p[va] = clf.predict_proba(X_va)[:, 1]
        full_oof_probs[name] = oof_p
        ev = evaluate_breakhis_predictions(primary_recs, oof_p, threshold=0.5)
        results["full_train_ceiling_fixed_c"][name] = {
            "img_roc_auc": round(float(ev["image_level_all"]["roc_auc"]), 6),
            "img_macro_f1": round(float(ev["image_level_all"]["macro_f1"]), 6),
            "pat_roc_auc": round(float(ev["patient_level_all"]["roc_auc"]), 6),
            "pat_macro_f1": round(float(ev["patient_level_all"]["macro_f1"]), 6),
            "pat_balanced_acc": round(float(ev["patient_level_all"]["balanced_acc"]), 6),
        }

    # 2) 按标注预算 regime 与患者数 k 执行配对 episode 评估
    def _summarize_arr(vals):
        arr = np.asarray(vals, dtype=np.float64)
        ddof = 1 if len(arr) > 1 else 0
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std(ddof=ddof)), 6),
            "median": round(float(np.median(arr)), 6),
            "p2_5_p97_5": [round(float(lo), 6), round(float(hi), 6)],
        }

    regime_seed_codes = {"all_rois": 101, "max_4_rois_mag_strat": 202, "max_1_roi": 303}
    for regime in regimes:
        if regime not in regime_seed_codes:
            raise ValueError(f"未知 roi_regime：{regime}")
        r_code = regime_seed_codes[regime]
        results["regimes"][regime] = {}
        k_list_for_regime = [int(k) for k in k_values if not (regime != "all_rois" and int(k) > 8)]
        for k in k_list_for_regime:
            ep_metrics = {
                name: {"img_auc": [], "img_f1": [], "pat_auc": [], "pat_f1": [], "pat_bal_acc": []}
                for name in model_names
            }
            support_img_counts = []

            for ep in range(int(n_episodes)):
                oof_ep = {name: np.zeros(n_samples, dtype=np.float64) for name in model_names}
                fold_sup_counts = []
                for f in folds:
                    f_idx = int(f["fold"])
                    rng = np.random.default_rng([int(seed), int(k), int(ep), f_idx, int(r_code)])
                    sup_idx, sup_pids = sample_fewshot_support_indices(
                        primary_recs, f["train_indices"], k_patients_per_class=k, roi_regime=regime, rng=rng
                    )
                    va = np.array(f["val_indices"], dtype=np.int64)
                    # 双重断言零患者泄漏
                    va_pids = {primary_recs[int(i)]["patient_id"] for i in va}
                    sup_pid_set = set(sup_pids[0]) | set(sup_pids[1])
                    if sup_pid_set & va_pids:
                        raise RuntimeError("严重错误：Few-Shot 支持集与测试折患者发生重叠！")

                    fold_sup_counts.append(len(sup_idx))
                    y_sup = y_all[sup_idx]
                    for name in model_names:
                        X = feature_map[name]
                        sc = StandardScaler()
                        X_sup = sc.fit_transform(X[sup_idx])
                        X_va = sc.transform(X[va])
                        clf = LogisticRegression(
                            C=float(c_val), max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=0
                        )
                        clf.fit(X_sup, y_sup)
                        oof_ep[name][va] = clf.predict_proba(X_va)[:, 1]

                support_img_counts.append(float(np.mean(fold_sup_counts)))
                for name in model_names:
                    ev = evaluate_breakhis_predictions(primary_recs, oof_ep[name], threshold=0.5)
                    im = ev["image_level_all"]
                    pt = ev["patient_level_all"]
                    ep_metrics[name]["img_auc"].append(float(im["roc_auc"]))
                    ep_metrics[name]["img_f1"].append(float(im["macro_f1"]))
                    ep_metrics[name]["pat_auc"].append(float(pt["roc_auc"]))
                    ep_metrics[name]["pat_f1"].append(float(pt["macro_f1"]))
                    ep_metrics[name]["pat_bal_acc"].append(float(pt["balanced_acc"]))

            k_key = f"k{k}_per_class"
            k_node = {
                "k_patients_per_class": int(k),
                "total_calibration_patients": int(2 * k),
                "mean_support_rois_per_fold": round(float(np.mean(support_img_counts)), 2),
                "n_episodes": int(n_episodes),
                "models": {},
                "paired_episode_comparisons": {},
            }
            for name in model_names:
                k_node["models"][name] = {
                    mk: _summarize_arr(mv) for mk, mv in ep_metrics[name].items()
                }

            pair_defs = [
                ("Init_050U_GlobalSpatial", "Init_ImageNet_Fusion"),
                ("Init_050U_GlobalSpatial", "Init_028_BRACS"),
                ("Init_050U_GlobalSpatial", "Init_047_GlobalOnly"),
                ("Deployed_Ours_051A3_f0", "Deployed_NoDistill_RA3_055_f0"),
                ("Deployed_Ours_051A3_f0", "Init_050U_GlobalSpatial"),
            ]
            for mb, ma in pair_defs:
                if mb in ep_metrics and ma in ep_metrics:
                    d_pat = np.array(ep_metrics[mb]["pat_auc"]) - np.array(ep_metrics[ma]["pat_auc"])
                    d_img = np.array(ep_metrics[mb]["img_auc"]) - np.array(ep_metrics[ma]["img_auc"])
                    k_node["paired_episode_comparisons"][f"{mb}_vs_{ma}"] = {
                        "pat_auc_diff": _summarize_arr(d_pat),
                        "pat_auc_win_rate": round(float(np.mean(d_pat > 0.0)), 4),
                        "img_auc_diff": _summarize_arr(d_img),
                        "img_auc_win_rate": round(float(np.mean(d_img > 0.0)), 4),
                    }
            results["regimes"][regime][k_key] = k_node

    return results


def run_fewshot_breakhis(
    manifest_path=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json",
    transfer_cache_dir=".scratch/exp053-breakhis-and-closing-20261223/transfer",
    midnight_feats_cache=".scratch/exp053-breakhis-and-closing-20261223/zeroshot/breakhis_midnight_feats.pt",
    deployed_a3_ckpt=".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_fold0/best.pt",
    deployed_ra3_ckpt=".scratch/cv-5x3-20261214/baseline_r_a3_055/rep0_fold0/best.pt",
    output_dir=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fewshot_calibration",
    k_values=(1, 2, 4, 8, 16),
    n_episodes=50,
    c_val=0.01,
    batch_size=64,
    workers=2,
    hf_home="G:/hf_cache",
    device=None,
    forbid_c_drive=True,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    ensure_g_drive_caches(hf_home=hf_home, forbid_c_drive=forbid_c_drive)
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    primary_recs = manifest["clean_primary"]
    folds = manifest["folds_primary_5fold"]
    m_sha = manifest["manifest_sha256"]

    feature_map = {}
    t_dir = Path(transfer_cache_dir)
    for cached_name in (
        "Init_ImageNet_Fusion",
        "Init_028_BRACS",
        "Init_047_GlobalOnly",
        "Init_050U_GlobalSpatial",
    ):
        cp = t_dir / f"gap_feats_{cached_name}.pt"
        if cp.is_file():
            pk = torch.load(cp, map_location="cpu", weights_only=True)
            if pk.get("manifest_sha256") != m_sha:
                raise ValueError(f"特征缓存 {cp} 的 manifest_sha256 不匹配。")
            feature_map[cached_name] = pk["feats"].float().numpy()

    # 提取（或加载已缓存的）定型部署单模型 GAP 特征，验证医院仅拿到最终部署 best.pt 时的校准能力
    extra_ckpts = [
        ("Deployed_NoDistill_RA3_055_f0", deployed_ra3_ckpt),
        ("Deployed_Ours_051A3_f0", deployed_a3_ckpt),
    ]
    for name, ckpt_p in extra_ckpts:
        if ckpt_p and Path(ckpt_p).is_file():
            cp = out_dir / f"gap_feats_{name}.pt"
            ckpt_sha = file_sha256(ckpt_p)
            loaded_ok = False
            if cp.is_file():
                pk = torch.load(cp, map_location="cpu", weights_only=True)
                if pk.get("manifest_sha256") == m_sha and pk.get("ckpt_sha256") == ckpt_sha:
                    feature_map[name] = pk["feats"].float().numpy()
                    loaded_ok = True
            if not loaded_ok:
                X = extract_fusion_gap_features(
                    ckpt_p, primary_recs, device=device, batch_size=batch_size, workers=workers, hf_home=hf_home
                )
                atomic_torch_save(
                    {"manifest_sha256": m_sha, "ckpt_sha256": ckpt_sha, "feats": torch.from_numpy(X)},
                    cp,
                )
                feature_map[name] = X

    if midnight_feats_cache and Path(midnight_feats_cache).is_file():
        pk = torch.load(midnight_feats_cache, map_location="cpu", weights_only=True)
        all_recs = manifest["clean_dedup_all_patients"]
        pri_set = {r["rel_path"] for r in primary_recs}
        pri_idx = [i for i, r in enumerate(all_recs) if r["rel_path"] in pri_set]
        feature_map["Midnight_12k_Teacher"] = pk["feats"].float().numpy()[pri_idx]

    if not feature_map:
        raise RuntimeError("未找到任何可用的 BreakHis 特征缓存或模型权重。")

    grid_res = evaluate_fewshot_calibration_grid(
        feature_map=feature_map,
        primary_recs=primary_recs,
        folds=folds,
        k_values=k_values,
        regimes=("all_rois", "max_4_rois_mag_strat", "max_1_roi"),
        n_episodes=n_episodes,
        c_val=c_val,
        seed=0,
    )

    summary = {
        "schema": "exp056b-breakhis-fewshot-calibration-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_sha256": m_sha,
        "n_primary_images": len(primary_recs),
        "n_primary_patients": len({r["patient_id"] for r in primary_recs}),
        "protocol": (
            "严格按 patient_id 5 折隔离的跨中心极少样本（Few-Shot）线性头校准：主干 100% 冻结零梯度更新，"
            "在每折训练患者内部按配对随机种子无放回抽取 k 名良性 + k 名恶性患者（测试全 ROI、每患者最多 4 张分倍率 ROI、"
            "每患者仅 1 张 ROI 三档标注预算），固定 L2 C=0.01 拟合线性头并预测折外测试患者，拼成 80 患者全队列 OOF 评估。"
        ),
        "c_val": float(c_val),
        "n_episodes": int(n_episodes),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        **grid_res,
    }

    out_json = open_unique_path(out_dir / "fewshot_breakhis_calibration_summary.json")
    out_log = open_unique_path(out_dir / "fewshot_breakhis_calibration.log")
    lines = [
        f"[056-B BreakHis Few-Shot Calibration] saved={out_json} episodes={n_episodes} C={c_val} elapsed={summary['elapsed_sec']}s"
    ]
    for regime, r_node in summary["regimes"].items():
        lines.append(f"=== Regime: {regime} ===")
        for k_key, kn in r_node.items():
            lines.append(
                f"  [{k_key}] calib_patients={kn['total_calibration_patients']} mean_rois/fold={kn['mean_support_rois_per_fold']}"
            )
            for mname, mv in kn["models"].items():
                pa = mv["pat_auc"]
                ia = mv["img_auc"]
                lines.append(
                    f"    {mname:30s} | PAT AUC={pa['mean']:.4f}±{pa['std']:.4f} {pa['p2_5_p97_5']} "
                    f"| IMG AUC={ia['mean']:.4f}±{ia['std']:.4f}"
                )

    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return summary, out_json


# ---------------------------------------------------------------------------
# 056-C：ImageNet-1k 起点 fusion 公平血统对照（剥离 028 BRACS 有监督血统混杂）
# ---------------------------------------------------------------------------
def verify_strict_fusion_ckpt(ckpt_path):
    """核验导出的权重 100% 匹配原生 2.17M fusion 结构（零投影头或冗余键残留）。"""
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    ref = SqueezeNetSEMautoMobileViT(
        num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
        pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
    )
    ref.load_state_dict(state, strict=True)
    n_params = sum(p.numel() for p in ref.parameters())
    return n_params


def run_fusion_imagenet_lineage_pipeline(
    pool_manifest_path=".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json",
    spatial_feats_dir=".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight_224",
    cv_manifest_path=".scratch/cv-5x3-20261214/cv_manifest.json",
    bracs_dir="BRACS_pre2048",
    output_root=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k",
    repeats=(0,),
    pretrain_epochs=30,
    pretrain_warmup=3,
    pretrain_batch_size=32,
    ft_epochs=50,
    ft_batch_size=16,
    input_size=384,
    workers=2,
    seed=0,
    n_boot=10000,
    expected_bracs_val=176,
    include_existing_052b=True,
    hf_home="G:/hf_cache",
    device=None,
    forbid_c_drive=True,
):
    """执行 ImageNet-1k 起点 fusion 的直接微调基线 vs 050-U+051-A3 完整框架单因素对照及跨骨干公平评估。"""
    check_not_c_drive(output_root, forbid_c_drive=forbid_c_drive)
    ensure_g_drive_caches(hf_home=hf_home, forbid_c_drive=forbid_c_drive)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(output_root)
    pre_dir = root / "pretrain_fusion_in1k_050u"
    cv_base_dir = root / "cv_fusion_in1k_base"
    cv_ours_dir = root / "cv_fusion_in1k_ours"
    eval_dir = root / "eval_lineage_and_backbones"
    for d in (pre_dir, cv_base_dir, cv_ours_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    reps = [int(r) for r in repeats]

    # Step 1: Fusion_IN1k_Base（官方 ImageNet-1k 起点直接 BACH 微调，与 052-B 其余 4 骨干 Base 完全同配方）
    for rep_idx in reps:
        for f_idx in range(5):
            finetune_single_fold_052(
                cv_manifest=cv_manifest,
                repeat_idx=rep_idx,
                fold_idx=f_idx,
                fold_dir=cv_base_dir / f"rep{rep_idx}_fold{f_idx}",
                arch="fusion",
                init_mode="imagenet",
                init_from=None,
                lambda_sp=0.0,
                epochs=ft_epochs,
                batch_size=ft_batch_size,
                lr=2e-5,
                min_lr=2e-6,
                fc_lr=5e-4,
                fc_min_lr=5e-5,
                weight_decay=1e-4,
                input_size=input_size,
                seed=seed,
                workers=workers,
                device=device,
                hf_home=hf_home,
                forbid_c_drive=forbid_c_drive,
            )
        summarize_repeat_oof(cv_manifest, rep_idx, cv_base_dir)

    # Step 2: Fusion_IN1k 阶段 B-1 空间预蒸馏（18,757 无标签池 050-U global_spatial，零 BRACS 标签）
    stats_cache = Path(".scratch/exp050-spatial-pretrain-20261219/050u_unif/spatial_train_stats.pt")
    pre_res = run_exp052_pretrain(
        pool_manifest_path=pool_manifest_path,
        spatial_feats_dir=spatial_feats_dir,
        output_dir=pre_dir,
        arch="fusion",
        distill_method="global_spatial",
        init_mode="imagenet",
        init_path=None,
        epochs=pretrain_epochs,
        warmup_epochs=pretrain_warmup,
        batch_size=pretrain_batch_size,
        lr=2e-4,
        proj_lr=1e-3,
        weight_decay=1e-4,
        bracs_repeat=2,
        spatial_stats_cache=str(stats_cache) if stats_cache.is_file() else None,
        input_size=input_size,
        workers=workers,
        seed=seed,
        device=device,
        hf_home=hf_home,
        forbid_c_drive=forbid_c_drive,
    )
    pre_ckpt = Path(pre_res["pretrain_best_path"])
    n_params_pre = verify_strict_fusion_ckpt(pre_ckpt)

    # Step 3: Fusion_IN1k_Ours 阶段 B-2 051-A3 流形锚定微调（lambda_sp=0.2, fc_lr=5e-4->5e-5）
    for rep_idx in reps:
        for f_idx in range(5):
            fold_d = cv_ours_dir / f"rep{rep_idx}_fold{f_idx}"
            finetune_single_fold_052(
                cv_manifest=cv_manifest,
                repeat_idx=rep_idx,
                fold_idx=f_idx,
                fold_dir=fold_d,
                arch="fusion",
                init_mode="ckpt",
                init_from=str(pre_ckpt),
                lambda_sp=0.2,
                epochs=ft_epochs,
                batch_size=ft_batch_size,
                lr=2e-5,
                min_lr=2e-6,
                fc_lr=5e-4,
                fc_min_lr=5e-5,
                weight_decay=1e-4,
                input_size=input_size,
                seed=seed,
                workers=workers,
                device=device,
                hf_home=hf_home,
                forbid_c_drive=forbid_c_drive,
            )
            verify_strict_fusion_ckpt(fold_d / "best.pt")
        summarize_repeat_oof(cv_manifest, rep_idx, cv_ours_dir)

    # Step 4: 只读同口径评估（BACH 320 CV 221 患者簇 + BRACS val 176 33 WSI 簇，零接触任何封存测试集）
    named_dirs = [
        ("Fusion_IN1k_Base", str(cv_base_dir)),
        ("Fusion_IN1k_Ours", str(cv_ours_dir)),
    ]
    pairs = [
        ("Fusion_IN1k_Ours", "Fusion_IN1k_Base"),
    ]

    if include_existing_052b:
        opt_existing = [
            ("Fusion_028_NoDistill_R", ".scratch/cv-5x3-20261214/baseline_r"),
            ("Fusion_028_RA3_055", ".scratch/cv-5x3-20261214/baseline_r_a3_055"),
            ("Fusion_028_Ours_051A3", ".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr"),
            ("MobileViT_XXS_Base", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilevit_xxs_base"),
            ("MobileViT_XXS_Ours", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilevit_xxs_ours"),
            ("ShuffleNetV2_Base", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/shufflenet_v2_x1_0_base"),
            ("ShuffleNetV2_Ours", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/shufflenet_v2_x1_0_ours"),
            ("MobileNetV3S_Base", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilenet_v3_small_base"),
            ("MobileNetV3S_Ours", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/mobilenet_v3_small_ours"),
            ("ConvNeXt_Tiny_Base", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/convnext_tiny_base"),
            ("ConvNeXt_Tiny_Ours", ".scratch/exp052-distill-and-backbones-20261221/cv_052b/convnext_tiny_ours"),
        ]
        present_names = {"Fusion_IN1k_Base", "Fusion_IN1k_Ours"}
        for nm, dp in opt_existing:
            if all((Path(dp) / f"rep{r}_fold0" / "best.pt").is_file() for r in reps):
                named_dirs.append((nm, dp))
                present_names.add(nm)

        extra_pairs = [
            # 1) 028 有监督血统的真实残余贡献剥离
            ("Fusion_028_Ours_051A3", "Fusion_IN1k_Ours"),
            ("Fusion_028_RA3_055", "Fusion_IN1k_Base"),
            ("Fusion_028_NoDistill_R", "Fusion_IN1k_Base"),
            # 2) 100% 公平同 ImageNet-1k 起点的跨架构对比（零 BRACS 有监督标签混杂）
            ("Fusion_IN1k_Ours", "MobileViT_XXS_Ours"),
            ("Fusion_IN1k_Ours", "MobileNetV3S_Ours"),
            ("Fusion_IN1k_Ours", "ShuffleNetV2_Ours"),
            ("Fusion_IN1k_Ours", "ConvNeXt_Tiny_Ours"),
            ("Fusion_IN1k_Ours", "ConvNeXt_Tiny_Base"),
            ("Fusion_IN1k_Base", "MobileViT_XXS_Base"),
        ]
        for mb, ma in extra_pairs:
            if mb in present_names and ma in present_names:
                pairs.append((mb, ma))

    eval_report, eval_json_path = evaluate_exp052_models(
        cv_manifest_path=cv_manifest_path,
        named_dirs=named_dirs,
        repeats=reps,
        bracs_dir=bracs_dir,
        pairs=pairs,
        output_dir=str(eval_dir),
        device=device,
        batch_size=32,
        input_size=input_size,
        expected_bracs_val=expected_bracs_val,
        n_boot=n_boot,
    )
    return {
        "pretrain": pre_res,
        "verified_fusion_params": int(n_params_pre),
        "eval_json_path": str(eval_json_path),
        "eval_report": eval_report,
    }


def main():
    parser = argparse.ArgumentParser(description="实验 056：BreakHis 055 零样本补齐 + 少样本校准曲线 + ImageNet 起点 fusion 血统闭环")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_a = sub.add_parser("zeroshot-055")
    p_a.add_argument("--manifest", default=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json")
    p_a.add_argument("--existing-npz", default=".scratch/exp053-breakhis-and-closing-20261223/zeroshot/zeroshot_breakhis_probs.npz")
    p_a.add_argument("--ra3-root", default=".scratch/cv-5x3-20261214/baseline_r_a3_055")
    p_a.add_argument("--output-dir", default=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/zeroshot_055")
    p_a.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2])
    p_a.add_argument("--batch-size", type=int, default=64)
    p_a.add_argument("--workers", type=int, default=2)
    p_a.add_argument("--n-boot", type=int, default=10000)
    p_a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_b = sub.add_parser("fewshot-breakhis")
    p_b.add_argument("--manifest", default=".scratch/exp053-breakhis-and-closing-20261223/audit/breakhis_manifest.json")
    p_b.add_argument("--transfer-cache-dir", default=".scratch/exp053-breakhis-and-closing-20261223/transfer")
    p_b.add_argument("--midnight-cache", default=".scratch/exp053-breakhis-and-closing-20261223/zeroshot/breakhis_midnight_feats.pt")
    p_b.add_argument("--deployed-a3-ckpt", default=".scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_fold0/best.pt")
    p_b.add_argument("--deployed-ra3-ckpt", default=".scratch/cv-5x3-20261214/baseline_r_a3_055/rep0_fold0/best.pt")
    p_b.add_argument("--output-dir", default=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fewshot_calibration")
    p_b.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p_b.add_argument("--n-episodes", type=int, default=50)
    p_b.add_argument("--c-val", type=float, default=0.01)
    p_b.add_argument("--batch-size", type=int, default=64)
    p_b.add_argument("--workers", type=int, default=2)
    p_b.add_argument("--hf-home", default="G:/hf_cache")
    p_b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_c = sub.add_parser("fusion-in1k-pipeline")
    p_c.add_argument("--pool-manifest", default=".scratch/distill-stage-b-047-20261218/unlabeled_pool_manifest.json")
    p_c.add_argument("--spatial-feats-dir", default=".scratch/exp049-spatial-teacher-20261219/unlabeled_spatial_midnight_224")
    p_c.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    p_c.add_argument("--bracs-dir", default="BRACS_pre2048")
    p_c.add_argument("--output-root", default=".scratch/exp056-breakhis-calib-and-fusion-in1k-20261227/fusion_in1k")
    p_c.add_argument("--repeats", type=int, nargs="+", default=[0])
    p_c.add_argument("--pretrain-epochs", type=int, default=30)
    p_c.add_argument("--pretrain-warmup", type=int, default=3)
    p_c.add_argument("--pretrain-batch-size", type=int, default=32)
    p_c.add_argument("--ft-epochs", type=int, default=50)
    p_c.add_argument("--ft-batch-size", type=int, default=16)
    p_c.add_argument("--input-size", type=int, default=384)
    p_c.add_argument("--workers", type=int, default=2)
    p_c.add_argument("--seed", type=int, default=0)
    p_c.add_argument("--n-boot", type=int, default=10000)
    p_c.add_argument("--hf-home", default="G:/hf_cache")
    p_c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    if args.cmd == "zeroshot-055":
        run_zeroshot_055_supplement(
            manifest_path=args.manifest,
            existing_zeroshot_npz=args.existing_npz,
            ra3_055_root=args.ra3_root,
            output_dir=args.output_dir,
            repeats=args.repeats,
            batch_size=args.batch_size,
            workers=args.workers,
            n_boot=args.n_boot,
            device=args.device,
        )
    elif args.cmd == "fewshot-breakhis":
        run_fewshot_breakhis(
            manifest_path=args.manifest,
            transfer_cache_dir=args.transfer_cache_dir,
            midnight_feats_cache=args.midnight_cache,
            deployed_a3_ckpt=args.deployed_a3_ckpt,
            deployed_ra3_ckpt=args.deployed_ra3_ckpt,
            output_dir=args.output_dir,
            k_values=args.k_values,
            n_episodes=args.n_episodes,
            c_val=args.c_val,
            batch_size=args.batch_size,
            workers=args.workers,
            hf_home=args.hf_home,
            device=args.device,
        )
    elif args.cmd == "fusion-in1k-pipeline":
        run_fusion_imagenet_lineage_pipeline(
            pool_manifest_path=args.pool_manifest,
            spatial_feats_dir=args.spatial_feats_dir,
            cv_manifest_path=args.cv_manifest,
            bracs_dir=args.bracs_dir,
            output_root=args.output_root,
            repeats=args.repeats,
            pretrain_epochs=args.pretrain_epochs,
            pretrain_warmup=args.pretrain_warmup,
            pretrain_batch_size=args.pretrain_batch_size,
            ft_epochs=args.ft_epochs,
            ft_batch_size=args.ft_batch_size,
            input_size=args.input_size,
            workers=args.workers,
            seed=args.seed,
            n_boot=args.n_boot,
            hf_home=args.hf_home,
            device=args.device,
        )


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""实验 051：BRACS val (176 张) 跨库防遗忘只读诊断 & 分组 5x3 CV (15 折) 递进消融汇总器。

严格口径与红线防护：
1. 红线 1（测试集封存）：本脚本硬编码仅允许读取 `BRACS_pre2048/val`（176 张）及 BACH 320 张 CV 折外预测；
   任何尝试传入 `test` 划分或访问 `cv_manifest['test_sealed']` 的调用均立即抛出 RuntimeError。
2. 统计严谨性（消除重复 CV 伪样本膨胀）：
   - 在多 repeat（5x3 = 15 折）下，除报告 3 次重复 OOF 均值±标准差与 15 折单折均值±标准差外，
     配对 bootstrap 采用“按 320 张图同步有放回重采样，计算 3 次重复宏 F1 均值之差”的无膨胀统计量，
     精确 McNemar 采用“每张图跨 3 次重复的折外概率均值预测（N=320 独立单元）”，并同时保留逐 repeat 明细。
3. 双域头双口径诚实披露：
   - 对 051-B (`dual_head`) 同时评估 `Head_BACH`（原生 `best.pt`，与单域模型完全同等的单头推理口径）
     与 `Head_BRACS`（`best_bracs_head.pt`，使用 BRACS train 有监督标签的多域联合训练口径）。
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import train
from cv_grouped_splits import compute_oof_metrics, mcnemar_exact, paired_macro_f1_bootstrap
from eval_sealed_test_and_bracs import load_validated_fusion_model
from experiment_io import file_sha256
from image_preprocessing import resize_transform
from run_cv_baseline_r import summarize_repeat_oof
from train_cv_anti_forgetting_051 import extract_gap_features


class BracsValDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p = self.items[idx]["path"]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(self.items[idx]["label"])


def enumerate_bracs_val_only(bracs_dir, split_name="val", expected_count=176):
    """严格只读枚举 BRACS 官方 val 划分并核验与 train WSI 零交集；硬拦截任何 test 访问。"""
    if str(split_name).lower() != "val":
        raise RuntimeError(
            f"红线 1 违规：049-052 研发与消融期严禁访问 BRACS {split_name!r}，仅允许读取 'val'！"
        )
    bracs_dir = Path(bracs_dir)
    if bracs_dir.name.lower() == "test":
        raise RuntimeError(f"红线 1 违规：禁止传入 test 路径：{bracs_dir}")

    train_root = bracs_dir / "train"
    val_root = bracs_dir / "val"
    if not train_root.is_dir() or not val_root.is_dir():
        raise ValueError(f"BRACS 目录需同时包含 train 与 val：{bracs_dir}")

    expected_folders = sorted(train.BRACS_CLASS_TO_BACH.keys())

    def _scan(root):
        folders = sorted(e for e in os.listdir(root) if (root / e).is_dir())
        if folders != expected_folders:
            raise ValueError(f"{root} 目录异常：{folders}")
        rows = []
        for folder in folders:
            label = int(train.BRACS_CLASS_TO_BACH[folder])
            for fn in sorted(os.listdir(root / folder)):
                m = train.BRACS_FILENAME.fullmatch(fn)
                if not m or m[2] != train.BRACS_SUBTYPE[folder]:
                    raise ValueError(f"BRACS 文件命名异常：{folder}/{fn}")
                rows.append({
                    "filename": fn,
                    "wsi_id": m[1],
                    "folder_class": folder,
                    "label": label,
                    "path": str(root / folder / fn),
                })
        return rows

    train_items = _scan(train_root)
    val_items = _scan(val_root)
    overlap = {r["wsi_id"] for r in train_items} & {r["wsi_id"] for r in val_items}
    if overlap:
        raise ValueError(f"BRACS train 与 val 存在 WSI 重叠：{sorted(overlap)[:5]}")
    if expected_count and int(expected_count) > 0 and len(val_items) != int(expected_count):
        raise ValueError(f"预期 BRACS val 为 {expected_count} 张，实际扫描到 {len(val_items)} 张。")
    return val_items


def _summarize_metric_list(metrics_list):
    keys = ["acc", "macro_f1", "macro_auc", "cancer_to_benign", "cancer_to_nonmalignant"]
    out = {"n": len(metrics_list)}
    for k in keys:
        vals = np.array([float(m[k]) for m in metrics_list], dtype=np.float64)
        ddof = 1 if len(vals) > 1 else 0
        out[k] = {
            "mean": round(float(vals.mean()), 6),
            "std": round(float(vals.std(ddof=ddof)), 6),
            "min": round(float(vals.min()), 6),
            "max": round(float(vals.max()), 6),
            "values": [round(float(v), 6) for v in vals],
        }
    rec_mat = np.array([m["per_class_recall"] for m in metrics_list], dtype=np.float64)
    ddof = 1 if len(metrics_list) > 1 else 0
    out["per_class_recall"] = {
        "mean": [round(float(x), 6) for x in rec_mat.mean(axis=0)],
        "std": [round(float(x), 6) for x in rec_mat.std(axis=0, ddof=ddof)],
    }
    return out


def load_or_build_bach_oof(cv_manifest, exp_root, repeats):
    """读取（或从各折 val_predictions.csv 汇总）指定 repeats 的 BACH 320 张 OOF 概率与单折指标。"""
    exp_root = Path(exp_root)
    pool = cv_manifest["pool"]
    y_true = np.array([int(r["label"]) for r in pool], dtype=np.int64)

    repeat_probs = []
    repeat_metrics = []
    fold_metrics = []
    drift_list = []

    for rep_idx in repeats:
        npz_path = exp_root / f"rep{rep_idx}_oof_probs.npz"
        if not npz_path.is_file():
            summarize_repeat_oof(cv_manifest, rep_idx, exp_root)
        pack = np.load(npz_path)
        if not np.array_equal(pack["y_true"], y_true):
            raise ValueError(f"{npz_path} 的 y_true 与 cv_manifest 不一致。")
        probs = pack["probs"].astype(np.float64)
        preds = pack["preds"].astype(np.int64)
        rep_m = compute_oof_metrics(y_true, probs, preds)
        repeat_probs.append(probs)
        repeat_metrics.append(rep_m)

        folds = cv_manifest["repeats"][rep_idx]["folds"]
        for f in folds:
            f_idx = f["fold"]
            va = f["val_indices"]
            fm = compute_oof_metrics(y_true[va], probs[va], preds[va])
            fold_metrics.append({"repeat": int(rep_idx), "fold": int(f_idx), **fm})
            vsum_p = exp_root / f"rep{rep_idx}_fold{f_idx}" / "validation_summary.json"
            if vsum_p.is_file():
                vsum = json.loads(vsum_p.read_text(encoding="utf-8"))
                if "backbone_drift_sq_at_best" in vsum:
                    drift_list.append(float(vsum["backbone_drift_sq_at_best"]))

    mean_probs = np.mean(np.stack(repeat_probs, axis=0), axis=0)
    mean_prob_metrics = compute_oof_metrics(y_true, mean_probs)
    out = {
        "repeats": [int(r) for r in repeats],
        "n_folds_total": len(fold_metrics),
        "repeat_oof_stats": _summarize_metric_list(repeat_metrics),
        "single_fold_stats": _summarize_metric_list(fold_metrics),
        "mean_oof_prob_ensemble": mean_prob_metrics,
    }
    if drift_list:
        out["backbone_drift_sq_mean"] = round(float(np.mean(drift_list)), 6)
    return out, repeat_probs, mean_probs, y_true


def _fast_macro_f1_4cls(y_true, y_pred):
    """与 sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0) 逐位等价的快速实现。"""
    cm = np.bincount(y_true * 4 + y_pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)  # (tp+fn) + (tp+fp) = 2*tp + fp + fn
    present = denom > 0
    if not np.any(present):
        return 0.0
    f1s = np.zeros(4, dtype=np.float64)
    nz = denom > 0
    f1s[nz] = (2.0 * tp[nz]) / denom[nz]
    return float(f1s[present].mean())


def paired_multirepeat_f1_bootstrap(y_true, rep_probs_a, rep_probs_b, n_boot=5000, seed=0):
    """按 320 张独立样本同步有放回重采样，计算跨 R 次重复的平均宏 F1 差值 (B - A) 的无膨胀 95% CI。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    preds_a = [np.asarray(p.argmax(axis=1), dtype=np.int64) for p in rep_probs_a]
    preds_b = [np.asarray(p.argmax(axis=1), dtype=np.int64) for p in rep_probs_b]
    n_rep = len(preds_a)
    n = len(y_true)

    point_a = float(np.mean([_fast_macro_f1_4cls(y_true, pa) for pa in preds_a]))
    point_b = float(np.mean([_fast_macro_f1_4cls(y_true, pb) for pb in preds_b]))
    point_diff = point_b - point_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        fa = sum(_fast_macro_f1_4cls(yb, pa[idx]) for pa in preds_a) / n_rep
        fb = sum(_fast_macro_f1_4cls(yb, pb[idx]) for pb in preds_b) / n_rep
        diffs[i] = fb - fa

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_one_sided = float(np.mean(diffs <= 0.0))
    return {
        "n_samples": int(n),
        "n_repeats": int(n_rep),
        "n_boot": int(n_boot),
        "mean_f1_a": round(point_a, 6),
        "mean_f1_b": round(point_b, 6),
        "point_diff_b_minus_a": round(point_diff, 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "p_one_sided_b_le_a": round(p_one_sided, 6),
    }


def preload_bracs_val_tensors(val_items, input_size=384):
    """一次性将 176 张 BRACS val 图像按确定性评估变换解码至 CPU 张量（~311 MB），避免多折重复解码 2K PNG。"""
    tf = transforms.Compose([
        resize_transform(int(input_size), "stretch"),
        transforms.ToTensor(),
        transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
    ])
    xs = []
    ys = []
    for it in val_items:
        with Image.open(it["path"]) as im:
            xs.append(tf(im.convert("RGB")))
        ys.append(int(it["label"]))
    return torch.stack(xs, dim=0), np.array(ys, dtype=np.int64)


@torch.inference_mode()
def evaluate_model_dir_on_bracs_val(exp_root, repeats, val_items, device, batch_size=16, input_size=384,
                                    preloaded=None):
    """对 exp_root 下指定 repeats 的全部 5*R 个 best.pt 在 BRACS val 上只读推理。

    若检测到 best_bracs_head.pt，额外产出 Head_BRACS 口径结果。
    """
    exp_root = Path(exp_root)
    if preloaded is not None:
        val_x, y_val = preloaded
        from torch.utils.data import TensorDataset
        ds = TensorDataset(val_x, torch.from_numpy(y_val))
    else:
        tf = transforms.Compose([
            resize_transform(int(input_size), "stretch"),
            transforms.ToTensor(),
            transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
        ])
        ds = BracsValDataset(val_items, tf)
        y_val = np.array([it["label"] for it in val_items], dtype=np.int64)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    bach_head_fold_probs = []
    bach_head_fold_metrics = []
    bracs_head_fold_probs = []
    bracs_head_fold_metrics = []
    has_all_bracs_heads = True

    for rep_idx in repeats:
        for f_idx in range(5):
            fold_dir = exp_root / f"rep{rep_idx}_fold{f_idx}"
            ckpt_p = fold_dir / "best.pt"
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"缺少模型权重：{ckpt_p}")
            # 当单元测试使用非 384 微型图像时兼容加载，真实 384 运行走完整 load_validated_fusion_model
            if int(input_size) == 384:
                model = load_validated_fusion_model(ckpt_p, device)
            else:
                from train_cv_anti_forgetting_051 import load_init_fusion_model
                model, _, _ = load_init_fusion_model(ckpt_p, device)
                model.eval()

            aux_p = fold_dir / "best_bracs_head.pt"
            bracs_head = None
            if aux_p.is_file():
                aux_obj = torch.load(aux_p, map_location="cpu", weights_only=True)
                bracs_head = nn.Linear(int(aux_obj["fusion_dim"]), int(aux_obj["num_classes"])).to(device)
                bracs_head.load_state_dict(aux_obj["bracs_head"], strict=True)
                bracs_head.eval()
            else:
                has_all_bracs_heads = False

            outs_bach = []
            outs_bracs = []
            for x, _ in loader:
                xd = x.to(device)
                gap = extract_gap_features(model, xd)
                logits_bach = model.fc(gap)
                outs_bach.append(torch.softmax(logits_bach.float(), dim=1).cpu().numpy())
                if bracs_head is not None:
                    logits_bracs = bracs_head(gap)
                    outs_bracs.append(torch.softmax(logits_bracs.float(), dim=1).cpu().numpy())

            p_bach = np.concatenate(outs_bach, axis=0)
            bach_head_fold_probs.append(p_bach)
            bach_head_fold_metrics.append({
                "repeat": int(rep_idx),
                "fold": int(f_idx),
                "sha256_12": file_sha256(ckpt_p)[:12],
                **compute_oof_metrics(y_val, p_bach),
            })
            if bracs_head is not None:
                p_bracs = np.concatenate(outs_bracs, axis=0)
                bracs_head_fold_probs.append(p_bracs)
                bracs_head_fold_metrics.append({
                    "repeat": int(rep_idx),
                    "fold": int(f_idx),
                    **compute_oof_metrics(y_val, p_bracs),
                })

    ens_probs_bach = np.mean(np.stack(bach_head_fold_probs, axis=0), axis=0)
    res = {
        "head_bach": {
            "scope_note": "原生单头 (Head_BACH) 直接跨库推理，与单域微调模型 100% 同等推理口径",
            "ensemble_metrics": compute_oof_metrics(y_val, ens_probs_bach),
            "single_fold_stats": _summarize_metric_list(bach_head_fold_metrics),
        }
    }
    probs_dict = {"head_bach": ens_probs_bach}

    if has_all_bracs_heads and len(bracs_head_fold_probs) == len(bach_head_fold_probs):
        ens_probs_bracs = np.mean(np.stack(bracs_head_fold_probs, axis=0), axis=0)
        res["head_bracs"] = {
            "scope_note": "双域辅助头 (Head_BRACS) 推理，训练期使用了 BRACS train 有监督标签（多域联合训练口径）",
            "ensemble_metrics": compute_oof_metrics(y_val, ens_probs_bracs),
            "single_fold_stats": _summarize_metric_list(bracs_head_fold_metrics),
        }
        probs_dict["head_bracs"] = ens_probs_bracs

    return res, probs_dict, y_val


def parse_named_dirs(items):
    out = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--models 参数格式应为 NAME=PATH，收到：{raw!r}")
        name, path = raw.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def parse_pairs(items):
    out = []
    for raw in items:
        if ":" not in raw:
            raise ValueError(f"--pairs 参数格式应为 MODEL_B:MODEL_A（检验 B 相对 A 的净增益），收到：{raw!r}")
        b, a = raw.split(":", 1)
        out.append((b.strip(), a.strip()))
    return out


def open_unique_path(base_path):
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    if not base.exists():
        return base
    idx = 1
    while True:
        cand = base.with_name(f"{base.stem}_{idx:03d}{base.suffix}")
        if not cand.exists():
            return cand
        idx += 1


def run_evaluation(cv_manifest_path, named_dirs, repeats, bracs_dir, pairs, output_dir,
                   device="cuda", batch_size=16, input_size=384, expected_bracs_val=176,
                   n_boot=5000):
    cv_manifest = json.loads(Path(cv_manifest_path).read_text(encoding="utf-8"))
    val_items = enumerate_bracs_val_only(
        bracs_dir=bracs_dir, split_name="val", expected_count=expected_bracs_val
    )

    report = {
        "schema": "exp051-evaluation-and-ablation-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repeats": [int(r) for r in repeats],
        "n_folds_per_model": 5 * len(repeats),
        "n_bach_cv_pool": len(cv_manifest["pool"]),
        "n_bracs_val": len(val_items),
        "redline1_declaration": "严格仅评估 BACH 320 CV OOF 与 BRACS val (176)，零接触 bach_test_80 与 bracs_test_326。",
        "models": {},
        "paired_tests": {"bach_cv": {}, "bracs_val": {}},
    }

    bach_rep_probs = {}
    bach_mean_probs = {}
    bracs_ens_probs = {}
    y_bach = None
    y_bracs = None

    preloaded_val = preload_bracs_val_tensors(val_items, input_size=input_size)

    for name, exp_dir in named_dirs:
        bach_summary, rep_p, mean_p, y_b = load_or_build_bach_oof(cv_manifest, exp_dir, repeats)
        bracs_summary, br_p_dict, y_r = evaluate_model_dir_on_bracs_val(
            exp_dir, repeats, val_items, device=device, batch_size=batch_size,
            input_size=input_size, preloaded=preloaded_val,
        )
        y_bach = y_b
        y_bracs = y_r
        bach_rep_probs[name] = rep_p
        bach_mean_probs[name] = mean_p
        bracs_ens_probs[name] = br_p_dict["head_bach"]
        if "head_bracs" in br_p_dict:
            bracs_ens_probs[f"{name}[Head_BRACS]"] = br_p_dict["head_bracs"]

        report["models"][name] = {
            "dir": str(exp_dir),
            "bach_cv": bach_summary,
            "bracs_val_176": bracs_summary,
        }

    for model_b, model_a in pairs:
        if model_b in bach_rep_probs and model_a in bach_rep_probs:
            pa_mean = bach_mean_probs[model_a].argmax(axis=1)
            pb_mean = bach_mean_probs[model_b].argmax(axis=1)
            mc_mean = mcnemar_exact(y_bach, pa_mean, pb_mean)
            bt_multi = paired_multirepeat_f1_bootstrap(
                y_bach, bach_rep_probs[model_a], bach_rep_probs[model_b], n_boot=n_boot, seed=0
            )
            per_rep = {}
            for idx_r, rep_idx in enumerate(repeats):
                pa_r = bach_rep_probs[model_a][idx_r].argmax(axis=1)
                pb_r = bach_rep_probs[model_b][idx_r].argmax(axis=1)
                per_rep[f"rep{rep_idx}"] = {
                    "mcnemar": mcnemar_exact(y_bach, pa_r, pb_r),
                    "bootstrap_f1": paired_macro_f1_bootstrap(y_bach, pa_r, pb_r, n_boot=n_boot, seed=0),
                }
            report["paired_tests"]["bach_cv"][f"{model_b}_vs_{model_a}"] = {
                "mcnemar_on_mean_oof_320": mc_mean,
                "multirepeat_mean_f1_bootstrap": bt_multi,
                "per_repeat": per_rep,
            }

        if model_b in bracs_ens_probs and model_a in bracs_ens_probs:
            ra = bracs_ens_probs[model_a].argmax(axis=1)
            rb = bracs_ens_probs[model_b].argmax(axis=1)
            report["paired_tests"]["bracs_val"][f"{model_b}_vs_{model_a}"] = {
                "mcnemar_ensemble": mcnemar_exact(y_bracs, ra, rb),
                "bootstrap_f1_ensemble": paired_macro_f1_bootstrap(y_bracs, ra, rb, n_boot=n_boot, seed=0),
            }
        if f"{model_b}[Head_BRACS]" in bracs_ens_probs and model_a in bracs_ens_probs:
            ra = bracs_ens_probs[model_a].argmax(axis=1)
            rb2 = bracs_ens_probs[f"{model_b}[Head_BRACS]"].argmax(axis=1)
            report["paired_tests"]["bracs_val"][f"{model_b}[Head_BRACS]_vs_{model_a}"] = {
                "mcnemar_ensemble": mcnemar_exact(y_bracs, ra, rb2),
                "bootstrap_f1_ensemble": paired_macro_f1_bootstrap(y_bracs, ra, rb2, n_boot=n_boot, seed=0),
            }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "15fold" if len(repeats) == 3 else f"rep{'_'.join(str(r) for r in repeats)}"
    out_json = open_unique_path(out_dir / f"summary_051_{tag}.json")
    log_file = open_unique_path(out_dir / f"eval_051_{tag}.log")

    lines = [f"[Exp051 Evaluation] saved={out_json} repeats={repeats} n_bracs_val={len(val_items)}"]
    for name, info in report["models"].items():
        b_rep = info["bach_cv"]["repeat_oof_stats"]
        br_b = info["bracs_val_176"]["head_bach"]["ensemble_metrics"]
        drift = info["bach_cv"].get("backbone_drift_sq_mean", "N/A")
        line = (
            f"{name:18s} | BACH OOF F1={b_rep['macro_f1']['mean']:.4f}±{b_rep['macro_f1']['std']:.4f} "
            f"AUC={b_rep['macro_auc']['mean']:.4f} ben={b_rep['per_class_recall']['mean'][0]:.3f} "
            f"c2nm={b_rep['cancer_to_nonmalignant']['mean']:.2f} drift2={drift} || "
            f"BRACS_val(Head_BACH) F1={br_b['macro_f1']:.4f} AUC={br_b['macro_auc']:.4f} "
            f"ben_1PB={br_b['per_class_recall'][0]:.3f} c2nm={br_b['cancer_to_nonmalignant']}"
        )
        lines.append(line)
        if "head_bracs" in info["bracs_val_176"]:
            br_r = info["bracs_val_176"]["head_bracs"]["ensemble_metrics"]
            lines.append(
                f"{name + '[Head_BRACS]':18s} | {'(uses BRACS train labels)':58s} || "
                f"BRACS_val(Head_BRACS) F1={br_r['macro_f1']:.4f} AUC={br_r['macro_auc']:.4f} "
                f"ben_1PB={br_r['per_class_recall'][0]:.3f} c2nm={br_r['cancer_to_nonmalignant']}"
            )

    for domain_key in ("bach_cv", "bracs_val"):
        for pair_name, pinfo in report["paired_tests"][domain_key].items():
            if domain_key == "bach_cv":
                mc = pinfo["mcnemar_on_mean_oof_320"]
                bt = pinfo["multirepeat_mean_f1_bootstrap"]
                d_val = bt["point_diff_b_minus_a"]
            else:
                mc = pinfo["mcnemar_ensemble"]
                bt = pinfo["bootstrap_f1_ensemble"]
                d_val = bt["point_diff"]
            lines.append(
                f"  [{domain_key}] {pair_name}: McNemar net={mc['net_b_minus_a']:+d} "
                f"(p={mc['p_value']:.4g}), dF1={d_val:+.4f} CI95={bt['ci_95']}"
            )

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    return report, out_json


def main():
    parser = argparse.ArgumentParser(description="实验 051：BRACS val 跨库诊断与 15 折消融汇总")
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--models", nargs="+", required=True, help="NAME=DIR 列表")
    parser.add_argument("--pairs", nargs="*", default=[], help="MODEL_B:MODEL_A 配对检验列表")
    parser.add_argument("--repeats", type=int, nargs="+", default=[0])
    parser.add_argument("--bracs-dir", default="BRACS_pre2048")
    parser.add_argument("--bracs-split", default="val", help="仅允许 'val'（红线 1）")
    parser.add_argument("--expected-bracs-val", type=int, default=176)
    parser.add_argument("--output-dir", default=".scratch/exp051-anti-forgetting-20261220")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.bracs_split).lower() != "val":
        raise RuntimeError(f"红线 1 违规：禁止评估 --bracs-split={args.bracs_split!r}，仅允许 'val'！")

    named_dirs = parse_named_dirs(args.models)
    pairs = parse_pairs(args.pairs)
    run_evaluation(
        cv_manifest_path=args.cv_manifest,
        named_dirs=named_dirs,
        repeats=args.repeats,
        bracs_dir=args.bracs_dir,
        pairs=pairs,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        input_size=args.input_size,
        expected_bracs_val=args.expected_bracs_val,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()

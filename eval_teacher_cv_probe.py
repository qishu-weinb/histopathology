# -*- coding: utf-8 -*-
"""在冻结分组 5x3 CV 口径下评估离线病理基础模型老师特征（线性探针）。

特点：
- 严格只在每折 train 上拟合 StandardScaler 与 L2 LogisticRegression，在 val 折产出样本外概率。
- 不接触 test_sealed（80 张）。
- 自动对比 5 种特征视图：
    * whole_cls         : 整图 CLS
    * whole_cls_mean    : 整图 CLS + patch均值
    * patch_cls_mean    : 12 块局部图块 CLS 平均
    * patch_concat_mean : 12 块局部图块 (CLS + patch均值) 平均
    * global_local      : 整图 (CLS + patch均值) + 12 块 (CLS + patch均值) 拼接
- 仅在传入的 cache_dir 合同与 cv_manifest 严格匹配时运行。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cv_grouped_splits import compute_oof_metrics, mcnemar_exact, paired_macro_f1_bootstrap
from extract_teacher_features import canonical_sha256, check_cached_item
from feature_probe_manifest import sha256


def load_pool_features(cv_manifest_path, cache_dir):
    cv_manifest_path = Path(cv_manifest_path)
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    cache_dir = Path(cache_dir)
    contract = json.loads((cache_dir / "contract.json").read_text(encoding="utf-8"))
    if contract.get("pool_sha256") != cv_manifest["pool_sha256"]:
        raise ValueError("缓存合同 pool_sha256 与 CV 清单不一致。")
    contract_sha = canonical_sha256(contract)

    views = {
        "whole_cls": [],
        "whole_cls_mean": [],
        "patch_cls_mean": [],
        "patch_concat_mean": [],
        "global_local": [],
    }
    labels = []
    for row in cv_manifest["pool"]:
        item_path = cache_dir / "pool" / f"{Path(row['file']).stem}.pt"
        payload = check_cached_item(item_path, row, contract_sha)
        if payload is None:
            raise ValueError(f"缓存缺失或校验失败：{item_path}")
        wc = payload["whole_cls"].numpy()
        wm = payload["whole_mean"].numpy()
        pc = payload["patch_cls"].numpy()   # (12, D)
        pm = payload["patch_mean"].numpy()  # (12, D)

        w_cm = np.concatenate([wc, wm], axis=0)
        p_c = pc.mean(axis=0)
        p_cm = np.concatenate([pc.mean(axis=0), pm.mean(axis=0)], axis=0)
        gl = np.concatenate([w_cm, p_cm], axis=0)

        views["whole_cls"].append(wc)
        views["whole_cls_mean"].append(w_cm)
        views["patch_cls_mean"].append(p_c)
        views["patch_concat_mean"].append(p_cm)
        views["global_local"].append(gl)
        labels.append(int(row["label"]))

    for k in list(views):
        views[k] = np.stack(views[k], axis=0).astype(np.float32)
    return cv_manifest, contract, views, np.array(labels, dtype=np.int64)


def run_cv_logreg(X, y, cv_manifest, c_val=0.1):
    """在 5x3 分组 CV 上运行 L2 逻辑回归，返回每次 repeat 的全量 OOF 指标与均值。"""
    repeat_results = []
    for rep in cv_manifest["repeats"]:
        n = len(y)
        oof_probs = np.zeros((n, 4), dtype=np.float64)
        covered = np.zeros(n, dtype=bool)
        for fold in rep["folds"]:
            tr = fold["train_indices"]
            va = fold["val_indices"]
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr])
            X_va = scaler.transform(X[va])
            clf = LogisticRegression(
                C=float(c_val),
                max_iter=1000,
                solver="lbfgs",
                random_state=int(rep["seed"]) * 10 + int(fold["fold"]),
            )
            clf.fit(X_tr, y[tr])
            oof_probs[va] = clf.predict_proba(X_va)
            covered[va] = True
        if not covered.all():
            raise ValueError("OOF 未覆盖全部样本。")
        metrics = compute_oof_metrics(y, oof_probs)
        repeat_results.append({
            "repeat": rep["repeat"],
            "seed": rep["seed"],
            "metrics": metrics,
            "oof_probs": oof_probs,
        })

    mean_f1 = float(np.mean([r["metrics"]["macro_f1"] for r in repeat_results]))
    mean_auc = float(np.mean([r["metrics"]["macro_auc"] for r in repeat_results]))
    mean_acc = float(np.mean([r["metrics"]["acc"] for r in repeat_results]))
    mean_c2b = float(np.mean([r["metrics"]["cancer_to_benign"] for r in repeat_results]))
    mean_c2nm = float(np.mean([r["metrics"]["cancer_to_nonmalignant"] for r in repeat_results]))
    return {
        "C": float(c_val),
        "mean_acc": mean_acc,
        "mean_macro_f1": mean_f1,
        "mean_macro_auc": mean_auc,
        "mean_cancer_to_benign": mean_c2b,
        "mean_cancer_to_nonmalignant": mean_c2nm,
        "repeats": repeat_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--c-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    args = parser.parse_args()

    cv_manifest, contract, views, y = load_pool_features(args.cv_manifest, args.cache_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "model_key": contract["model_key"],
        "repo_id": contract["repo_id"],
        "cv_manifest_sha256": sha256(args.cv_manifest),
        "results": [],
    }
    best_entry = None
    best_probs = None

    for view_name, X in views.items():
        for c_val in args.c_grid:
            res = run_cv_logreg(X, y, cv_manifest, c_val=c_val)
            entry = {
                "view": view_name,
                "dim": int(X.shape[1]),
                "C": res["C"],
                "mean_acc": round(res["mean_acc"], 6),
                "mean_macro_f1": round(res["mean_macro_f1"], 6),
                "mean_macro_auc": round(res["mean_macro_auc"], 6),
                "mean_cancer_to_benign": round(res["mean_cancer_to_benign"], 2),
                "mean_cancer_to_nonmalignant": round(res["mean_cancer_to_nonmalignant"], 2),
                "rep0_metrics": res["repeats"][0]["metrics"],
            }
            summary["results"].append(entry)
            print(f"{view_name:18s} C={c_val:<5g} | F1={entry['mean_macro_f1']:.4f} "
                  f"AUC={entry['mean_macro_auc']:.4f} ACC={entry['mean_acc']:.4f} "
                  f"c->b={entry['mean_cancer_to_benign']:.1f} c->nm={entry['mean_cancer_to_nonmalignant']:.1f}")
            if best_entry is None or entry["mean_macro_f1"] > best_entry["mean_macro_f1"]:
                best_entry = entry
                best_probs = [r["oof_probs"] for r in res["repeats"]]

    summary["best"] = best_entry
    (out_dir / "probe_cv_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if best_probs is not None:
        np.savez(out_dir / "best_oof_probs.npz", **{f"rep{i}": p for i, p in enumerate(best_probs)})
    print("\nBest:", json.dumps(best_entry, ensure_ascii=False))


if __name__ == "__main__":
    main()

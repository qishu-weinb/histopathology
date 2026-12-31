"""Recompute 036 A validation metrics from saved full-precision probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import BACH_ORDINAL_RANKS, compute_metrics


def plain_metrics(labels, probs):
    raw = compute_metrics(labels, probs, ordinal_ranks=BACH_ORDINAL_RANKS)
    cm = raw["cm"]
    return {"count": int(len(labels)),
            "class_counts": np.bincount(labels, minlength=4).tolist(),
            "acc": raw["acc"], "auc": raw["auc"], "macro_f1": raw["macro_f1"],
            "recall": raw["recall"].tolist(), "cm": cm.tolist(),
            "cancer_as_benign": int(cm[1, 0] + cm[2, 0]),
            "cancer_as_nonmalignant": int(cm[1, 0] + cm[1, 3] + cm[2, 0] + cm[2, 3])}


def analyze(manifest, plan, paths):
    rows = manifest["val"]
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    ids = [Path(r["file"]).stem for r in rows]
    reference = plan["reference_exact"]
    runs = []
    for seed, path in enumerate(paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["recipe"]["seed"] != seed:
            raise ValueError("Seed/order mismatch")
        probs = np.asarray(checkpoint["val_probs"], dtype=np.float64)
        if probs.shape != (80, 4) or not np.array_equal(checkpoint["val_labels"], labels):
            raise ValueError("Validation identity or class order mismatch")
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-6):
            raise ValueError("Invalid probabilities")
        metrics = plain_metrics(labels, probs)
        wrong = [ids[i] for i in range(len(ids)) if probs[i].argmax() != labels[i]]
        p17 = np.asarray([r["patient_id"] == "17" for r in rows])
        known = np.asarray([r["patient_id"] is not None for r in rows])
        metrics.update(seed=seed, selected_epoch=int(checkpoint["epoch"]),
                       wrong_ids=wrong,
                       patient17=plain_metrics(labels[p17], probs[p17]),
                       other_known=plain_metrics(labels[known & ~p17], probs[known & ~p17]),
                       unknown=plain_metrics(labels[~known], probs[~known]))
        runs.append(metrics)
    mean_f1 = float(np.mean([r["macro_f1"] for r in runs]))
    mean_auc = float(np.mean([r["auc"] for r in runs]))
    mean_recall = np.mean([r["recall"] for r in runs], axis=0)
    rule = plan["adoption_rule"]
    tol = rule["comparison_tolerance"]
    checks = {
        "mean_macro_f1_gain_at_least_0.01": mean_f1 + tol >= rule["macro_f1_mean_min"],
        "paired_seeds_improved_at_least_2": sum(r["macro_f1"] > old + tol for r, old in zip(runs, reference["macro_f1_by_seed"])) >= 2,
        "mean_auc_not_lower": mean_auc + tol >= rule["macro_auc_mean_min"],
        "each_mean_recall_not_lower": bool(np.all(mean_recall + tol >= np.asarray(rule["recall_mean_min"]))),
        "cancer_to_benign_not_higher_each_seed": all(r["cancer_as_benign"] <= limit for r, limit in zip(runs, rule["cancer_as_benign_by_seed_max"])),
        "cancer_to_nonmalignant_not_higher_each_seed": all(r["cancer_as_nonmalignant"] <= limit for r, limit in zip(runs, rule["cancer_as_nonmalignant_by_seed_max"]))}
    return {"group": "A", "scope": "old repeatedly used val only; exploratory",
            "mean_macro_f1": mean_f1, "mean_auc": mean_auc,
            "mean_recall": mean_recall.tolist(), "checks": checks,
            "adopt_for_followup": all(checks.values()), "runs": runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--best", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.best) != 3:
        parser.error("Three --best paths in seed order required")
    result = analyze(json.loads(Path(args.manifest).read_text(encoding="utf-8")),
                     json.loads(Path(args.plan).read_text(encoding="utf-8")), args.best)
    output = Path(args.output)
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if output.exists() and output.read_text(encoding="utf-8") != serialized:
        raise ValueError("Existing analysis differs; refuse to overwrite")
    if not output.exists():
        output.write_text(serialized, encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

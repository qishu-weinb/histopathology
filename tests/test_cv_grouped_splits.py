# -*- coding: utf-8 -*-
"""分组 5x3 CV 划分与配对检验测试（unittest）。"""
import unittest
from pathlib import Path

import numpy as np

from cv_grouped_splits import (
    build_balanced_grouped_kfold,
    build_cv_manifest,
    compute_oof_metrics,
    mcnemar_exact,
    paired_macro_f1_bootstrap,
)

REF_SPLIT = Path("checkpoints_bach_ref032_20261029/seed0/split.json")


def _synthetic_pool():
    rows = []
    for i in range(21):
        rows.append({"file": f"Benign/p1_{i}.tif", "label": 0, "patient_id": "1", "group_id": "patient:1"})
    for i in range(14):
        rows.append({"file": f"Benign/p2_{i}.tif", "label": 0, "patient_id": "2", "group_id": "patient:2"})
    for c, cname in enumerate(["Benign", "InSitu", "Invasive", "Normal"]):
        start = 35 if c == 0 else 0
        for i in range(start, 80):
            rows.append({
                "file": f"{cname}/u_{c}_{i}.tif",
                "label": c,
                "patient_id": None,
                "group_id": f"unknown:u_{c}_{i}",
            })
    return rows


class TestCvGroupedSplits(unittest.TestCase):
    def test_balanced_kfold_no_group_leak_and_balanced(self):
        pool = _synthetic_pool()
        folds = build_balanced_grouped_kfold(pool, n_splits=5, seed=0)
        self.assertEqual(len(folds), 5)
        seen = []
        for f in folds:
            tr_g = {pool[i]["group_id"] for i in f["train_indices"]}
            va_g = {pool[i]["group_id"] for i in f["val_indices"]}
            self.assertFalse(tr_g & va_g)
            self.assertEqual(f["n_train"] + f["n_val"], 320)
            self.assertLessEqual(f["val_class_counts"][0], 21)
            self.assertGreaterEqual(min(f["val_class_counts"]), 14)
            seen.extend(f["val_indices"])
        self.assertEqual(sorted(seen), list(range(320)))

    def test_different_repeat_seeds_produce_distinct_folds(self):
        pool = _synthetic_pool()
        f0 = build_balanced_grouped_kfold(pool, n_splits=5, seed=0)
        f1 = build_balanced_grouped_kfold(pool, n_splits=5, seed=1)
        self.assertNotEqual([x["val_indices"] for x in f0], [x["val_indices"] for x in f1])

    def test_real_bach_reference_split_manifest(self):
        if not REF_SPLIT.is_file():
            self.skipTest("reference split not present")
        manifest = build_cv_manifest(REF_SPLIT, n_splits=5, repeat_seeds=(0, 1, 2))
        self.assertEqual(manifest["pool_size"], 320)
        self.assertEqual(manifest["test_sealed_size"], 80)
        self.assertFalse(manifest["unknown_patient_independence_verified"])
        pool_g = {r["group_id"] for r in manifest["pool"]}
        test_g = {r["group_id"] for r in manifest["test_sealed"]}
        self.assertFalse(pool_g & test_g)
        for rep in manifest["repeats"]:
            for f in rep["folds"]:
                self.assertGreaterEqual(min(f["val_class_counts"]), 14)
                self.assertLessEqual(max(f["val_class_counts"]), 21)

    def test_mcnemar_and_bootstrap_and_oof(self):
        y = np.array([0, 1, 2, 3] * 20)
        pred_a = y.copy()
        pred_a[:10] = 0
        pred_b = y.copy()
        pred_b[:2] = 0
        mc = mcnemar_exact(y, pred_a, pred_b)
        self.assertGreater(mc["net_b_minus_a"], 0)
        self.assertEqual(mc["n_a_only_correct"], 0)
        self.assertLess(mc["p_value"], 0.05)

        bs = paired_macro_f1_bootstrap(y, pred_a, pred_b, n_boot=500, seed=42)
        self.assertGreater(bs["point_diff"], 0)
        self.assertGreater(bs["ci_95"][0], 0)

        probs = np.full((len(y), 4), 0.05)
        for i, p in enumerate(pred_a):
            probs[i, p] = 0.85
        oof = compute_oof_metrics(y, probs, pred_a)
        self.assertEqual(oof["n"], 80)
        self.assertGreaterEqual(oof["cancer_to_benign"], 1)
        self.assertGreaterEqual(oof["cancer_to_nonmalignant"], oof["cancer_to_benign"])


if __name__ == "__main__":
    unittest.main()

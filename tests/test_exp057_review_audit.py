# -*- coding: utf-8 -*-
"""Unit tests for exp057_review_audit statistical primitives."""
import numpy as np

from exp057_review_audit import (
    compute_binary_decision_rules,
    exact_mcnemar_two_sided,
    holm_bonferroni,
    paired_cluster_bootstrap_f1,
)


def test_exact_mcnemar_known_table2_cases():
    # 10 / 2 -> p = 2 * (1 + 12 + 66) / 4096 = 158/4096 = 0.03857421875
    y = np.zeros(20, dtype=np.int64)
    pa = np.zeros(20, dtype=np.int64)
    pb = np.zeros(20, dtype=np.int64)
    pb[:10] = 1  # A correct, B wrong (10)
    pa[10:12] = 1  # A wrong, B correct (2)
    res = exact_mcnemar_two_sided(y, pa, pb)
    assert res["b_a_only_correct"] == 10
    assert res["c_b_only_correct"] == 2
    assert abs(res["p_two_sided"] - 0.038574) < 1e-5

    # 6 / 2 -> p = 2 * (1 + 8 + 28) / 256 = 74/256 = 0.2890625
    pa2 = np.zeros(20, dtype=np.int64)
    pb2 = np.zeros(20, dtype=np.int64)
    pb2[:6] = 1
    pa2[6:8] = 1
    res2 = exact_mcnemar_two_sided(y, pa2, pb2)
    assert res2["b_a_only_correct"] == 6
    assert res2["c_b_only_correct"] == 2
    assert abs(res2["p_two_sided"] - 0.289063) < 1e-5


def test_binary_decision_rules_consistency():
    # 4 non-malignant (cls 0, 3) and 4 malignant (cls 1, 2)
    y = np.array([0, 0, 3, 3, 1, 1, 2, 2], dtype=np.int64)
    # Sample 0: non-malignant with p=[0.45, 0.30, 0.25, 0.0] -> argmax=0 (TN), q_mal=0.55 (FP!)
    probs = np.array([
        [0.45, 0.30, 0.25, 0.00],
        [0.90, 0.05, 0.05, 0.00],
        [0.05, 0.05, 0.05, 0.85],
        [0.05, 0.05, 0.05, 0.85],
        [0.05, 0.85, 0.05, 0.05],
        [0.05, 0.85, 0.05, 0.05],
        [0.05, 0.05, 0.85, 0.05],
        [0.05, 0.05, 0.85, 0.05],
    ], dtype=np.float64)
    res = compute_binary_decision_rules(y, [probs])
    # argmax: 0 FP -> spec 1.0; q_mal>=0.5: 1 FP -> spec 0.75
    assert res["argmax"]["mean_fp"] == 0.0
    assert res["argmax"]["mean_spec"] == 1.0
    assert res["q_mal_05"]["mean_fp"] == 1.0
    assert res["q_mal_05"]["mean_spec"] == 0.75


def test_holm_bonferroni_monotonic():
    out = holm_bonferroni([("a", 0.0184), ("b", 0.0232)])
    assert out[0]["name"] == "a" and abs(out[0]["p_holm"] - 0.0368) < 1e-5
    assert out[1]["name"] == "b" and abs(out[1]["p_holm"] - 0.0368) < 1e-5


def test_cluster_bootstrap_zero_diff_and_floor():
    y = np.array([0, 1, 2, 3] * 10, dtype=np.int64)
    g = [f"g{i // 2}" for i in range(40)]
    res = paired_cluster_bootstrap_f1(y, [y], [y], g, n_boot=200, seed=0)
    assert res["point_diff_a_minus_b"] == 0.0
    assert res["n_clusters"] == 20
    assert res["p_two_sided_plus1"] == 1.0

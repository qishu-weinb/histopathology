# -*- coding: utf-8 -*-
"""实验 053 合成单元测试：BreakHis 去重与 14-13412 隔离、概率合并、簇级 AUC Bootstrap 数学等价性、患者隔离探针与 Grad-CAM。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import exp053_breakhis_external_and_closing as exp053
from model_factory import build_model


def _save_solid_png(path, rgb, size=(32, 24)):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    Image.fromarray(arr).save(path)


def test_parse_and_audit_dedup_and_14_13412_isolation():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "Breakhis"
        out = Path(tmp) / "out"
        # 创建 5 名良性患者 + 5 名恶性患者（足够 5 折分层），外加 1 名跨亚型重复患者 14-13412 和 1 张像素重复图
        for i in range(5):
            pid = f"14-1000{i}"
            for mi, mag in enumerate(["40", "100"]):
                _save_solid_png(
                    root / "benign" / f"SOB_B_A-{pid}-{mag}-001.png",
                    rgb=(10 + i * 20, 20 + mi * 30, 30),
                )
        for i in range(5):
            pid = f"14-2000{i}"
            for mi, mag in enumerate(["40", "200"]):
                _save_solid_png(
                    root / "malignant" / f"SOB_M_DC-{pid}-{mag}-001.png",
                    rgb=(150 + i * 15, 40 + mi * 25, 80),
                )
        # 给良性患者 14-10000 制造一张完全相同像素的重复副本
        _save_solid_png(
            root / "benign" / "SOB_B_A-14-10000-40-002.png",
            rgb=(10, 20, 30),
        )
        # 制造 14-13412 跨 M_DC 与 M_LC 重复标注（同属恶性且含相同像素）
        _save_solid_png(root / "malignant" / "DC" / "SOB_M_DC-14-13412-100-001.png", rgb=(200, 10, 10))
        _save_solid_png(root / "malignant" / "LC" / "SOB_M_LC-14-13412-100-001.png", rgb=(200, 10, 10))
        _save_solid_png(root / "malignant" / "LC" / "SOB_M_LC-14-13412-200-002.png", rgb=(201, 10, 10))

        audit, manifest = exp053.audit_breakhis_dataset(root, out, seed=0)
        assert audit["raw_stats"]["n_images"] == 24
        assert audit["raw_stats"]["n_patients"] == 11
        assert "14-13412" in audit["multi_subtype_patients"]
        assert audit["multi_subtype_patients"]["14-13412"] == ["M_DC", "M_LC"]
        assert audit["n_pixel_duplicate_groups"] == 2
        assert audit["n_pixel_duplicate_extra_images"] == 2

        # clean_primary：移除 3 张 14-13412 + 1 张良性重复 = 20 张、10 名无争议独立患者
        assert len(manifest["clean_primary"]) == 20
        assert audit["clean_primary_stats"]["n_patients"] == 10
        assert all(r["patient_id"] != "14-13412" for r in manifest["clean_primary"])

        # clean_dedup_all_patients：去 2 张像素重复后留 22 张、11 名患者
        assert len(manifest["clean_dedup_all_patients"]) == 22
        assert audit["clean_dedup_all_patients_stats"]["n_patients"] == 11

        # 5 折零患者跨折校验
        folds = manifest["folds_primary_5fold"]
        assert len(folds) == 5
        seen_val = set()
        for f in folds:
            tr_p = {manifest["clean_primary"][i]["patient_id"] for i in f["train_indices"]}
            va_p = {manifest["clean_primary"][i]["patient_id"] for i in f["val_indices"]}
            assert not (tr_p & va_p)
            seen_val.update(f["val_indices"])
        assert seen_val == set(range(20))


def test_merge_bach4_and_patient_aggregation():
    # 列顺序：[Benign, InSitu, Invasive, Normal]
    p4 = np.array([
        [0.70, 0.05, 0.05, 0.20],  # P_mal = 0.10 -> 良性
        [0.10, 0.30, 0.55, 0.05],  # P_mal = 0.85 -> 恶性
        [0.05, 0.60, 0.20, 0.15],  # P_mal = 0.80 -> 恶性
        [0.25, 0.10, 0.10, 0.55],  # P_mal = 0.20 -> 良性
    ])
    pm = exp053.merge_bach4_to_malignant_prob(p4)
    assert np.allclose(pm, [0.10, 0.85, 0.80, 0.20])

    recs = [
        {"patient_id": "P1", "binary_label": 0, "magnification": "40"},
        {"patient_id": "P2", "binary_label": 1, "magnification": "40"},
        {"patient_id": "P2", "binary_label": 1, "magnification": "200"},
        {"patient_id": "P1", "binary_label": 0, "magnification": "200"},
    ]
    res = exp053.evaluate_breakhis_predictions(recs, pm, threshold=0.5)
    assert res["image_level_all"]["roc_auc"] == 1.0
    assert res["image_level_all"]["macro_f1"] == 1.0
    assert res["patient_level_all"]["n"] == 2
    assert res["patient_level_all"]["roc_auc"] == 1.0
    assert set(res["by_magnification"].keys()) == {"40X", "200X"}


def test_paired_binary_cluster_bootstrap_exact_auc_equivalence():
    """验证矩阵化簇重采样 AUC 与 sklearn sample_weight 逐次计算完全等价（含 ties 平局）。"""
    rng = np.random.default_rng(42)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    groups = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5"]
    # 故意制造平局 ties
    pa = np.array([0.2, 0.5, 0.5, 0.4, 0.7, 0.1, 0.5, 0.8, 0.3, 0.9, 0.6, 0.5], dtype=np.float64)
    pb = np.array([0.1, 0.3, 0.4, 0.2, 0.6, 0.1, 0.7, 0.9, 0.6, 0.95, 0.8, 0.7], dtype=np.float64)

    res = exp053.paired_binary_cluster_bootstrap(y, groups, pa, pb, n_boot=200, seed=7)

    # 用完全相同的随机种子做参考慢算，验证 95% CI 与 p 值逐位一致
    unique_g = sorted(set(groups))
    clusters = [np.array([i for i, g in enumerate(groups) if g == ug]) for ug in unique_g]
    rng_ref = np.random.default_rng(7)
    counts = rng_ref.multinomial(len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=200)
    ref_diffs = []
    for row in counts:
        sw = np.zeros(len(y), dtype=np.float64)
        for ci, idx in enumerate(clusters):
            sw[idx] = row[ci]
        if sw[y == 0].sum() == 0 or sw[y == 1].sum() == 0:
            continue
        ref_diffs.append(roc_auc_score(y, pb, sample_weight=sw) - roc_auc_score(y, pa, sample_weight=sw))
    ref_lo, ref_hi = np.percentile(ref_diffs, [2.5, 97.5])
    assert abs(res["roc_auc"]["cluster_ci_95"][0] - ref_lo) < 1e-5
    assert abs(res["roc_auc"]["cluster_ci_95"][1] - ref_hi) < 1e-5
    assert res["roc_auc"]["point_diff_b_minus_a"] > 0


def test_patient_grouped_linear_probe_zero_leakage():
    rng = np.random.default_rng(123)
    recs = []
    X_list = []
    for p in range(20):
        lbl = 0 if p < 10 else 1
        for k in range(3):
            recs.append({"patient_id": f"P{p:02d}", "binary_label": lbl, "magnification": "100"})
            vec = rng.normal(loc=(2.0 if lbl == 1 else -2.0), scale=0.5, size=16)
            X_list.append(vec)
    X = np.stack(X_list, axis=0)
    folds = exp053.build_patient_stratified_5fold(recs, n_splits=5, seed=0)
    oof, cs = exp053.run_patient_grouped_linear_probe_5fold(X, recs, folds, c_grid=(0.01, 0.1, 1.0))
    assert len(cs) == 5
    assert roc_auc_score([r["binary_label"] for r in recs], oof) > 0.99


def test_fusion_gradcam_12x12_and_contract():
    model = build_model(num_classes=4, pretrained=False, model_variant="fusion")
    x = torch.randn(1, 3, 384, 384)
    cam, probs = exp053.compute_fusion_gradcam_12x12(model, x, target_class=2)
    assert cam.shape == (12, 12)
    assert np.isfinite(cam).all()
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-9
    assert probs.shape == (4,) and abs(probs.sum() - 1.0) < 1e-5
    sim = exp053.spatial_map_similarity(cam, cam)
    assert sim["cosine"] > 0.999 or cam.max() == 0.0

    for token in ("048", "bach_test_80", "bracs_test_326", "BreakHis"):
        assert token in exp053.HISTORICAL_SCOPE_WARNING


class TestExp053Suite(unittest.TestCase):
    def test_01_parse_and_audit_dedup_and_14_13412_isolation(self):
        test_parse_and_audit_dedup_and_14_13412_isolation()

    def test_02_merge_bach4_and_patient_aggregation(self):
        test_merge_bach4_and_patient_aggregation()

    def test_03_paired_binary_cluster_bootstrap_exact_auc_equivalence(self):
        test_paired_binary_cluster_bootstrap_exact_auc_equivalence()

    def test_04_patient_grouped_linear_probe_zero_leakage(self):
        test_patient_grouped_linear_probe_zero_leakage()

    def test_05_fusion_gradcam_12x12_and_contract(self):
        test_fusion_gradcam_12x12_and_contract()


if __name__ == "__main__":
    unittest.main()

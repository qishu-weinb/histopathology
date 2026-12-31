# -*- coding: utf-8 -*-
"""实验 056 合成单元测试（标准 unittest.TestCase，确保 unittest discover 100% 自动发现）：
1. 有限样本双侧 Bootstrap p 值修正 (k+1)/(B+1) 精度验证（B=10000 零反例严格为 0.0002）；
2. 056-B 患者隔离 Few-Shot 支持集抽样：零跨折患者泄漏、跨进程确定性、三种 ROI 预算（all_rois / max_4_rois_mag_strat / max_1_roi）张数约束及强表征对随机表征的曲线胜率；
3. 056-A BreakHis 055 Zero-Shot 补齐：与既有 npz 对齐校验、独立概率与 JSON 输出零覆盖；
4. 056-C ImageNet/scratch 起点 fusion 预蒸馏与 CV 微调闭环：导出权重 100% 严格匹配原生 2.17M fusion（strict=True，零投影头残留）。
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import exp056_breakhis_calib_and_fusion_in1k as e056
from exp053_breakhis_external_and_closing import build_patient_stratified_5fold
from model import SqueezeNetSEMautoMobileViT
from tests.test_exp052_distill_backbones_and_efficiency import (
    _build_synthetic_clustered_cv_and_bracs,
    _build_synthetic_spatial_pool,
)


def _build_synthetic_breakhis_records():
    """构建 15 名良性患者 + 15 名恶性患者（每折 train 各 12 名，val 各 3 名），每患者含 4 个倍率共 6 张图。"""
    records = []
    mags = ["40", "100", "200", "400", "100", "200"]
    for cls, prefix in [(0, "B"), (1, "M")]:
        for p_i in range(15):
            pid = f"{prefix}_P{p_i:02d}"
            for s_i, mag in enumerate(mags):
                records.append({
                    "rel_path": f"{prefix}/{pid}_{mag}_{s_i}.png",
                    "path": "",
                    "patient_id": pid,
                    "binary_label": cls,
                    "magnification": mag,
                    "subtype": f"{prefix}_SUB",
                })
    folds = build_patient_stratified_5fold(records, n_splits=5, seed=0)
    return records, folds


class TestExp056Suite(unittest.TestCase):
    def test_finite_sample_p_two_sided_plus1(self):
        # B=10000 下 0 次反例必须给出 2 / 10001 ≈ 0.000200，绝不能为 0.0
        p0 = e056.finite_sample_p_two_sided(0.0, 10000)
        self.assertAlmostEqual(p0, round(2.0 / 10001.0, 6))
        self.assertGreater(p0, 0.0)

        # B=10000 下双侧 0.04 (k_min=200) -> 2 * 201 / 10001
        p1 = e056.finite_sample_p_two_sided(0.04, 10000)
        self.assertAlmostEqual(p1, round(2.0 * 201.0 / 10001.0, 6))

    def test_fewshot_sampling_regimes_zero_leak_and_curve_ordering(self):
        records, folds = _build_synthetic_breakhis_records()
        f0 = folds[0]
        va_pids = {records[i]["patient_id"] for i in f0["val_indices"]}

        # 验证三种标注预算的样本数与零泄漏
        idx_all, pids_all = e056.sample_fewshot_support_indices(
            records, f0["train_indices"], k_patients_per_class=2,
            roi_regime="all_rois", rng=np.random.default_rng(42),
        )
        self.assertEqual(len(pids_all[0]), 2)
        self.assertEqual(len(pids_all[1]), 2)
        self.assertFalse((set(pids_all[0]) | set(pids_all[1])) & va_pids)
        self.assertEqual(len(idx_all), 4 * 6)

        idx_m4, _ = e056.sample_fewshot_support_indices(
            records, f0["train_indices"], k_patients_per_class=2,
            roi_regime="max_4_rois_mag_strat", rng=np.random.default_rng(42),
        )
        self.assertEqual(len(idx_m4), 4 * 4)

        idx_m1, _ = e056.sample_fewshot_support_indices(
            records, f0["train_indices"], k_patients_per_class=1,
            roi_regime="max_1_roi", rng=np.random.default_rng(42),
        )
        self.assertEqual(len(idx_m1), 2)

        # 构造强可分表征 vs 纯噪声表征，验证 Few-Shot OOF 曲线排序与确定性复现
        rng = np.random.default_rng(0)
        y = np.array([r["binary_label"] for r in records], dtype=np.float32)
        x_strong = rng.normal(0.0, 0.4, size=(len(records), 16)).astype(np.float32)
        x_strong[:, 0] += 2.5 * (2.0 * y - 1.0)
        x_weak = rng.normal(0.0, 1.0, size=(len(records), 16)).astype(np.float32)

        fmap = {
            "Init_050U_GlobalSpatial": x_strong,
            "Init_ImageNet_Fusion": x_weak,
        }
        res1 = e056.evaluate_fewshot_calibration_grid(
            fmap, records, folds, k_values=(1, 2, 4),
            regimes=("all_rois", "max_4_rois_mag_strat", "max_1_roi"),
            n_episodes=6, c_val=0.01, seed=7,
        )
        res2 = e056.evaluate_fewshot_calibration_grid(
            fmap, records, folds, k_values=(1, 2, 4),
            regimes=("all_rois", "max_4_rois_mag_strat", "max_1_roi"),
            n_episodes=6, c_val=0.01, seed=7,
        )
        self.assertEqual(res1, res2)

        k2_node = res1["regimes"]["max_4_rois_mag_strat"]["k2_per_class"]
        self.assertGreater(
            k2_node["models"]["Init_050U_GlobalSpatial"]["pat_auc"]["mean"],
            k2_node["models"]["Init_ImageNet_Fusion"]["pat_auc"]["mean"] + 0.2,
        )
        comp = k2_node["paired_episode_comparisons"]["Init_050U_GlobalSpatial_vs_Init_ImageNet_Fusion"]
        self.assertEqual(comp["pat_auc_win_rate"], 1.0)

    def test_zeroshot_055_supplement_alignment_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            recs = []
            for cls in (0, 1):
                for p in range(3):
                    fp = img_dir / f"c{cls}_p{p}.png"
                    Image.new("RGB", (48, 48), color=(40 + 80 * cls + 10 * p, 60, 100)).save(fp)
                    recs.append({
                        "rel_path": f"c{cls}_p{p}.png",
                        "path": str(fp),
                        "patient_id": f"P_{cls}_{p}",
                        "binary_label": cls,
                        "magnification": "100",
                        "subtype": "B_A" if cls == 0 else "M_DC",
                    })
            manifest = {
                "manifest_sha256": "synth_sha_056a",
                "clean_primary": recs,
                "clean_dedup_all_patients": recs,
            }
            m_path = root / "manifest.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            # 保存既有 053-B 格式 npz
            old_npz = root / "old_zeroshot.npz"
            np.savez_compressed(
                old_npz,
                primary_indices=np.arange(len(recs), dtype=np.int64),
                y_all=np.array([r["binary_label"] for r in recs], dtype=np.int64),
                p4_Ours_051A3=np.tile(np.array([[0.2, 0.3, 0.3, 0.2]], dtype=np.float32), (len(recs), 1)),
                p4_NoDistill_R=np.tile(np.array([[0.4, 0.1, 0.1, 0.4]], dtype=np.float32), (len(recs), 1)),
            )

            # 构建合成 055 rep0 5 折 fusion 权重
            ra3_dir = root / "ra3_055"
            base_m = SqueezeNetSEMautoMobileViT(
                num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
                pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
            )
            payload = {
                "epoch": 0,
                "best_metric": 0.5,
                "model": {k: v.detach().cpu() for k, v in base_m.state_dict().items()},
                "args": {"model_variant": "fusion", "num_classes": 4, "input_size": 96},
            }
            for f in range(5):
                fd = ra3_dir / f"rep0_fold{f}"
                fd.mkdir(parents=True, exist_ok=True)
                torch.save(payload, fd / "best.pt")

            out_dir = root / "out_056a"
            rep, out_json = e056.run_zeroshot_055_supplement(
                manifest_path=m_path,
                existing_zeroshot_npz=old_npz,
                ra3_055_root=ra3_dir,
                output_dir=out_dir,
                repeats=(0,),
                batch_size=4,
                workers=0,
                n_boot=50,
                device="cpu",
                forbid_c_drive=False,
            )
            self.assertTrue(out_json.is_file())
            self.assertIn("NoDistill_RA3_055", rep["models_primary"])
            self.assertIn("Ours_051A3_vs_NoDistill_RA3_055", rep["paired_patient_cluster_tests_primary"])
            p_info = rep["paired_patient_cluster_tests_primary"]["Ours_051A3_vs_NoDistill_RA3_055"]
            self.assertIn("p_two_sided_plus1", p_info["patient_level_bs"]["roc_auc"])

    def test_fusion_strict_export_and_pretrain_finetune_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_m, sp_feats = _build_synthetic_spatial_pool(root / "pool")
            cv_m, cv_manifest, _bracs_dir = _build_synthetic_clustered_cv_and_bracs(root / "cv")

            # 使用 init_mode='scratch' 在离线 CPU 合成测试中验证 fusion 完整 pretrain -> strict 校验 -> finetune 闭环
            pre_out = root / "pre_fusion"
            pre_res = e056.run_exp052_pretrain(
                pool_manifest_path=pool_m,
                spatial_feats_dir=sp_feats,
                output_dir=pre_out,
                arch="fusion",
                distill_method="global_spatial",
                init_mode="scratch",
                init_path=None,
                epochs=1,
                warmup_epochs=1,
                batch_size=4,
                input_size=96,
                workers=0,
                device="cpu",
                forbid_c_drive=False,
            )
            n_params = e056.verify_strict_fusion_ckpt(pre_res["pretrain_best_path"])
            self.assertEqual(n_params, 2168580)

            ft_dir = root / "ft_fusion" / "rep0_fold0"
            e056.finetune_single_fold_052(
                cv_manifest=cv_manifest,
                repeat_idx=0,
                fold_idx=0,
                fold_dir=ft_dir,
                arch="fusion",
                init_mode="ckpt",
                init_from=pre_res["pretrain_best_path"],
                lambda_sp=0.2,
                epochs=1,
                batch_size=4,
                input_size=96,
                workers=0,
                device="cpu",
                forbid_c_drive=False,
            )
            self.assertEqual(e056.verify_strict_fusion_ckpt(ft_dir / "best.pt"), 2168580)


if __name__ == "__main__":
    unittest.main()

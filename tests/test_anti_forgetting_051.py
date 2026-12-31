# -*- coding: utf-8 -*-
"""实验 051 流形锚定防遗忘微调（L2-SP & 双域解耦分类头）及 15 折评估器合成单元测试。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import eval_051_bracs_val_and_15fold as e051
import train_cv_anti_forgetting_051 as t051
from eval_sealed_test_and_bracs import load_validated_fusion_model
from model import SqueezeNetSEMautoMobileViT


def _make_synthetic_init_ckpt(path):
    model = SqueezeNetSEMautoMobileViT(
        num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
        pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
    )
    payload = {
        "epoch": 28,
        "best_metric": 0.876,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "args": {
            "model_variant": "fusion",
            "num_classes": 4,
            "class_labels": ["Benign", "InSitu", "Invasive", "Normal"],
            "fusion_dim": 512,
            "dropout": 0.5,
            "se_ratio": 32,
            "vit_variant": "mobilevit_xxs",
            "input_size": 384,
            "resize_mode": "stretch",
            "ordinal": False,
        },
    }
    torch.save(payload, path)
    return model


def _build_synthetic_bach_and_bracs(root: Path):
    """构建微型 4 类 BACH CV 清单（20 张池 + 4 张封存 test，5 折 x 2 repeats）及微型 BRACS train/val。"""
    data_dir = root / "BACH"
    photos = data_dir / "Photos"
    classes = ["Benign", "InSitu", "Invasive", "Normal"]
    pool = []
    for lbl, cname in enumerate(classes):
        (photos / cname).mkdir(parents=True, exist_ok=True)
        for j in range(5):
            rel = f"{cname}/{cname.lower()}_{j:03d}.png"
            Image.new("RGB", (64, 64), color=(40 * lbl + 10 * j, 80, 150)).save(photos / rel)
            pool.append({
                "file": rel,
                "label": lbl,
                "source_id": f"{cname}_{j}",
                "group_id": f"grp_{cname}_{j}",
            })

    test_sealed = []
    for lbl, cname in enumerate(classes):
        rel = f"{cname}/{cname.lower()}_sealed.png"
        Image.new("RGB", (64, 64), color=(200, 40 * lbl, 90)).save(photos / rel)
        test_sealed.append({
            "file": rel,
            "label": lbl,
            "source_id": f"{cname}_sealed",
            "group_id": f"grp_sealed_{lbl}",
        })

    repeats = []
    for rep_idx in range(2):
        folds = []
        for f_idx in range(5):
            # 每折每类恰好取第 (f_idx + rep_idx) % 5 张做 val（共 4 张四类全覆盖，保证 OvR AUC 可计算）
            val_indices = [lbl * 5 + ((f_idx + rep_idx) % 5) for lbl in range(4)]
            train_indices = [i for i in range(20) if i not in val_indices]
            folds.append({"fold": f_idx, "train_indices": train_indices, "val_indices": val_indices})
        repeats.append({"repeat": rep_idx, "seed": 100 + rep_idx, "folds": folds})

    cv_manifest = {
        "schema": "bach-grouped-cv-v1",
        "data_dir": str(data_dir),
        "grouping": {"policy": "synthetic"},
        "pool": pool,
        "test_sealed": test_sealed,
        "repeats": repeats,
    }
    manifest_path = root / "cv_manifest.json"
    manifest_path.write_text(json.dumps(cv_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    bracs_dir = root / "BRACS_synth"
    folder_specs = [("0_N", "N"), ("1_PB", "PB"), ("5_DCIS", "DCIS"), ("6_IC", "IC")]
    for split_name, wsi_prefix in [("train", "10"), ("val", "20")]:
        for folder, sub in folder_specs:
            fdir = bracs_dir / split_name / folder
            fdir.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                fn = f"BRACS_{wsi_prefix}{k}_{sub}_{k + 1}.png"
                Image.new("RGB", (64, 64), color=(60 + 20 * k, 110, 140)).save(fdir / fn)

    return manifest_path, cv_manifest, bracs_dir


class TestAntiForgetting051(unittest.TestCase):
    def test_extract_gap_features_matches_native_forward_exact(self):
        model = SqueezeNetSEMautoMobileViT(num_classes=4, pretrained=False, model_variant="fusion")
        model.eval()
        x = torch.randn(2, 3, 96, 96)
        with torch.no_grad():
            native_logits = model(x)
            gap = t051.extract_gap_features(model, x)
            reconstructed = model.fc(gap)
        self.assertEqual(tuple(gap.shape), (2, 512))
        self.assertTrue(torch.allclose(native_logits, reconstructed, atol=1e-6))

    def test_transforms_match_train_py_bach_whole(self):
        train_tf, eval_tf = t051.build_bach_whole_transforms(384)
        cj = next(t for t in train_tf.transforms if isinstance(t, transforms.ColorJitter))
        self.assertEqual(tuple(cj.brightness), (0.8, 1.2))
        self.assertEqual(tuple(cj.contrast), (0.8, 1.2))
        self.assertIsNone(cj.saturation)
        self.assertIsNone(cj.hue)
        self.assertEqual(len(eval_tf.transforms), 3)

    def test_l2sp_penalty_decouples_backbone_wd_and_excludes_fc(self):
        model = SqueezeNetSEMautoMobileViT(num_classes=4, pretrained=False, model_variant="fusion")
        anchor = t051.snapshot_backbone_anchor(model, device="cpu")
        opt, _, bb_wd = t051.build_optimizer_and_scheduler(
            model, bracs_head=None, epochs=10, lr=2e-5, min_lr=2e-6,
            fc_lr=5e-4, fc_min_lr=5e-5, weight_decay=1e-4, lambda_sp=0.2,
        )
        self.assertEqual(bb_wd, 0.0)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.0)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 1e-4)

        # 修改 fc 参数不应产生任何 L2-SP 损失
        with torch.no_grad():
            model.fc.weight.add_(3.5)
        loss_fc_only, drift_fc_only = t051.compute_l2sp_loss(model, anchor, lambda_sp=0.4)
        self.assertAlmostEqual(float(loss_fc_only.item()), 0.0, places=7)
        self.assertAlmostEqual(drift_fc_only, 0.0, places=7)

        # 修改主干参数（使用二进制精确值 0.125 = 2^-3 避免 float32 十进制表示舍入）应精确产生 0.5 * lambda_sp * sum(delta^2)
        with torch.no_grad():
            model.fusion_conv.weight.add_(0.125)
        expected_sq = float(model.fusion_conv.weight.numel()) * (0.125 ** 2)
        loss_bb, drift_bb = t051.compute_l2sp_loss(model, anchor, lambda_sp=0.5)
        self.assertAlmostEqual(drift_bb, expected_sq, places=5)
        self.assertAlmostEqual(float(loss_bb.item()), 0.5 * 0.5 * expected_sq, places=5)

    def test_redline1_blocks_sealed_test_and_bracs_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, cv_manifest, bracs_dir = _build_synthetic_bach_and_bracs(root)

            # 1) BACH test_sealed 混入 train 或 val 必须抛 RuntimeError
            tr_rows = [cv_manifest["pool"][0]]
            va_contaminated = [cv_manifest["test_sealed"][0]]
            with self.assertRaises(RuntimeError):
                t051.assert_redline1_fold_isolation(cv_manifest, tr_rows, va_contaminated)

            # 2) BRACS 训练或评估尝试读取 test 划分必须抛 RuntimeError
            with self.assertRaises(RuntimeError):
                t051.enumerate_bracs_train_pool(bracs_dir, allowed_split="test")
            with self.assertRaises(RuntimeError):
                e051.enumerate_bracs_val_only(bracs_dir, split_name="test", expected_count=0)
            fake_test_dir = root / "test"
            fake_test_dir.mkdir()
            with self.assertRaises(RuntimeError):
                e051.enumerate_bracs_val_only(fake_test_dir, split_name="val", expected_count=0)

            # 3) BRACS train 与 val 共享 WSI 必须抛 ValueError 数据泄漏异常
            leak_file = bracs_dir / "val" / "0_N" / "BRACS_100_N_99.png"
            Image.new("RGB", (32, 32), color=(10, 10, 10)).save(leak_file)
            with self.assertRaises(ValueError):
                t051.enumerate_bracs_train_pool(bracs_dir, allowed_split="train")

    def test_dual_domain_sampling_pure_function_determinism(self):
        by_label = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7, 8], 3: [9, 10, 11]}
        p1 = t051.sample_dual_domain_epoch_plan(6, by_label, 2, seed=7, repeat_idx=1, fold_idx=3, epoch=12)
        p2 = t051.sample_dual_domain_epoch_plan(6, by_label, 2, seed=7, repeat_idx=1, fold_idx=3, epoch=12)
        p_diff_ep = t051.sample_dual_domain_epoch_plan(6, by_label, 2, seed=7, repeat_idx=1, fold_idx=3, epoch=13)
        self.assertEqual(p1, p2)
        self.assertNotEqual(p1, p_diff_ep)
        self.assertEqual(sum(1 for d, _ in p1 if d == 0), 6)
        self.assertEqual(sum(1 for d, _ in p1 if d == 1), 8)

    def test_l2sp_drift_suppression_resume_logs_and_384_loader_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_ckpt = root / "pretrain_best.pt"
            _make_synthetic_init_ckpt(init_ckpt)
            _, cv_manifest, _ = _build_synthetic_bach_and_bracs(root)

            # 无约束微调 (lambda_sp=0) vs 强 L2-SP 锚定 (lambda_sp=200.0)
            s_free = t051.train_single_fold(
                cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                fold_dir=root / "free_f0", init_from=init_ckpt, mode="l2sp",
                lambda_sp=0.0, epochs=2, batch_size=8, lr=5e-4, min_lr=1e-4,
                input_size=96, seed=0, workers=0, device="cpu",
            )
            # 先训 1 轮，再断点续训到 2 轮（同时用 384 尺寸验证 load_validated_fusion_model 严格兼容）
            fold_sp = root / "sp_f0"
            t051.train_single_fold(
                cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                fold_dir=fold_sp, init_from=init_ckpt, mode="l2sp",
                lambda_sp=200.0, epochs=1, batch_size=8, lr=5e-4, min_lr=1e-4,
                input_size=384, seed=0, workers=0, device="cpu",
            )
            # 篡改 lambda_sp 续训必须被合同拦截
            with self.assertRaises(ValueError):
                t051.train_single_fold(
                    cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                    fold_dir=fold_sp, init_from=init_ckpt, mode="l2sp",
                    lambda_sp=0.1, epochs=2, batch_size=8, lr=5e-4, min_lr=1e-4,
                    input_size=384, seed=0, workers=0, device="cpu",
                )
            # 篡改 epochs 续训同样必须被合同拦截
            with self.assertRaises(ValueError):
                t051.train_single_fold(
                    cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                    fold_dir=fold_sp, init_from=init_ckpt, mode="l2sp",
                    lambda_sp=200.0, epochs=2, batch_size=8, lr=5e-4, min_lr=1e-4,
                    input_size=384, seed=0, workers=0, device="cpu",
                )

            # 模拟真实中断（epochs=2 在完成 ep=0 后中断，再用相同 epochs=2 续训完 ep=1）
            fold_resume = root / "sp_resume_f0"
            t051.train_single_fold(
                cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                fold_dir=fold_resume, init_from=init_ckpt, mode="l2sp",
                lambda_sp=200.0, epochs=2, batch_size=8, lr=5e-4, min_lr=1e-4,
                input_size=96, seed=0, workers=0, device="cpu",
            )
            # 回退 last.pt 的 epoch=0 模拟在 ep=0 结束后被中断
            ck = torch.load(fold_resume / "last.pt", map_location="cpu", weights_only=False)
            ck["epoch"] = 0
            torch.save(ck, fold_resume / "last.pt")
            s_sp = t051.train_single_fold(
                cv_manifest=cv_manifest, repeat_idx=0, fold_idx=0,
                fold_dir=fold_resume, init_from=init_ckpt, mode="l2sp",
                lambda_sp=200.0, epochs=2, batch_size=8, lr=5e-4, min_lr=1e-4,
                input_size=96, seed=0, workers=0, device="cpu",
            )
            self.assertTrue((fold_resume / "train_attempt_000.log").is_file())
            self.assertTrue((fold_resume / "train_attempt_001.log").is_file())
            self.assertLess(s_sp["backbone_drift_sq_at_best"], s_free["backbone_drift_sq_at_best"])

            # 验证 384 规格导出的 best.pt 100% 兼容 eval_sealed_test_and_bracs.load_validated_fusion_model
            loaded_m = load_validated_fusion_model(fold_sp / "best.pt", device="cpu")
            self.assertIsInstance(loaded_m, SqueezeNetSEMautoMobileViT)

    def test_dual_head_export_and_multirepeat_bracs_val_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_ckpt = root / "pretrain_best.pt"
            native_ref = _make_synthetic_init_ckpt(init_ckpt)
            native_keys = set(native_ref.state_dict().keys())
            manifest_path, cv_manifest, bracs_dir = _build_synthetic_bach_and_bracs(root)
            bracs_data = t051.enumerate_bracs_train_pool(bracs_dir, allowed_split="train")

            dir_a = root / "exp_l2sp"
            dir_b = root / "exp_dual"
            for rep_idx in (0, 1):
                for f_idx in range(5):
                    t051.train_single_fold(
                        cv_manifest=cv_manifest, repeat_idx=rep_idx, fold_idx=f_idx,
                        fold_dir=dir_a / f"rep{rep_idx}_fold{f_idx}", init_from=init_ckpt,
                        mode="l2sp", lambda_sp=0.1, epochs=1, batch_size=8,
                        input_size=96, seed=0, workers=0, device="cpu",
                    )
                    t051.train_single_fold(
                        cv_manifest=cv_manifest, repeat_idx=rep_idx, fold_idx=f_idx,
                        fold_dir=dir_b / f"rep{rep_idx}_fold{f_idx}", init_from=init_ckpt,
                        mode="dual_head", lambda_sp=0.0, epochs=1, batch_size=8,
                        bracs_data=bracs_data, bracs_per_class=2,
                        input_size=96, seed=0, workers=0, device="cpu",
                    )

            # 验证 dual_head 导出的 best.pt 键名与原生 2.17M fusion 100% 一致，零 bracs_head 残留
            dual_best = torch.load(dir_b / "rep0_fold0" / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(dual_best["model"].keys()), native_keys)
            self.assertTrue((dir_b / "rep0_fold0" / "best_bracs_head.pt").is_file())

            report, out_json = e051.run_evaluation(
                cv_manifest_path=manifest_path,
                named_dirs=[("051A", str(dir_a)), ("051B", str(dir_b))],
                repeats=[0, 1],
                bracs_dir=bracs_dir,
                pairs=[("051B", "051A")],
                output_dir=root / "eval_out",
                device="cpu",
                batch_size=8,
                input_size=96,
                expected_bracs_val=8,
                n_boot=100,
            )
            self.assertTrue(out_json.is_file())
            self.assertIn("head_bach", report["models"]["051B"]["bracs_val_176"])
            self.assertIn("head_bracs", report["models"]["051B"]["bracs_val_176"])
            self.assertIn("051B_vs_051A", report["paired_tests"]["bach_cv"])
            self.assertIn("051B_vs_051A", report["paired_tests"]["bracs_val"])
            self.assertIn("051B[Head_BRACS]_vs_051A", report["paired_tests"]["bracs_val"])


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""experiment_contract 针对性测试（CPU，不触碰真实训练）。

覆盖方案任务1验收：029/031 实际配置必须检出 min_lr 差异；路径不同但源权重
SHA256 相同不算初始化改变；修改 epochs、最低学习率、类别顺序、初始化摘要均
被识别；差异输出可读。
"""
import copy
import os
from pathlib import Path
import unittest

import experiment_contract as ec

ROOT = Path(__file__).resolve().parents[1]

# 从 029/031 实际 checkpoint args 摘出的关键字段（2026-10-29 核对）。
ARGS_029 = {
    "model_variant": "fusion", "vit_variant": "mobilevit_xxs", "fusion_dim": 512,
    "dropout": 0.5, "se_ratio": 32, "num_classes": 4,
    "class_labels": ["Benign", "InSitu", "Invasive", "Normal"],
    "data_layout": "bach-whole", "pid_scheme": "dataset_split",
    "split_seed": 0, "val_ratio": 0.2, "test_ratio": 0.2,
    "pretrained": False,
    "init_from": "checkpoints_bracs_028_20261028\\best.pt",
    "init_from_sha256": "87dee56d8a04194223e385c2693d0cfccd407f46c0c3795960d8a18e2776a8f7",
    "input_size": 384, "resize_mode": "stretch",
    "epochs": 50, "lr": 2e-05, "min_lr": 1e-05, "weight_decay": 0.0001,
    "warmup_epochs": 0, "vit_lr_scale": 1.0,
    "label_smoothing": 0.0, "class_weights": "none",
    "mixup": 0.0, "cutmix": 0.0, "ema_decay": 0.0,
    "seed": 0, "ckpt_dir": "checkpoints_bach_transfer_029_20261028/transfer_seed0",
}
ARGS_031_SEED1 = copy.deepcopy(ARGS_029)
ARGS_031_SEED1.update({"seed": 1, "min_lr": 2e-06,
                       "init_from": "G:\\light_net\\checkpoints_bracs_028_20261028\\best.pt",
                       "ckpt_dir": "checkpoints_bach_transfer_031_20261028/seed1"})
ARGS_031_SEED2 = copy.deepcopy(ARGS_031_SEED1)
ARGS_031_SEED2.update({"seed": 2, "ckpt_dir": "checkpoints_bach_transfer_031_20261028/seed2"})


class ContractFieldTests(unittest.TestCase):
    def test_output_paths_excluded(self):
        c1 = ec.training_contract(ARGS_029)
        c2 = ec.training_contract(ARGS_031_SEED1)
        self.assertNotIn("ckpt_dir", c1)
        self.assertNotIn("init_from", c1)

    def test_029_vs_031_detects_min_lr(self):
        """台账曾称 031 为 029 同配方复现；合同必须检出 min_lr 差异。"""
        result = ec.contract_diff(ec.training_contract(ARGS_029),
                                  ec.training_contract(ARGS_031_SEED1))
        self.assertIn("min_lr", result["violations"])
        self.assertIn("seed", result["violations"])

    def test_same_source_weight_different_path_not_init_change(self):
        """路径不同但 init_from_sha256 相同 → 不算初始化改变。"""
        frozen = ec.training_contract(ARGS_031_SEED1)
        actual = copy.deepcopy(ARGS_031_SEED1)
        actual["init_from"] = "Z:/moved/best.pt"
        result = ec.contract_diff(frozen, ec.training_contract(actual))
        self.assertEqual(result["violations"], {})

    def test_seed_only_change_allowed_for_reproduction(self):
        frozen = ec.training_contract(ARGS_031_SEED1)
        actual = copy.deepcopy(ARGS_031_SEED2)
        result = ec.contract_diff(frozen, ec.training_contract(actual),
                                  allowed_fields=("seed",))
        self.assertEqual(result["violations"], {})
        self.assertIn("seed", result["diffs"])

    def test_recipe_tampering_detected(self):
        base = ec.training_contract(ARGS_029)
        for key, value in (("epochs", 100), ("min_lr", 2e-06),
                           ("init_from_sha256", "0" * 64),
                           ("class_labels", ["Normal", "Benign", "InSitu", "Invasive"]),
                           ("label_smoothing", 0.1), ("input_size", 224)):
            changed = copy.deepcopy(ARGS_029)
            changed[key] = value
            result = ec.contract_diff(base, ec.training_contract(changed))
            self.assertIn(key, result["violations"], key)

    def test_diff_output_readable(self):
        result = ec.contract_diff(ec.training_contract(ARGS_029),
                                  ec.training_contract(ARGS_031_SEED1))
        text = ec.format_diff(result)
        self.assertIn("min_lr", text)
        self.assertIn("1e-05", text)
        self.assertIn("2e-06", text)

    def test_split_manifest_content_hash(self):
        a = copy.deepcopy(ARGS_029)
        b = copy.deepcopy(ARGS_029)
        a["bach_split"] = {"train": [{"file": "x.png", "label": 0}]}
        b["bach_split"] = {"train": [{"file": "y.png", "label": 0}]}
        ca, cb = ec.training_contract(a), ec.training_contract(b)
        self.assertNotEqual(ca["split_sha256"], cb["split_sha256"])
        b["bach_split"] = a["bach_split"]
        self.assertEqual(ec.training_contract(b)["split_sha256"], ca["split_sha256"])


class AssertContractTests(unittest.TestCase):
    def test_violation_raises_with_field_names(self):
        frozen = ec.training_contract(ARGS_029)
        with self.assertRaises(ValueError) as ctx:
            ec.assert_contract(frozen, ARGS_031_SEED1, allowed_fields=("seed",))
        message = str(ctx.exception)
        self.assertIn("min_lr", message)
        self.assertIn("禁止开始训练", message)

    def test_frozen_file_format_carries_allowed_fields(self):
        doc = {"contract": ec.training_contract(ARGS_031_SEED1),
               "allowed_fields": ["seed"]}
        actual = ec.assert_contract(doc, ARGS_031_SEED2)
        self.assertEqual(actual["seed"], 2)

    def test_numpy_scalars_normalized(self):
        import numpy as np
        a = copy.deepcopy(ARGS_029)
        a["seed"] = np.int64(0)
        result = ec.contract_diff(ec.training_contract(ARGS_029),
                                  ec.training_contract(a))
        self.assertEqual(result["diffs"], {})


@unittest.skipUnless(
    (ROOT / "checkpoints_bach_transfer_029_20261028/transfer_seed0/last.pt").exists()
    and (ROOT / "checkpoints_bach_transfer_031_20261028/seed1/last.pt").exists(),
    "029/031 checkpoint 产物不在仓库")
class RealCheckpointTests(unittest.TestCase):
    def test_real_029_vs_031_min_lr_detected(self):
        c029 = ec.contract_from_checkpoint(
            ROOT / "checkpoints_bach_transfer_029_20261028/transfer_seed0/last.pt")
        c031 = ec.contract_from_checkpoint(
            ROOT / "checkpoints_bach_transfer_031_20261028/seed1/last.pt")
        self.assertEqual(c029["min_lr"], 1e-05)
        self.assertEqual(c031["min_lr"], 2e-06)
        result = ec.contract_diff(c029, c031)
        self.assertIn("min_lr", result["violations"])
        # 源权重相同：初始化不算改变
        self.assertEqual(c029["init_from_sha256"], c031["init_from_sha256"])
        self.assertNotIn("init_from_sha256", result["violations"])


class Version2FieldTests(unittest.TestCase):
    """v2 纳入 amp/workers，以及旧 v1 保存合同的回填规则。"""

    def test_amp_and_workers_tampering_detected(self):
        a = copy.deepcopy(ARGS_029)
        a.update({"amp": True, "workers": 2})
        base = ec.training_contract(a)
        self.assertTrue(base["amp"])
        self.assertEqual(base["workers"], 2)
        for key, value in (("amp", False), ("workers", 4)):
            changed = copy.deepcopy(a)
            changed[key] = value
            result = ec.contract_diff(base, ec.training_contract(changed))
            self.assertIn(key, result["violations"], key)

    def test_backfill_from_stored_args(self):
        stored_args = copy.deepcopy(ARGS_029)
        stored_args.update({"amp": True, "workers": 2})
        v1 = ec.training_contract(stored_args)
        v1["contract_version"] = 1
        v1.pop("amp")
        v1.pop("workers")
        filled = ec.backfill_stored_contract(v1, stored_args)
        self.assertEqual(filled["amp"], True)
        self.assertEqual(filled["workers"], 2)
        self.assertEqual(filled["contract_version"], ec.CONTRACT_VERSION)
        # 回填后与同配方实际合同零差异
        actual = ec.training_contract(stored_args)
        self.assertEqual(ec.contract_diff(filled, actual)["violations"], {})

    def test_backfill_does_not_guess_unrecorded_fields(self):
        v1 = {"contract_version": 1, "lr": 2e-05}
        filled = ec.backfill_stored_contract(v1, {"lr": 2e-05})
        self.assertNotIn("amp", filled)
        self.assertNotIn("workers", filled)
        # 未记录字段保持缺失 → 与当前配方比较时报违规，交人工处理
        result = ec.contract_diff(filled, ec.training_contract(
            {"lr": 2e-05, "amp": True, "workers": 0}))
        self.assertIn("amp", result["violations"])

    def test_current_version_contract_passes_backfill_unchanged(self):
        c = ec.training_contract(ARGS_029)
        self.assertEqual(ec.backfill_stored_contract(c, ARGS_029), c)


if __name__ == "__main__":
    unittest.main()

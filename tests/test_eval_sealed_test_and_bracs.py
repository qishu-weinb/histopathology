# -*- coding: utf-8 -*-
"""出口 A 评估脚本单元测试（隔离校验、WSI 重叠拒绝、概率集成与结构校验）。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from eval_sealed_test_and_bracs import (
    enumerate_bracs_test_and_check_overlap,
    load_validated_fusion_model,
    verify_bach_test_isolation,
)
from model_factory import build_model


class TestEvalSealedTestAndBracs(unittest.TestCase):
    def test_verify_real_bach_isolation_and_bracs_zero_overlap(self):
        cv_path = Path(".scratch/cv-5x3-20261214/cv_manifest.json")
        ref_path = Path("checkpoints_bach_ref032_20261029/seed0/split.json")
        if cv_path.is_file() and ref_path.is_file():
            cv_m = json.loads(cv_path.read_text(encoding="utf-8"))
            bach_items = verify_bach_test_isolation(cv_m, ref_path)
            self.assertEqual(len(bach_items), 80)
        if Path("BRACS_pre2048/test").is_dir():
            bracs_items = enumerate_bracs_test_and_check_overlap("BRACS_pre2048")
            self.assertEqual(len(bracs_items), 326)

    def test_load_validated_fusion_model_rejects_bad_metadata(self):
        m = build_model(
            num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
            pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.pt"
            torch.save({
                "model": m.state_dict(),
                "args": {
                    "model_variant": "fusion",
                    "num_classes": 4,
                    "class_labels": ["Normal", "Benign", "InSitu", "Invasive"],  # 错序
                    "resize_mode": "stretch",
                    "input_size": 384,
                    "fusion_dim": 512,
                    "dropout": 0.5,
                    "se_ratio": 32,
                    "vit_variant": "mobilevit_xxs",
                },
            }, p)
            with self.assertRaises(ValueError):
                load_validated_fusion_model(p, "cpu")


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""老师特征提取器的合成测试（覆盖 register token 跳过、合同拒绝、幂等缓存与形状核验）。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import extract_teacher_features as etf


class _DummyOutput:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


class _DummyTeacher(torch.nn.Module):
    def __init__(self, dim=16, num_regs=4):
        super().__init__()
        self.dim = dim
        self.num_regs = num_regs

    def forward(self, pixel_values):
        b = pixel_values.shape[0]
        # seq = 1 (CLS) + num_regs + 4 (patches)
        hidden = torch.ones((b, 1 + self.num_regs + 4, self.dim), dtype=pixel_values.dtype, device=pixel_values.device)
        hidden[:, 0, :] = 2.0
        hidden[:, 1:1 + self.num_regs, :] = 999.0  # 若未跳过 register token 会污染均值
        hidden[:, 1 + self.num_regs:, :] = 4.0
        return _DummyOutput(hidden)


class TestExtractTeacherFeatures(unittest.TestCase):
    def test_extract_cls_and_patch_mean_skips_registers(self):
        x = torch.zeros((2, 1 + 4 + 8, 12))
        x[:, 0, :] = 3.0
        x[:, 1:5, :] = 100.0
        x[:, 5:, :] = 5.0
        c, m = etf.extract_cls_and_patch_mean(x, num_register_tokens=4)
        self.assertTrue(torch.allclose(c, torch.full((2, 12), 3.0)))
        self.assertTrue(torch.allclose(m, torch.full((2, 12), 5.0)))

    def test_idempotent_extraction_and_contract_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = root / "Photos" / "Benign"
            photos.mkdir(parents=True)
            img_path = photos / "b001.tif"
            Image.new("RGB", (2048, 1536), color=(120, 80, 140)).save(img_path)

            manifest = {
                "schema": "bach-grouped-cv-v1",
                "data_dir": str(root),
                "pool_sha256": "abc123",
                "pool_size": 1,
                "pool": [{"file": "Benign/b001.tif", "label": 0, "patient_id": None, "group_id": "unknown:b001"}],
                "test_sealed": [],
            }
            mpath = root / "cv_manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            cache_dir = root / "cache"

            with patch.object(etf, "load_teacher_model", return_value=(_DummyTeacher(16, 4), 4, 16)):
                r1 = etf.extract_pool(mpath, "hibou-b", cache_dir, root / "hf", device="cpu", patch_batch=4)
                self.assertEqual(r1["computed"], 1)
                self.assertEqual(r1["skipped"], 0)

                # 幂等复跑应 0 重算、1 跳过，且保留 attempt_000 / attempt_001 两份独立日志
                r2 = etf.extract_pool(mpath, "hibou-b", cache_dir, root / "hf", device="cpu", patch_batch=4)
                self.assertEqual(r2["computed"], 0)
                self.assertEqual(r2["skipped"], 1)
                self.assertTrue((cache_dir / "extract_attempt_000.log").is_file())
                self.assertTrue((cache_dir / "extract_attempt_001.log").is_file())

                # 核验 register tokens 被正确跳过
                saved = torch.load(cache_dir / "pool" / "b001.pt", map_location="cpu", weights_only=True)
                self.assertEqual(tuple(saved["patch_cls"].shape), (12, 16))
                self.assertEqual(tuple(saved["whole_mean"].shape), (16,))
                self.assertTrue(torch.allclose(saved["patch_mean"], torch.full((12, 16), 4.0)))

                # 换模型复用同一缓存目录应被合同拒绝
                with self.assertRaises(ValueError):
                    etf.extract_pool(mpath, "midnight", cache_dir, root / "hf", device="cpu", patch_batch=4)


if __name__ == "__main__":
    unittest.main()

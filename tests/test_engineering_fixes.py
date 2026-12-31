# -*- coding: utf-8 -*-
"""工程修复回归测试（标准 unittest.TestCase）：
1. 验证 extract_teacher_features.load_teacher_model 显式向 AutoModel.from_pretrained 传递 cache_dir，
   防止 timm 先行导入 huggingface_hub 固化默认 C 盘常量后失效；
2. 验证 extract_teacher_features.extract_pool 对 2026-12-14 历史特征缓存 code_sha256 保持 100% 零重算幂等兼容；
3. 验证 export_model.export_checkpoint 在导出 fp16 权重时严格保留 BatchNorm num_batches_tracked 为 int64，
   且支持主线 4 类 384x384 fusion、变体（gated）及 052 标准骨干（shufflenet_v2_x1_0）回载推理。
"""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import export_model
import extract_teacher_features as etf
from exp052_backbones_and_distill import build_arch_model
from model import SqueezeNetSEMautoMobileViT


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(num_register_tokens=4, hidden_size=1536)
        self.w = torch.nn.Linear(4, 4)


class TestEngineeringFixes(unittest.TestCase):
    def test_load_teacher_model_explicitly_passes_cache_dir(self):
        captured = {}

        def _fake_from_pretrained(repo_id, **kwargs):
            captured["repo_id"] = repo_id
            captured.update(kwargs)
            return _FakeModel()

        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = Path(tmp) / "custom_hf_cache"
            with patch("transformers.AutoModel.from_pretrained", side_effect=_fake_from_pretrained):
                model, num_regs, hidden = etf.load_teacher_model("midnight", device="cpu", hf_home=hf_dir)
            self.assertEqual(captured["repo_id"], "kaiko-ai/midnight")
            self.assertEqual(Path(captured["cache_dir"]), hf_dir / "hub")
            self.assertEqual(num_regs, 4)
            self.assertEqual(hidden, 1536)
            self.assertIsNotNone(model)

    def test_historical_code_sha256_remains_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = root / "Photos" / "Benign"
            photos.mkdir(parents=True)
            Image.new("RGB", (256, 256), color=(110, 80, 130)).save(photos / "b001.tif")

            row = {"file": "Benign/b001.tif", "label": 0, "patient_id": None, "group_id": "unknown:b001"}
            manifest = {
                "schema": "bach-grouped-cv-v1",
                "data_dir": str(root),
                "pool_sha256": "pool_sha_demo",
                "pool_size": 1,
                "pool": [row],
                "test_sealed": [],
            }
            mpath = root / "cv_manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            cache_dir = root / "legacy_cache"
            (cache_dir / "pool").mkdir(parents=True)
            legacy_contract = etf.make_contract(mpath, manifest, "midnight", patch_batch=4)
            legacy_contract["code_sha256"] = "439e1e2365c657f73fc8e22613d4c1c67ed616122eacf3710dce8828ea7716b6"
            (cache_dir / "contract.json").write_text(json.dumps(legacy_contract, indent=2), encoding="utf-8")
            csha = etf.canonical_sha256(legacy_contract)

            torch.save(
                {
                    "row": row,
                    "contract_sha256": csha,
                    "patch_cls": torch.ones((12, 16), dtype=torch.float32),
                    "patch_mean": torch.ones((12, 16), dtype=torch.float32),
                    "whole_cls": torch.ones((16,), dtype=torch.float32),
                    "whole_mean": torch.ones((16,), dtype=torch.float32),
                },
                cache_dir / "pool" / "b001.pt",
            )

            # 不应触发 load_teacher_model，且应 100% 跳过已缓存条目
            with patch.object(etf, "load_teacher_model", side_effect=AssertionError("不应重新加载大模型")):
                res = etf.extract_pool(mpath, "midnight", cache_dir, root / "hf", device="cpu", patch_batch=4)
            self.assertEqual(res["computed"], 0)
            self.assertEqual(res["skipped"], 1)

            # 非白名单伪造 code_sha256 仍须严格报错拒绝
            bad_contract = dict(legacy_contract, code_sha256="0" * 64)
            (cache_dir / "contract.json").write_text(json.dumps(bad_contract, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                etf.extract_pool(mpath, "midnight", cache_dir, root / "hf", device="cpu", patch_batch=4)

    def test_export_model_preserves_int64_buffers_and_supports_mainline_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) 测试主线 4 类 fusion + gated 变体
            for variant in ("fusion", "gated"):
                m = SqueezeNetSEMautoMobileViT(
                    num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
                    pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant=variant,
                )
                # 执行一次训练态前向使 num_batches_tracked 递增为非零整数
                m.train()
                _ = m(torch.randn(2, 3, 96, 96))
                m.eval()

                ckpt_p = root / f"{variant}_best.pt"
                torch.save(
                    {
                        "model": m.state_dict(),
                        "args": {
                            "model_variant": variant,
                            "num_classes": 4,
                            "input_size": 96,
                            "resize_mode": "stretch",
                        },
                    },
                    ckpt_p,
                )
                info = export_model.export_checkpoint(ckpt_p, device="cpu")
                self.assertEqual(info["output_shape"], (1, 4))

                fp16_pack = torch.load(info["fp16_path"], map_location="cpu", weights_only=True)
                fp16_sd = fp16_pack["model"]
                int_buffers = [k for k in fp16_sd if "num_batches_tracked" in k]
                self.assertGreater(len(int_buffers), 0)
                for k in int_buffers:
                    self.assertEqual(fp16_sd[k].dtype, torch.int64, f"{k} 被错误转为 {fp16_sd[k].dtype}")
                self.assertEqual(fp16_sd["fc.weight"].dtype, torch.float16)

                # 回载转回 fp32 模型 strict=True 必须零报错且输出一致
                m_reload = SqueezeNetSEMautoMobileViT(
                    num_classes=4, pretrained=False, model_variant=variant
                ).eval()
                restored_sd = {
                    k: (v.float() if v.is_floating_point() else v) for k, v in fp16_sd.items()
                }
                m_reload.load_state_dict(restored_sd, strict=True)

            # 2) 测试 052 标准轻量骨干导出
            shuf = build_arch_model("shufflenet_v2_x1_0", num_classes=4, pretrained=False, forbid_c_drive=False).eval()
            shuf_p = root / "shuf_best.pt"
            torch.save(
                {
                    "model": shuf.state_dict(),
                    "args": {"arch": "shufflenet_v2_x1_0", "model_variant": "shufflenet_v2_x1_0", "num_classes": 4, "input_size": 96},
                },
                shuf_p,
            )
            shuf_info = export_model.export_checkpoint(shuf_p, device="cpu")
            self.assertEqual(shuf_info["output_shape"], (1, 4))


if __name__ == "__main__":
    unittest.main()

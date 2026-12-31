# -*- coding: utf-8 -*-
"""实验 050 空间对齐与几何关系预蒸馏单元测试。

覆盖：
1. 导出 pretrain_best.pt 权重键名与原生 2.17M fusion 模型 100% 严格匹配、零投影头残留；
2. 空间几何亲和度矩阵 A (144x144) 严格对称、对角为 1、数值有界 [-1, 1]，且在 post-ReLU 特征上无非负截断偏置；
3. 同步 D_4 几何增强（翻转 + 90° 倍数旋转）对输入图、12x12 空间特征与 12x12 前景权重严格坐标对齐；
4. 前景权重截断与 uniform 模式的均值=1.0 归一化；
5. 端到端合成训练 + last.pt 断点续训一致性与独立日志保留。
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import extract_spatial_teacher_features as estf
import train_stage_b_spatial_pretrain as tssp
from model import SqueezeNetSEMautoMobileViT


class TestStageBSpatialPretrain(unittest.TestCase):
    def test_affinity_matrix_symmetric_unit_diag_and_bounded(self):
        # 模拟 post-ReLU 非负特征（含常数正偏移），验证中心化后亲和度矩阵覆盖负值区间且严格对称
        raw_relu = torch.relu(torch.randn(2, 144, 512) + 0.5)
        a = tssp.compute_spatial_affinity_matrix(raw_relu)
        self.assertEqual(tuple(a.shape), (2, 144, 144))
        self.assertTrue(torch.allclose(a, a.transpose(1, 2), atol=1e-5))
        diag = torch.diagonal(a, dim1=1, dim2=2)
        self.assertTrue(torch.allclose(diag, torch.ones_like(diag), atol=1e-5))
        self.assertGreaterEqual(float(a.min()), -1.0001)
        self.assertLessEqual(float(a.max()), 1.0001)
        self.assertLess(float(a.min()), -0.05)  # 确认包含负相关，未受 ReLU 非负截断限制

    def test_synced_d4_augment_preserves_exact_spatial_correspondence(self):
        # 在 (r=2, c=9) 位置打唯一标记：图像 12x12 块与空间特征/前景权重应同步移动到同一新位置
        img = torch.zeros(3, 24, 24)
        img[:, 4:6, 18:20] = 7.0
        sp = torch.zeros(12, 12, 4)
        sp[2, 9, :] = 7.0
        fg = torch.zeros(12, 12)
        fg[2, 9] = 7.0

        for hf in (False, True):
            for vf in (False, True):
                for rk in range(4):
                    img_t, sp_t, fg_t = tssp.apply_synced_d4_augment(img, sp, fg, hf, vf, rk)
                    img_12 = torch.nn.functional.avg_pool2d(img_t.unsqueeze(0), 2, 2)[0, 0]
                    r_img, c_img = torch.nonzero(img_12 > 1.0, as_tuple=False)[0].tolist()
                    r_sp, c_sp = torch.nonzero(sp_t[:, :, 0] > 1.0, as_tuple=False)[0].tolist()
                    r_fg, c_fg = torch.nonzero(fg_t > 1.0, as_tuple=False)[0].tolist()
                    self.assertEqual((r_img, c_img), (r_sp, c_sp))
                    self.assertEqual((r_img, c_img), (r_fg, c_fg))

    def test_prepare_fg_weights_clipping_and_uniform(self):
        raw = torch.ones(2, 144, dtype=torch.float16)
        raw[0, 0] = 25.0
        raw[1, :] = torch.linspace(0.1, 10.0, 144, dtype=torch.float16)

        w_unif = tssp.prepare_fg_weights(raw, fg_mode="uniform", fg_clip_max=5.0)
        self.assertTrue(torch.allclose(w_unif, torch.ones_like(w_unif)))

        w_clip = tssp.prepare_fg_weights(raw, fg_mode="fg", fg_clip_max=5.0)
        self.assertTrue(torch.allclose(w_clip.mean(dim=1), torch.ones(2), atol=1e-5))
        self.assertLessEqual(float(w_clip.max()), 5.5)  # 截断后重归一化，彻底压住 25.0 极端尖峰

    def test_end_to_end_pretrain_export_key_match_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            tr_recs, va_recs = [], []
            for i in range(4):
                p = img_dir / f"tr_{i}.jpg"
                Image.new("RGB", (64, 64), color=(120 + i * 10, 70, 130)).save(p)
                tr_recs.append({"path": str(p), "source": "bracs_train" if i == 0 else "bach_partb_wsi", "group_id": f"g{i}"})
            for i in range(2):
                p = img_dir / f"va_{i}.jpg"
                Image.new("RGB", (64, 64), color=(100 + i * 10, 80, 120)).save(p)
                va_recs.append({"path": str(p), "source": "bach_partb_wsi", "group_id": f"v{i}"})

            manifest = {
                "schema": "stage-b-unlabeled-pool-v1",
                "n_train": 4,
                "n_val": 2,
                "train": tr_recs,
                "val": va_recs,
            }
            mpath = root / "manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            # 构造通过 049 合同校验的合成空间缓存 (spatial_dim=32)
            feats_dir = root / "spatial_cache"
            contract = estf.make_unlabeled_spatial_contract(
                mpath, manifest, "midnight", (224, 224), "match_input", fg_tau=1.0, hidden_size=32
            )
            csha = estf.canonical_sha256(contract)
            estf.atomic_write_json(contract, feats_dir / "contract.json")

            rng = np.random.default_rng(0)
            for split_name, n in (("train", 4), ("val", 2)):
                sdir = feats_dir / split_name
                sdir.mkdir(parents=True)
                mm_p = sdir / "spatial_tokens.mmap"
                mm = np.memmap(str(mm_p), dtype=np.float16, mode="w+", shape=(n, 144, 32))
                mm[:] = rng.normal(0.0, 1.0, size=(n, 144, 32)).astype(np.float16)
                estf.close_memmap(mm)
                del mm
                g_t = torch.from_numpy(rng.normal(0.0, 1.0, size=(n, 64)).astype(np.float16))
                w_t = torch.ones((n, 144), dtype=torch.float16)
                estf.atomic_torch_save({"feats": g_t, "contract_sha256": csha}, sdir / "global_cls_mean.pt")
                estf.atomic_torch_save({"weights": w_t, "contract_sha256": csha}, sdir / "fg_weights.pt")
                estf.atomic_write_json({
                    "contract_sha256": csha,
                    "n_items": n,
                    "spatial_mmap_sha256": estf.file_sha256_chunked(mm_p),
                }, sdir / "split_complete.json")

            out_dir = root / "run_050"
            # 先跑 1 轮，再续训到第 2 轮
            s1 = tssp.run_spatial_pretrain(
                pool_manifest_path=mpath,
                spatial_feats_dir=feats_dir,
                output_dir=out_dir,
                epochs=1,
                warmup_epochs=1,
                batch_size=2,
                workers=0,
                bracs_repeat=2,
                alpha_spatial=1.0,
                beta_rel=0.5,
                fg_mode="fg",
                fg_clip_max=5.0,
                seed=0,
                device="cpu",
                init_path=None,
                forbid_c_drive=False,
                input_size=224,
            )
            self.assertEqual(s1["best_epoch"], 0)
            self.assertTrue((out_dir / "pretrain_attempt_000.log").is_file())

            s2 = tssp.run_spatial_pretrain(
                pool_manifest_path=mpath,
                spatial_feats_dir=feats_dir,
                output_dir=out_dir,
                epochs=2,
                warmup_epochs=1,
                batch_size=2,
                workers=0,
                bracs_repeat=2,
                alpha_spatial=1.0,
                beta_rel=0.5,
                fg_mode="fg",
                fg_clip_max=5.0,
                seed=0,
                device="cpu",
                init_path=None,
                forbid_c_drive=False,
                input_size=224,
            )
            self.assertTrue((out_dir / "pretrain_attempt_001.log").is_file())
            self.assertIn(s2["best_epoch"], (0, 1))

            # 严格校验导出 pretrain_best.pt 键名与原生 2.17M fusion 模型 100% 匹配，零投影头残留
            ck = torch.load(out_dir / "pretrain_best.pt", map_location="cpu", weights_only=True)
            ref_model = SqueezeNetSEMautoMobileViT(
                num_classes=4,
                pretrained=False,
                model_variant="fusion",
                se_ratio=ck["args"]["se_ratio"],
            )
            self.assertEqual(set(ck["model"].keys()), set(ref_model.state_dict().keys()))
            ref_model.load_state_dict(ck["model"], strict=True)


if __name__ == "__main__":
    unittest.main()

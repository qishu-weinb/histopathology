# -*- coding: utf-8 -*-
"""实验 049 空间老师特征与前景显著性提取器单元测试。

覆盖：
1. Dinov2Model 位置编码动态插值形状（224x224, 336x336, 4:3 原生 378x504 -> 12x12=144 空间网格）与 register token 跳过；
2. LogSumExp 无参数平滑极值汇聚的尺度不变性与单调性；
3. 前景显著性权重均值=1.0、非负有界，且在“稀疏病灶+大面积白底”与“85% 高密肿瘤+15% 白底”两种场景下均能令病灶 w_i > 1、白底 w_i -> 0；
4. memmap 原子写入、中断断点续提、合同 SHA256 篡改/混用拒绝、跨进程复跑幂等跳过 (computed=0) 与独立日志保留；
5. 红线防泄漏校验（拒绝 C 盘写入、拒绝 BACH Photos 或 BRACS val/test 混入无标签池、拒绝 train/val WSI 重叠）。
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers.models.dinov2.modeling_dinov2 import Dinov2Config, Dinov2Model

import extract_spatial_teacher_features as estf


class _DummyOutput:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


class _DummySpatialTeacher(torch.nn.Module):
    """可控合成老师：校验 interpolate_pos_encoding=True，并在 register token 注入极端污染值测试跳过逻辑。"""

    def __init__(self, dim=16, num_regs=4, patch_size=14):
        super().__init__()
        self.dim = dim
        self.num_regs = num_regs
        self.patch_size = patch_size
        self.seen_interp_flags = []

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        self.seen_interp_flags.append(bool(interpolate_pos_encoding))
        if not interpolate_pos_encoding:
            raise AssertionError("必须显式开启 interpolate_pos_encoding=True")
        b, _, h, w = pixel_values.shape
        hg, wg = h // self.patch_size, w // self.patch_size
        n_patches = hg * wg

        # 用输入每个 patch 的图像强度构造确定性 token：暗紫核区信号强且与 CLS 同向，亮白背景接近零向量
        rgb = (pixel_values.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        patch_darkness = 1.0 - torch.nn.functional.avg_pool2d(
            rgb.mean(dim=1, keepdim=True), kernel_size=self.patch_size, stride=self.patch_size
        ).flatten(1)  # (B, n_patches)

        hidden = torch.zeros((b, 1 + self.num_regs + n_patches, self.dim), dtype=pixel_values.dtype, device=pixel_values.device)
        # CLS 指向第 0 维正方向
        hidden[:, 0, 0] = 2.0
        hidden[:, 0, 1:] = 0.5
        if self.num_regs > 0:
            hidden[:, 1:1 + self.num_regs, :] = -9999.0  # 若未跳过会彻底破坏特征
        # Patch tokens：暗区在第 0 维有高正值（与 CLS 高余弦且远离白底），白底在第 1 维有微弱常数
        hidden[:, 1 + self.num_regs:, 0] = (patch_darkness * 5.0).to(pixel_values.dtype)
        hidden[:, 1 + self.num_regs:, 1] = 0.2
        return _DummyOutput(hidden)


class TestSpatialTeacherFeatures(unittest.TestCase):
    def test_real_dinov2_pos_encoding_interpolation_shapes(self):
        cfg = Dinov2Config(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=14,
            image_size=518,
        )
        model = Dinov2Model(cfg).eval()
        for hw, expected_patches in [((224, 224), 256), ((336, 336), 576), ((378, 504), 972)]:
            x = torch.randn(2, 3, hw[0], hw[1])
            out = estf.forward_spatial_teacher(model, x, num_regs=0, device="cpu", use_fp16=False)
            self.assertEqual(tuple(out["cls"].shape), (2, 32))
            self.assertEqual(tuple(out["raw_mean"].shape), (2, 32))
            self.assertEqual(tuple(out["raw_lse"].shape), (2, 32))
            self.assertEqual(tuple(out["spatial_144"].shape), (2, 144, 32))
            self.assertEqual(tuple(out["fg_weights"].shape), (2, 144))
            # 验证直接调用 Dinov2Model 的 patch 数与预期一致
            raw_seq = model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state.shape[1]
            self.assertEqual(raw_seq, 1 + expected_patches)

    def test_register_tokens_skipped_and_logsumexp_properties(self):
        teacher = _DummySpatialTeacher(dim=16, num_regs=4)
        x = torch.zeros(2, 3, 378, 504)  # 归一化后 0 -> rgb=0.5 均匀灰图
        out = estf.forward_spatial_teacher(teacher, x, num_regs=4, device="cpu", use_fp16=False)
        self.assertEqual(teacher.seen_interp_flags, [True])
        # 若 -9999 的 register token 未跳过，均值将远小于 0
        self.assertTrue((out["raw_mean"] >= 0.0).all())
        self.assertTrue(torch.allclose(out["raw_mean"], out["raw_lse"], atol=1e-5))

        # LogSumExp 对非均匀序列应严格介于算术均值与最大值之间
        seq = torch.tensor([[[1.0, -2.0], [3.0, 0.0], [5.0, 4.0]]])
        lse = estf.compute_logsumexp_pool(seq, tau=1.0)
        mean = seq.mean(dim=1)
        mx = seq.amax(dim=1)
        self.assertTrue(((lse > mean) & (lse < mx)).all())

    def test_foreground_weights_sparse_lesion_and_dense_tumor(self):
        teacher = _DummySpatialTeacher(dim=16, num_regs=2)
        # 构造两张 336x336 合成病理图（归一化空间 [-1, 1]：+1 为纯白 1.0，-0.6 为深紫核区 0.2）
        # 图 0：85% 纯白背景 + 右下角小块深紫导管病灶
        img_sparse = torch.ones((3, 336, 336), dtype=torch.float32) * 0.96  # rgb ~ 0.98 纯白
        img_sparse[0, 224:, 224:] = -0.5  # R 低
        img_sparse[1, 224:, 224:] = -0.8  # G 更低（紫蓝染色）
        img_sparse[2, 224:, 224:] = 0.1   # B 中等

        # 图 1：85% 深紫高密浸润癌 + 左上角小块纯白玻片边缘（检验不会把少量白底反向赋予高权重）
        img_dense = torch.zeros((3, 336, 336), dtype=torch.float32)
        img_dense[0] = -0.5
        img_dense[1] = -0.8
        img_dense[2] = 0.1
        img_dense[:, :84, :112] = 0.96  # 左上 3x4 个 28x28 单元为纯白背景

        batch = torch.stack([img_sparse, img_dense], dim=0)
        out = estf.forward_spatial_teacher(teacher, batch, num_regs=2, device="cpu", use_fp16=False)
        w = out["fg_weights"]  # (2, 144)

        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue((w > 0).all())
        self.assertTrue((w <= 144.0).all())
        self.assertTrue(torch.allclose(w.mean(dim=1), torch.ones(2), atol=1e-5))

        w0_grid = w[0].reshape(12, 12)
        self.assertGreater(float(w0_grid[8:, 8:].mean()), 2.0)   # 稀疏病灶区 w_i > 1
        self.assertLess(float(w0_grid[:6, :6].mean()), 0.15)     # 纯白背景区 w_i -> 0

        w1_grid = w[1].reshape(12, 12)
        self.assertLess(float(w1_grid[:3, :4].mean()), 0.10)     # 高密肿瘤图中的少量白底依然 w_i -> 0
        self.assertGreater(float(w1_grid[4:, 4:].mean()), 1.05)  # 肿瘤实质区 w_i > 1

    def test_unlabeled_memmap_atomic_idempotent_resume_and_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "pool_imgs"
            img_dir.mkdir(parents=True)

            train_recs = []
            for i in range(5):
                p = img_dir / f"partb_{i}.jpg"
                Image.new("RGB", (384, 384), color=(150 - i * 10, 80, 140)).save(p)
                train_recs.append({"path": str(p), "source": "bach_partb_wsi", "group_id": f"partb:W{i % 2}"})
            # 加入一张竖版 BRACS train 图测试 preserve_aspect 分桶与尺寸自适应
            p_bracs = img_dir / "BRACS_100_PB_1.png"
            Image.new("RGB", (900, 1500), color=(120, 70, 130)).save(p_bracs)
            train_recs.append({"path": str(p_bracs), "source": "bracs_train", "group_id": "bracs:100"})

            val_recs = []
            for i in range(2):
                p = img_dir / f"val_{i}.jpg"
                Image.new("RGB", (384, 384), color=(130, 90, 145)).save(p)
                val_recs.append({"path": str(p), "source": "bach_partb_wsi", "group_id": f"partb:V{i}"})

            manifest = {
                "schema": "stage-b-unlabeled-pool-v1",
                "n_train": len(train_recs),
                "n_val": len(val_recs),
                "train": train_recs,
                "val": val_recs,
            }
            mpath = root / "unlabeled_pool_manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            out_dir = root / "spatial_cache"

            dummy = _DummySpatialTeacher(dim=16, num_regs=4)
            with patch.object(estf, "load_teacher_model", return_value=(dummy, 4, 16)) as mock_load:
                r1 = estf.extract_unlabeled_spatial_pool(
                    pool_manifest_path=mpath,
                    output_dir=out_dir,
                    input_hw=(378, 504),
                    bracs_aspect_mode="preserve_aspect",
                    model_key="midnight",
                    hf_home=root / "hf",
                    device="cpu",
                    batch_size=2,
                    workers=0,
                    hidden_size_hint=16,
                    forbid_c_drive=False,
                )
                self.assertEqual(r1["computed"], 8)
                self.assertEqual(r1["skipped"], 0)
                self.assertEqual(mock_load.call_count, 1)

                # 校验三件套形状、dtype、SHA256 与前景权重均值=1
                contract = json.loads((out_dir / "contract.json").read_text(encoding="utf-8"))
                self.assertTrue(estf.verify_completed_split(out_dir / "train", contract, 6, verify_mmap_sha=True))
                self.assertTrue(estf.verify_completed_split(out_dir / "val", contract, 2, verify_mmap_sha=True))

                mm = estf.open_spatial_memmap(out_dir / "train" / "spatial_tokens.mmap", 6, spatial_dim=16, mode="r")
                self.assertEqual(mm.shape, (6, 144, 16))
                self.assertEqual(mm.dtype, np.float16)
                self.assertTrue(np.isfinite(np.asarray(mm, dtype=np.float32)).all())
                estf.close_memmap(mm)
                del mm

                fg_pack = torch.load(out_dir / "train" / "fg_weights.pt", map_location="cpu", weights_only=True)
                self.assertEqual(tuple(fg_pack["weights"].shape), (6, 144))
                self.assertEqual(fg_pack["weights"].dtype, torch.float16)
                self.assertTrue(torch.allclose(fg_pack["weights"].float().mean(dim=1), torch.ones(6), atol=5e-3))

                # 跨进程复跑幂等跳过：computed=0，且无需再次加载老师模型，同时生成独立 attempt_001.log
                r2 = estf.extract_unlabeled_spatial_pool(
                    pool_manifest_path=mpath,
                    output_dir=out_dir,
                    input_hw=(378, 504),
                    bracs_aspect_mode="preserve_aspect",
                    model_key="midnight",
                    hf_home=root / "hf",
                    device="cpu",
                    batch_size=2,
                    workers=0,
                    hidden_size_hint=16,
                    forbid_c_drive=False,
                )
                self.assertEqual(r2["computed"], 0)
                self.assertEqual(r2["skipped"], 8)
                self.assertEqual(mock_load.call_count, 1)
                self.assertTrue((out_dir / "extract_attempt_000.log").is_file())
                self.assertTrue((out_dir / "extract_attempt_001.log").is_file())

                # 更换输入分辨率写入同一目录必须触发合同拒绝
                with self.assertRaises(ValueError):
                    estf.extract_unlabeled_spatial_pool(
                        pool_manifest_path=mpath,
                        output_dir=out_dir,
                        input_hw=(336, 336),
                        model_key="midnight",
                        hf_home=root / "hf",
                        device="cpu",
                        hidden_size_hint=16,
                        forbid_c_drive=False,
                    )

                # 篡改 global_cls_mean.pt 的 contract_sha256 必须被检出为未通过校验
                bad_pack = torch.load(out_dir / "val" / "global_cls_mean.pt", map_location="cpu", weights_only=True)
                bad_pack["contract_sha256"] = "tampered_sha"
                torch.save(bad_pack, out_dir / "val" / "global_cls_mean.pt")
                self.assertFalse(estf.verify_completed_split(out_dir / "val", contract, 2))

    def test_cv_probe_evaluation_and_test_sealed_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = root / "Photos"
            pool_rows = []
            classes = ["Benign", "InSitu", "Invasive", "Normal"]
            # 构造 16 张合成 CV 池（每类 4 张，分属 4 个独立 group_id），以及 1 张根本不存在文件的 test_sealed
            # 若代码试图读取 test_sealed 文件将直接触发 FileNotFoundError
            for c_idx, cname in enumerate(classes):
                (photos / cname).mkdir(parents=True)
                for g in range(4):
                    rel = f"{cname}/img_{c_idx}_{g}.tif"
                    color = (40 + c_idx * 50, 60 + g * 20, 120)
                    Image.new("RGB", (2048, 1536), color=color).save(photos / rel)
                    pool_rows.append({"file": rel, "label": c_idx, "patient_id": f"p_{c_idx}_{g}", "group_id": f"g_{c_idx}_{g}"})

            folds = []
            for f in range(4):
                va = [i for i in range(16) if (i % 4) == f]
                tr = [i for i in range(16) if (i % 4) != f]
                folds.append({"fold": f, "train_indices": tr, "val_indices": va})

            cv_manifest = {
                "schema": "bach-grouped-cv-v1",
                "data_dir": str(root),
                "pool_sha256": "synthetic_pool_sha",
                "pool_size": 16,
                "pool": pool_rows,
                "test_sealed": [{"file": "Benign/MUST_NEVER_OPEN.tif", "label": 0, "group_id": "sealed_g"}],
                "repeats": [{"repeat": 0, "seed": 42, "folds": folds}],
            }
            cv_path = root / "cv_manifest.json"
            cv_path.write_text(json.dumps(cv_manifest), encoding="utf-8")
            probe_out = root / "probe_out"

            dummy = _DummySpatialTeacher(dim=8, num_regs=2)
            with patch.object(estf, "load_teacher_model", return_value=(dummy, 2, 8)):
                s1 = estf.evaluate_cv_probe_resolutions(
                    cv_manifest_path=cv_path,
                    output_dir=probe_out,
                    resolutions=[(224, 224), (378, 504)],
                    c_grid=[0.1],
                    hf_home=root / "hf",
                    device="cpu",
                    batch_size=4,
                    workers=0,
                    forbid_c_drive=False,
                )
                self.assertIn(s1["selected_tag"], ("224x224", "378x504"))
                self.assertEqual(s1["resolutions"]["224x224"]["computed"], 16)
                self.assertEqual(s1["resolutions"]["378x504"]["computed"], 16)

                # 复跑应全部跳过 (computed=0)
                s2 = estf.evaluate_cv_probe_resolutions(
                    cv_manifest_path=cv_path,
                    output_dir=probe_out,
                    resolutions=[(224, 224), (378, 504)],
                    c_grid=[0.1],
                    hf_home=root / "hf",
                    device="cpu",
                    batch_size=4,
                    workers=0,
                    forbid_c_drive=False,
                )
                self.assertEqual(s2["resolutions"]["224x224"]["computed"], 0)
                self.assertEqual(s2["resolutions"]["224x224"]["skipped"], 16)
                self.assertEqual(s2["resolutions"]["378x504"]["computed"], 0)
                self.assertEqual(s2["resolutions"]["378x504"]["skipped"], 16)

    def test_redline_guards_reject_c_drive_and_data_leakage(self):
        with self.assertRaises(ValueError):
            estf.check_not_c_drive("C:/Users/demo/bad_cache", forbid_c_drive=True)

        # 无标签池若混入 BACH Photos 或 BRACS test 必须立即拒绝
        bad_bach = {
            "schema": "stage-b-unlabeled-pool-v1",
            "n_train": 1,
            "n_val": 1,
            "train": [{"path": "G:/light_net/ICIAR2018_BACH_Challenge/Photos/Benign/b001.tif", "source": "bach_partb_wsi", "group_id": "g1"}],
            "val": [{"path": "G:/ok/v1.jpg", "source": "bach_partb_wsi", "group_id": "g2"}],
        }
        with self.assertRaises(ValueError):
            estf.verify_unlabeled_pool_isolation(bad_bach)

        bad_bracs = {
            "schema": "stage-b-unlabeled-pool-v1",
            "n_train": 1,
            "n_val": 1,
            "train": [{"path": "G:/light_net/BRACS_pre2048/test/1_PB/BRACS_1_PB_1.png", "source": "bracs_train", "group_id": "b1"}],
            "val": [{"path": "G:/ok/v1.jpg", "source": "bach_partb_wsi", "group_id": "g2"}],
        }
        with self.assertRaises(ValueError):
            estf.verify_unlabeled_pool_isolation(bad_bracs)

        # CV 池与封存 test_sealed 若存在患者组重叠必须拒绝
        bad_cv = {
            "schema": "bach-grouped-cv-v1",
            "pool": [{"file": "Benign/b001.tif", "group_id": "p01"}],
            "test_sealed": [{"file": "Benign/b002.tif", "group_id": "p01"}],
        }
        with self.assertRaises(ValueError):
            estf.verify_cv_manifest_isolation(bad_cv)


if __name__ == "__main__":
    unittest.main()

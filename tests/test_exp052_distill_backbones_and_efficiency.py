# -*- coding: utf-8 -*-
"""实验 052（经典蒸馏同池对比 + 跨主流轻量骨干通用性 + 患者簇统计 + 硬件效率基准）合成单元测试。"""
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import benchmark_deployment_efficiency_052 as b052
import exp052_backbones_and_distill as e052
import extract_spatial_teacher_features as estf
from extract_teacher_features import canonical_sha256


def _build_synthetic_spatial_pool(root: Path):
    """构建微型无标签池（含 4 类 bracs_train + partb 图像）与匹配的 049-B 格式空间特征缓存。"""
    tr_recs, va_recs = [], []
    bracs_folders = [("0_N", "N"), ("1_PB", "PB"), ("5_DCIS", "DCIS"), ("6_IC", "IC")]
    for k, (folder, sub) in enumerate(bracs_folders):
        fdir = root / "bracs_pool" / "train" / folder
        fdir.mkdir(parents=True, exist_ok=True)
        for j in range(2):
            p = fdir / f"BRACS_90{k}{j}_{sub}_1.png"
            Image.new("RGB", (64, 64), color=(50 * k + 10 * j, 90, 140)).save(p)
            tr_recs.append({"path": str(p), "source": "bracs_train", "group_id": f"bracs:90{k}{j}"})

    partb_dir = root / "partb_pool"
    partb_dir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        p = partb_dir / f"pb_tr_{i}.jpg"
        Image.new("RGB", (64, 64), color=(100 + 10 * i, 70, 120)).save(p)
        tr_recs.append({"path": str(p), "source": "bach_partb_wsi", "group_id": f"pb:{i}"})
    for i in range(4):
        p = partb_dir / f"pb_va_{i}.jpg"
        Image.new("RGB", (64, 64), color=(80 + 10 * i, 110, 130)).save(p)
        va_recs.append({"path": str(p), "source": "bach_partb_wsi", "group_id": f"pbv:{i}"})

    manifest = {
        "schema": "stage-b-unlabeled-pool-v1",
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "train": tr_recs,
        "val": va_recs,
    }
    m_path = root / "pool_manifest.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    feats_dir = root / "spatial_cache"
    feats_dir.mkdir(parents=True, exist_ok=True)
    sp_dim = 16
    gl_dim = 32
    contract = estf.make_unlabeled_spatial_contract(
        m_path, manifest, "midnight", (224, 224), "match_input", fg_tau=1.0, hidden_size=sp_dim
    )
    (feats_dir / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    csha = canonical_sha256(contract)

    rng = np.random.default_rng(0)
    for split_name, n_items in [("train", len(tr_recs)), ("val", len(va_recs))]:
        sdir = feats_dir / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        mmap_p = sdir / "spatial_tokens.mmap"
        arr = rng.standard_normal((n_items, 144, sp_dim)).astype(np.float16)
        mm = np.memmap(str(mmap_p), dtype=np.float16, mode="w+", shape=(n_items, 144, sp_dim))
        mm[:] = arr
        mm.flush()
        estf.close_memmap(mm)
        del mm

        g_t = torch.randn(n_items, gl_dim, dtype=torch.float16)
        w_t = torch.ones(n_items, 144, dtype=torch.float16)
        g_p = sdir / "global_cls_mean.pt"
        w_p = sdir / "fg_weights.pt"
        torch.save({"contract_sha256": csha, "feats": g_t}, g_p)
        torch.save({"contract_sha256": csha, "weights": w_t}, w_p)
        comp = {
            "contract_sha256": csha,
            "n_items": n_items,
            "spatial_mmap_sha256": estf.file_sha256_chunked(mmap_p),
        }
        (sdir / "split_complete.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    return m_path, feats_dir


def _build_synthetic_clustered_cv_and_bracs(root: Path):
    """构建带多图患者簇（20 张图归属 12 个患者簇）的微型 BACH CV 与 BRACS val。"""
    data_dir = root / "BACH"
    photos = data_dir / "Photos"
    classes = ["Benign", "InSitu", "Invasive", "Normal"]
    pool = []
    for lbl, cname in enumerate(classes):
        (photos / cname).mkdir(parents=True, exist_ok=True)
        for j in range(5):
            rel = f"{cname}/{cname.lower()}_{j:03d}.png"
            Image.new("RGB", (64, 64), color=(35 * lbl + 12 * j, 85, 145)).save(photos / rel)
            # j=0,1 共享同一患者簇，j=2,3 共享另一患者簇，j=4 独立单图簇 -> 每类 3 个簇，总计 12 个簇 < 20 张图
            cid = 0 if j in (0, 1) else (1 if j in (2, 3) else 2)
            pool.append({
                "file": rel,
                "label": lbl,
                "source_id": f"{cname}_{cid}",
                "group_id": f"patient_{cname}_{cid}",
            })

    folds = []
    for f_idx in range(5):
        # 按样本切分保证每折 4 类均有验证样本（不碰 test_sealed）
        if f_idx in (0, 1):
            va = [lbl * 5 + 0 for lbl in range(4)] + [lbl * 5 + 1 for lbl in range(4)] if f_idx == 0 else [lbl * 5 + 2 for lbl in range(4)] + [lbl * 5 + 3 for lbl in range(4)]
        else:
            va = [lbl * 5 + 4 for lbl in range(4)]
        # 为保证 train 与 val 的 group_id 严格零重叠，给每折单独构造无簇泄漏的 5 折组划分
        folds = []
        break

    # 改用 5 个互不重叠的患者簇（每簇含 4 类各 1 张或同类簇均衡分布在 5 折）：每类建 5 个簇（其中第 0 簇含 2 张图 -> 共 24 张图, 20 个簇）
    pool = []
    for lbl, cname in enumerate(classes):
        for c_idx in range(5):
            n_in_cluster = 2 if c_idx == 0 else 1
            for sub_i in range(n_in_cluster):
                rel = f"{cname}/{cname.lower()}_c{c_idx}_{sub_i}.png"
                Image.new("RGB", (64, 64), color=(35 * lbl + 15 * c_idx + 5 * sub_i, 90, 140)).save(photos / rel)
                pool.append({
                    "file": rel,
                    "label": lbl,
                    "source_id": f"{cname}_c{c_idx}",
                    "group_id": f"pat_{cname}_c{c_idx}",
                })

    folds = []
    for f_idx in range(5):
        va = [i for i, r in enumerate(pool) if r["group_id"].endswith(f"_c{f_idx}")]
        tr = [i for i in range(len(pool)) if i not in va]
        folds.append({"fold": f_idx, "train_indices": tr, "val_indices": va})

    cv_manifest = {
        "schema": "bach-grouped-cv-v1",
        "data_dir": str(data_dir),
        "grouping": {"policy": "synthetic_clustered"},
        "pool": pool,
        "test_sealed": [],
        "repeats": [{"repeat": 0, "seed": 100, "folds": folds}],
    }
    m_path = root / "cv_manifest.json"
    m_path.write_text(json.dumps(cv_manifest, indent=2), encoding="utf-8")

    bracs_dir = root / "BRACS_synth"
    for split_name, wpre in [("train", "10"), ("val", "20")]:
        for folder, sub in [("0_N", "N"), ("1_PB", "PB"), ("5_DCIS", "DCIS"), ("6_IC", "IC")]:
            fdir = bracs_dir / split_name / folder
            fdir.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                Image.new("RGB", (64, 64), color=(70 + 20 * k, 100, 130)).save(fdir / f"BRACS_{wpre}{k}_{sub}_1.png")

    return m_path, cv_manifest, bracs_dir


class TestExp052Suite(unittest.TestCase):
    def test_all_five_architectures_forward_equivalence_and_12x12_grid(self):
        x = torch.randn(2, 3, 384, 384)
        for arch, spec in e052.ARCH_SPECS.items():
            model = e052.build_arch_model(arch, num_classes=4, pretrained=False, forbid_c_drive=False).eval()
            with torch.no_grad():
                y_native = model(x)
                y_hook, pre_gap, gap_vec = e052.forward_arch_with_spatial_and_gap(model, arch, x)
                sp12 = e052.pool_student_to_12x12(pre_gap)
            self.assertTrue(torch.allclose(y_native, y_hook, atol=1e-5), f"{arch} forward mismatch")
            self.assertEqual(tuple(sp12.shape), (2, spec["spatial_ch"], 12, 12), f"{arch} spatial grid mismatch")
            self.assertEqual(tuple(gap_vec.shape), (2, spec["gap_dim"]), f"{arch} gap_dim mismatch")
            head_matched = [n for n, _ in model.named_parameters() if e052._is_head_param(arch, n)]
            self.assertEqual(len(head_matched), 2, f"{arch} head param match unexpected: {head_matched}")

    def test_rkd_loss_scale_invariance_and_finite_gradients(self):
        t = torch.randn(6, 32)
        s_same = (t * 3.7).clone().requires_grad_(True)
        loss_zero, _ = e052.compute_rkd_loss(s_same, t)
        self.assertLess(float(loss_zero.item()), 1e-5)

        s_diff = torch.randn(6, 16, requires_grad=True)
        loss_pos, parts = e052.compute_rkd_loss(s_diff, t)
        self.assertGreater(float(loss_pos.item()), 1e-4)
        self.assertGreater(parts["rkd_dist"], 0.0)
        self.assertGreater(parts["rkd_angle"], 0.0)
        loss_pos.backward()
        self.assertTrue(torch.isfinite(s_diff.grad).all(), "RKD backward produced NaN/Inf gradients!")

    def test_zero_leak_logits_kd_generator_and_kl_loss(self):
        recs = [
            {"path": "/fake/train/0_N/a.png", "source": "bracs_train"},
            {"path": "/fake/train/1_PB/b.png", "source": "bracs_train"},
            {"path": "/fake/train/5_DCIS/c.png", "source": "bracs_train"},
            {"path": "/fake/train/6_IC/d.png", "source": "bracs_train"},
            {"path": "/fake/partb/01.jpg", "source": "bach_partb_wsi"},
        ]
        tr_f = torch.randn(5, 16)
        va_f = torch.randn(3, 16)
        tr_lg, va_lg, n_fit = e052.build_zero_leak_teacher_soft_logits(recs, tr_f, va_f, c_val=0.1)
        self.assertEqual(n_fit, 4)
        self.assertEqual(tuple(tr_lg.shape), (5, 4))
        self.assertEqual(tuple(va_lg.shape), (3, 4))
        loss_same, agree = e052.compute_logits_kd_loss(tr_lg, tr_lg, temperature=2.0)
        self.assertLess(float(loss_same.item()), 1e-6)
        self.assertAlmostEqual(agree, 1.0, places=5)

    def test_pretrain_methods_and_standard_backbone_export_strict_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m_path, feats_dir = _build_synthetic_spatial_pool(root)

            # 1) 测试 shufflenet_v2_x1_0 的 global_spatial 预蒸馏 + 断点续训
            ref_shuf = e052.build_arch_model("shufflenet_v2_x1_0", num_classes=4, pretrained=False, forbid_c_drive=False)
            out_shuf = root / "pre_shuf"
            e052.run_exp052_pretrain(
                pool_manifest_path=m_path, spatial_feats_dir=feats_dir, output_dir=out_shuf,
                arch="shufflenet_v2_x1_0", distill_method="global_spatial", init_mode="scratch",
                epochs=2, warmup_epochs=1, batch_size=4, input_size=96, workers=0, device="cpu", forbid_c_drive=False,
            )
            ck_last = torch.load(out_shuf / "last.pt", map_location="cpu", weights_only=False)
            ck_last["epoch"] = 0
            torch.save(ck_last, out_shuf / "last.pt")
            res_shuf = e052.run_exp052_pretrain(
                pool_manifest_path=m_path, spatial_feats_dir=feats_dir, output_dir=out_shuf,
                arch="shufflenet_v2_x1_0", distill_method="global_spatial", init_mode="scratch",
                epochs=2, warmup_epochs=1, batch_size=4, input_size=96, workers=0, device="cpu", forbid_c_drive=False,
            )
            best_shuf = torch.load(res_shuf["pretrain_best_path"], map_location="cpu", weights_only=True)
            self.assertEqual(set(best_shuf["model"].keys()), set(ref_shuf.state_dict().keys()))
            self.assertTrue((out_shuf / "pretrain_attempt_000.log").is_file())
            self.assertTrue((out_shuf / "pretrain_attempt_001.log").is_file())

            # 2) 测试 052-A 三种经典蒸馏方法 (rkd, logits_kd, spatial_only_fitnets)
            for method in ("rkd", "logits_kd", "spatial_only_fitnets"):
                res_m = e052.run_exp052_pretrain(
                    pool_manifest_path=m_path, spatial_feats_dir=feats_dir, output_dir=root / f"pre_{method}",
                    arch="shufflenet_v2_x1_0", distill_method=method, init_mode="scratch",
                    epochs=1, warmup_epochs=1, batch_size=4, input_size=96, workers=0, device="cpu", forbid_c_drive=False,
                )
                ck_m = torch.load(res_m["pretrain_best_path"], map_location="cpu", weights_only=True)
                ref_shuf.load_state_dict(ck_m["model"], strict=True)

    def test_cv_finetune_and_patient_cluster_bootstrap_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m_path, feats_dir = _build_synthetic_spatial_pool(root)
            pre_res = e052.run_exp052_pretrain(
                pool_manifest_path=m_path, spatial_feats_dir=feats_dir, output_dir=root / "pre_shuf",
                arch="shufflenet_v2_x1_0", distill_method="global_spatial", init_mode="scratch",
                epochs=1, warmup_epochs=1, batch_size=4, input_size=96, workers=0, device="cpu", forbid_c_drive=False,
            )

            cv_path, cv_manifest, bracs_dir = _build_synthetic_clustered_cv_and_bracs(root)
            dir_base = root / "ft_base"
            dir_dist = root / "ft_dist"
            for f_idx in range(5):
                e052.finetune_single_fold_052(
                    cv_manifest=cv_manifest, repeat_idx=0, fold_idx=f_idx,
                    fold_dir=dir_base / f"rep0_fold{f_idx}", arch="shufflenet_v2_x1_0",
                    init_mode="scratch", lambda_sp=0.0, epochs=1, batch_size=8,
                    input_size=96, workers=0, device="cpu", forbid_c_drive=False,
                )
                e052.finetune_single_fold_052(
                    cv_manifest=cv_manifest, repeat_idx=0, fold_idx=f_idx,
                    fold_dir=dir_dist / f"rep0_fold{f_idx}", arch="shufflenet_v2_x1_0",
                    init_mode="ckpt", init_from=pre_res["pretrain_best_path"],
                    lambda_sp=0.2, epochs=1, batch_size=8,
                    input_size=96, workers=0, device="cpu", forbid_c_drive=False,
                )

            report, out_json = e052.evaluate_exp052_models(
                cv_manifest_path=cv_path,
                named_dirs=[("Shuf_Base", str(dir_base)), ("Shuf_Dist", str(dir_dist))],
                repeats=[0],
                bracs_dir=bracs_dir,
                pairs=[("Shuf_Dist", "Shuf_Base")],
                output_dir=root / "eval_out",
                device="cpu",
                batch_size=8,
                input_size=96,
                expected_bracs_val=8,
                n_boot=100,
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(report["n_bach_samples"], 24)
            self.assertEqual(report["n_bach_patient_clusters"], 20)
            cb = report["paired_tests"]["bach_cv"]["Shuf_Dist_vs_Shuf_Base"]["patient_cluster_bootstrap"]
            self.assertEqual(cb["n_clusters"], 20)

    def test_efficiency_benchmark_cpu_and_flops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep, out_json = b052.run_efficiency_benchmark(
                output_dir=root / "eff",
                archs=["shufflenet_v2_x1_0", "mobilenet_v3_small"],
                include_teacher=False,
                input_size=96,
                n_warmup_cpu=1,
                n_iters_cpu=3,
                forbid_c_drive=False,
                measure_gpu=False,
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(len(rep["entries"]), 2)
            self.assertGreater(rep["entries"][0]["gflops"], 0.0)
            self.assertGreater(rep["entries"][0]["cpu_bs1_fp32"]["median_ms"], 0.0)

    def test_legacy_dinov2_without_interpolate_pos_encoding_arg_compat(self):
        class StrictLegacyDino(nn.Module):
            # 模拟 transformers 4.43.4 无 interpolate_pos_encoding 形参且无 **kwargs 的签名
            def forward(self, pixel_values, bool_masked_pos=None):
                b, _, h, w = pixel_values.shape
                n_p = (h // 14) * (w // 14)
                return types.SimpleNamespace(last_hidden_state=torch.randn(b, 1 + n_p, 32))

        legacy_m = StrictLegacyDino().eval()
        px = torch.rand(2, 3, 224, 224)
        out = estf.forward_spatial_teacher(legacy_m, px, num_regs=0, device="cpu", use_fp16=False)
        self.assertEqual(tuple(out["spatial_144"].shape), (2, 144, 32))


if __name__ == "__main__":
    unittest.main()

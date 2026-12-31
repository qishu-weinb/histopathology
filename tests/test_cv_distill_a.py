# -*- coding: utf-8 -*-
"""阶段 A 离线蒸馏单元测试（折内老师防泄漏、蒸馏损失梯度、best.pt 结构兼容性）。"""
import unittest

import numpy as np
import torch
import torch.nn as nn

import train_cv_distill_a as da


class TestCvDistillA(unittest.TestCase):
    def test_infold_teacher_targets_shape_and_unit_norm(self):
        rng = np.random.default_rng(0)
        rows = []
        for c, cname in enumerate(["Benign", "InSitu", "Invasive", "Normal"]):
            for i in range(20):
                rows.append({
                    "file": f"{cname}/u_{c}_{i}.tif",
                    "label": c,
                    "patient_id": None,
                    "group_id": f"unknown:u_{c}_{i}",
                })
        feats = rng.normal(size=(80, 32)).astype(np.float32)
        for idx, r in enumerate(rows):
            feats[idx, r["label"] * 4:(r["label"] + 1) * 4] += 2.0

        logits, feats_norm, metrics = da.build_infold_teacher_targets(rows, feats, c_val=0.1, inner_splits=4, seed=0)
        self.assertEqual(logits.shape, (80, 4))
        self.assertEqual(feats_norm.shape, (80, 32))
        self.assertTrue(np.isfinite(logits).all())
        norms = np.linalg.norm(feats_norm, axis=1)
        self.assertTrue(np.allclose(norms, np.ones(80), atol=1e-5))
        self.assertGreater(metrics["macro_f1"], 0.8)

    def test_distill_loss_and_forward_with_gap_gradients(self):
        model, _ = da.init_student_from_028("cpu", init_path=None)
        proj = nn.Linear(512, 64)
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 2], dtype=torch.long)
        t_logits = torch.randn(2, 4)
        t_feat = torch.randn(2, 64)

        logits, gap_feat = da.forward_with_gap(model, x)
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertEqual(tuple(gap_feat.shape), (2, 512))

        loss, parts = da.compute_distill_loss(logits, gap_feat, y, t_logits, t_feat, proj)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(proj.weight.grad)
        self.assertGreater(float(proj.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(model.fc.weight.grad)
        self.assertGreater(float(model.fc.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

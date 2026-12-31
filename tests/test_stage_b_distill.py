# -*- coding: utf-8 -*-
"""阶段 B 无标签特征预蒸馏单元测试。"""
import unittest

import torch

from prepare_unlabeled_distill_pool import split_train_val_by_group
from train_cv_distill_a import forward_with_gap, init_student_from_028
from train_stage_b_pretrain import (
    MLPProjector,
    compute_pretrain_loss,
    expand_bracs_train_records,
    standardize_and_l2_normalize,
)


class TestStageBDistill(unittest.TestCase):
    def test_split_train_val_by_group_zero_leak(self):
        recs = []
        for i in range(20):
            for j in range(5):
                recs.append({"path": f"p_{i}_{j}.jpg", "source": "bach_partb_wsi", "group_id": f"partb:W{i}"})
        for i in range(20):
            for j in range(3):
                recs.append({"path": f"b_{i}_{j}.png", "source": "bracs_train", "group_id": f"bracs:B{i}"})
        tr, va = split_train_val_by_group(recs, val_frac=0.1, seed=0)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertEqual(len(tr) + len(va), len(recs))
        self.assertFalse({r["group_id"] for r in tr} & {r["group_id"] for r in va})

    def test_standardize_and_l2_normalize(self):
        tr = torch.randn(40, 32, dtype=torch.float16) * 5.0 + 3.0
        va = torch.randn(10, 32, dtype=torch.float16) * 5.0 + 3.0
        tr_n, va_n = standardize_and_l2_normalize(tr, va)
        self.assertTrue(torch.allclose(tr_n.norm(dim=1), torch.ones(40), atol=1e-4))
        self.assertTrue(torch.allclose(va_n.norm(dim=1), torch.ones(10), atol=1e-4))

    def test_expand_bracs_train_records(self):
        recs = [
            {"path": "p0.jpg", "source": "bach_partb_wsi"},
            {"path": "b0.png", "source": "bracs_train"},
        ]
        feats = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        out_r, out_f = expand_bracs_train_records(recs, feats, bracs_repeat=3)
        self.assertEqual(len(out_r), 4)
        self.assertEqual(tuple(out_f.shape), (4, 2))
        self.assertTrue(torch.allclose(out_f[1], torch.tensor([0.0, 1.0])))
        self.assertTrue(torch.allclose(out_f[3], torch.tensor([0.0, 1.0])))

    def test_pretrain_loss_and_gradients(self):
        model, _ = init_student_from_028("cpu", init_path=None)
        proj = MLPProjector(512, 128, 64)
        x = torch.randn(2, 3, 224, 224)
        target = torch.nn.functional.normalize(torch.randn(2, 64), dim=1)
        _, gap = forward_with_gap(model, x)
        loss, cos_m, loss_cos = compute_pretrain_loss(gap, target, proj)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(-1.01 <= cos_m <= 1.01)
        loss.backward()
        self.assertGreater(float(proj.net[0].weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

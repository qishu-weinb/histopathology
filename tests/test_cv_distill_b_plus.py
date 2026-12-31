# -*- coding: utf-8 -*-
"""046 阶段 B-2+ 单元测试（热身冻结模式、特征标准化一致性、损失梯度与投影头校验）。"""
import unittest

import numpy as np
import torch

from model_factory import build_model
from train_cv_distill_a import forward_with_gap
from train_cv_distill_b_plus import (
    compute_b_plus_loss,
    set_head_warmup_mode,
    set_joint_finetune_mode,
    standardize_with_stats,
)
from train_stage_b_pretrain import MLPProjector


class TestCvDistillBPlus(unittest.TestCase):
    def test_head_warmup_freezes_backbone_and_bn(self):
        m = build_model(
            num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
            pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
        )
        proj = MLPProjector(512, 64, 32)
        set_head_warmup_mode(m)
        for name, p in m.named_parameters():
            if name.startswith("fc."):
                self.assertTrue(p.requires_grad)
            else:
                self.assertFalse(p.requires_grad)
        self.assertFalse(m.fusion_bn.training)
        self.assertTrue(m.fc.training)

        set_joint_finetune_mode(m, proj)
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        self.assertTrue(m.fusion_bn.training)
        self.assertTrue(proj.training)

    def test_standardize_with_stats_unit_norm(self):
        rng = np.random.default_rng(7)
        x = rng.normal(loc=2.0, scale=3.0, size=(12, 32)).astype(np.float32)
        mean = x.mean(axis=0, keepdims=True)
        std = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        xn = standardize_with_stats(x, mean, std)
        self.assertTrue(np.allclose(np.linalg.norm(xn, axis=1), np.ones(12), atol=1e-5))

    def test_compute_b_plus_loss_backward(self):
        m = build_model(
            num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
            pretrained=False, vit_variant="mobilevit_xxs", ordinal=False, model_variant="fusion",
        )
        proj = MLPProjector(512, 64, 32)
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 3], dtype=torch.long)
        tl = torch.randn(2, 4)
        tf = torch.nn.functional.normalize(torch.randn(2, 32), dim=1)
        logits, gap = forward_with_gap(m, x)
        loss, parts = compute_b_plus_loss(logits, gap, y, tl, tf, proj, alpha=0.5, beta=0.3, temperature=2.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(parts["feat"], 0.0)
        loss.backward()
        self.assertGreater(float(m.fc.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(proj.net[0].weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

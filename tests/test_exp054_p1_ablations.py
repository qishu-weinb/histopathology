# -*- coding: utf-8 -*-
"""实验 054（P1 补充消融与辅助损失）单元测试：
1. 验证 compute_malignant_aux_bce 与手算 BCE(y_mal, P(InSitu)+P(Invasive)) 数值逐位等价且极端 logits 无 NaN；
2. 验证 mal_bce_alpha=0.0 与原 051 contract 100% 向后兼容，alpha=0.25 正确写入 contract；
3. 验证 P1-2（lambda_sp=0.0 + backbone_wd=0.0 + fc_lr=5e-4）与 051-A3 严格仅差 lambda_sp 单因素。
"""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_factory import build_model
from train_cv_anti_forgetting_051 import (
    build_fold_contract,
    build_optimizer_and_scheduler,
    compute_l2sp_loss,
    compute_malignant_aux_bce,
)


def test_malignant_aux_bce_exact_and_stable():
    torch.manual_seed(0)
    logits = torch.randn(16, 4, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)

    loss = compute_malignant_aux_bce(logits, labels)
    probs = torch.softmax(logits.detach().double(), dim=1)
    q = probs[:, 1] + probs[:, 2]
    y_mal = ((labels == 1) | (labels == 2)).double()
    ref = -(y_mal * torch.log(q) + (1.0 - y_mal) * torch.log(1.0 - q)).mean()
    assert abs(float(loss.item()) - float(ref.item())) < 1e-6

    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 极端 logits（+60 / -60）下无 NaN / Inf
    ext = torch.tensor([[60.0, -60.0, -60.0, 0.0], [-60.0, 60.0, 50.0, -60.0]], requires_grad=True)
    ext_y = torch.tensor([1, 0], dtype=torch.long)
    ext_loss = compute_malignant_aux_bce(ext, ext_y)
    assert torch.isfinite(ext_loss)
    ext_loss.backward()
    assert torch.isfinite(ext.grad).all()


def test_contract_and_l2sp_zero_single_factor():
    c0 = build_fold_contract(
        mode="l2sp", repeat_idx=0, fold_idx=0, init_sha256="abc",
        input_size=384, epochs=50, batch_size=16, lr=2e-5, min_lr=2e-6,
        fc_lr=5e-4, fc_min_lr=5e-5, weight_decay=1e-4, backbone_wd=0.0,
        lambda_sp=0.0, seed=0, bracs_cfg=None, mal_bce_alpha=0.0,
    )
    assert "mal_bce_alpha" not in c0
    assert c0["backbone_wd"] == 0.0 and c0["lambda_sp"] == 0.0

    c1 = build_fold_contract(
        mode="l2sp", repeat_idx=0, fold_idx=0, init_sha256="abc",
        input_size=384, epochs=50, batch_size=16, lr=2e-5, min_lr=2e-6,
        fc_lr=5e-4, fc_min_lr=5e-5, weight_decay=1e-4, backbone_wd=0.0,
        lambda_sp=0.2, seed=0, bracs_cfg=None, mal_bce_alpha=0.25,
    )
    assert c1["mal_bce_alpha"] == 0.25

    model = build_model(num_classes=4, pretrained=False, model_variant="fusion")
    anchor = {k: p.detach().clone() for k, p in model.named_parameters() if not k.startswith("fc.")}
    opt, _, bb_wd = build_optimizer_and_scheduler(
        model=model, bracs_head=None, epochs=50, lr=2e-5, min_lr=2e-6,
        fc_lr=5e-4, fc_min_lr=5e-5, weight_decay=1e-4, lambda_sp=0.0,
        backbone_wd_override=0.0,
    )
    assert bb_wd == 0.0
    assert opt.param_groups[0]["weight_decay"] == 0.0
    assert opt.param_groups[0]["lr"] == 2e-5
    assert opt.param_groups[1]["weight_decay"] == 1e-4
    assert opt.param_groups[1]["lr"] == 5e-4

    # 验证 lambda_sp=0.0 时惩罚项精确为 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("fc."):
                p.add_(0.01)
                break
    sp_loss, drift = compute_l2sp_loss(model, anchor, lambda_sp=0.0)
    assert float(sp_loss.item()) == 0.0 and drift > 0.0


class TestExp054Suite(unittest.TestCase):
    def test_01_malignant_aux_bce_exact_and_stable(self):
        test_malignant_aux_bce_exact_and_stable()

    def test_02_contract_and_l2sp_zero_single_factor(self):
        test_contract_and_l2sp_zero_single_factor()


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""LP-FT 两阶段训练（035）的针对性测试（方案：先冻结主干只训 fc，再整体微调）。

验收点：
- 默认关闭（lp=0）不改变原路径行为；
- 阶段1只有 fc 可训练、主干与融合层置 eval（BN 统计不变）、dropout 保持 train；
- 阶段1优化器仅 fc 且学习率恒定；
- 阶段2学习率日程与参照实验（epochs-lp 轮、warmup=0）逐位同构；
- 合同 v3 纳入 lp 字段且改动可被检出；
- 集成：完整两阶段训练 + 阶段边界断点恢复（跳过阶段1优化器状态）。
数据与模型均为合成（CPU 小图 + Tiny 模型），不触碰真实 BACH。
"""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import experiment_contract as ec
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class TinyNet(nn.Module):
    """模仿 fusion 模型的关键属性名（cnn/vit/fusion_conv/fusion_bn/dropout/fc）。"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.model_variant = "fusion"  # 与 argv 一致，通过 checkpoint 变体校验
        self.cnn = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))
        self.vit = nn.Linear(4, 4)  # 仅用于形成独立参数组，forward 不使用
        self.fusion_conv = nn.Conv2d(4, 8, 1)
        self.fusion_bn = nn.BatchNorm2d(8)
        self.fusion_act = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = self.fusion_act(self.fusion_bn(self.fusion_conv(f)))
        return self.fc(self.dropout(self.gap(f).flatten(1)))


def _ns(**kw):
    ns = lambda: None
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


class DummyLogger:
    def __init__(self):
        self.lines = []

    def log(self, msg):
        self.lines.append(str(msg))


class LpHeadUnitTests(unittest.TestCase):
    def test_apply_stage_freezes_backbone(self):
        model = TinyNet()
        trainable = train.apply_lp_head_stage(model, True)
        self.assertEqual(trainable, sum(p.numel() for p in model.fc.parameters()))
        for name in ("cnn", "fusion_conv", "fusion_bn", "vit"):
            for p in getattr(model, name).parameters():
                self.assertFalse(p.requires_grad, name)
        for p in model.fc.parameters():
            self.assertTrue(p.requires_grad)
        trainable_all = train.apply_lp_head_stage(model, False)
        self.assertEqual(trainable_all, sum(p.numel() for p in model.parameters()))

    def test_train_one_epoch_lp_stage(self):
        torch.manual_seed(0)
        model = TinyNet()
        train.apply_lp_head_stage(model, True)
        args = _ns(cutmix=0.0, mixup=0.0, log_every=1, lp_head_lr=0.05,
                   weight_decay=1e-4)
        optimizer, scheduler = train.build_lp_head_optimizer(model, args)
        images = torch.rand(4, 3, 16, 16)
        labels = torch.tensor([0, 1, 0, 1])
        bn_before = model.fusion_bn.running_mean.clone()
        cnn_bn_before = model.cnn[1].running_mean.clone()
        conv_before = model.cnn[0].weight.clone()
        fc_before = model.fc.weight.clone()
        logger = DummyLogger()
        train.train_one_epoch(model, [(images, labels)], nn.CrossEntropyLoss(),
                              optimizer, "cpu", 0, args, logger,
                              lp_head_stage=True)
        # 主干权重与 BN 统计完全不动；fc 更新
        self.assertTrue(torch.equal(model.cnn[0].weight, conv_before))
        self.assertTrue(torch.equal(model.fusion_bn.running_mean, bn_before))
        self.assertTrue(torch.equal(model.cnn[1].running_mean, cnn_bn_before))
        self.assertFalse(torch.equal(model.fc.weight, fc_before))
        # 模式：主干 eval、dropout 保持 train
        self.assertFalse(model.cnn.training)
        self.assertFalse(model.fusion_bn.training)
        self.assertTrue(model.dropout.training)
        # 学习率恒定
        lrs = [optimizer.param_groups[0]["lr"]]
        for _ in range(3):
            scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])
        self.assertTrue(all(abs(v - 0.05) < 1e-12 for v in lrs))

    def test_default_path_unchanged(self):
        torch.manual_seed(0)
        model = TinyNet()
        args = _ns(cutmix=0.0, mixup=0.0, log_every=1, lr=1e-3,
                   weight_decay=1e-4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        images = torch.rand(4, 3, 16, 16)
        labels = torch.tensor([0, 1, 0, 1])
        bn_before = model.fusion_bn.running_mean.clone()
        train.train_one_epoch(model, [(images, labels)], nn.CrossEntropyLoss(),
                              optimizer, "cpu", 0, args, DummyLogger())
        # 默认 lp_head_stage=False：全部 train 模式，BN 统计照常更新
        self.assertTrue(model.cnn.training)
        self.assertFalse(torch.equal(model.fusion_bn.running_mean, bn_before))

    def test_stage2_schedule_isomorphic_to_reference(self):
        """lp=10/epochs=60 的阶段2日程应与参照（epochs=50、warmup=0）逐位一致。"""
        model = TinyNet()
        args = _ns(lr=2e-5, min_lr=2e-6, epochs=60, vit_lr_scale=0.5,
                   weight_decay=1e-4)
        optimizer, scheduler = train.build_stage2_optimizer(model, args, 10)

        def ref_lambda(ep, epochs=50):
            prog = ep / max(1, epochs)
            floor = args.min_lr / args.lr
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

        seen = []
        for _ in range(50):
            seen.append([g["lr"] for g in optimizer.param_groups])
            scheduler.step()
        for s, lrs in enumerate(seen):
            scale = ref_lambda(s)
            self.assertAlmostEqual(lrs[0], args.lr * scale, delta=1e-12)
            self.assertAlmostEqual(lrs[1], args.lr * args.vit_lr_scale * scale,
                                   delta=1e-12)
        self.assertAlmostEqual(seen[0][0], args.lr, delta=1e-12)
        self.assertAlmostEqual(seen[-1][0], args.lr * ref_lambda(49), delta=1e-12)


class LpContractTests(unittest.TestCase):
    def test_contract_v3_includes_lp_fields(self):
        self.assertEqual(ec.CONTRACT_VERSION, 3)
        base = {k: 0 for k in ec.CONTRACT_FIELDS}
        base["class_labels"] = []
        c1 = ec.training_contract(dict(base, lp_head_epochs=10, lp_head_lr=1e-3))
        c0 = ec.training_contract(dict(base, lp_head_epochs=0, lp_head_lr=0.0))
        self.assertEqual(c1["lp_head_epochs"], 10)
        self.assertEqual(c1["lp_head_lr"], 1e-3)
        result = ec.contract_diff(c0, c1)
        self.assertIn("lp_head_epochs", result["violations"])
        self.assertIn("lp_head_lr", result["violations"])

    def test_validate_lp_args(self):
        good = _ns(model_variant="fusion", resize_mode="stretch", tta=False,
                   mixup=0.0, cutmix=0.0, data_layout="bach-whole",
                   pretrained=False, partition_reference="", patient_map="",
                   lp_head_epochs=10, lp_head_lr=1e-3, epochs=60,
                   warmup_epochs=0)
        train.validate_model_args(good)
        with self.assertRaises(ValueError):
            train.validate_model_args(_ns(**{**vars(good), "lp_head_lr": 0.0}))
        with self.assertRaises(ValueError):
            train.validate_model_args(_ns(**{**vars(good), "lp_head_epochs": 60}))
        with self.assertRaises(ValueError):
            train.validate_model_args(_ns(**{**vars(good), "warmup_epochs": 3}))


def make_split_data(root: Path):
    rng = np.random.default_rng(7)
    for split, n in (("train", 3), ("val", 2)):
        for cls in ("0", "1"):
            folder = root / split / cls
            folder.mkdir(parents=True)
            for slide in range(n):
                for patch_idx in range(2):
                    array = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
                    Image.fromarray(array).save(
                        folder / f"s{split}{cls}{slide}_{patch_idx}_{cls}.png")


class LpIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.base = Path(self._tmp.name)
        self.data = self.base / "data"
        make_split_data(self.data)
        self.ckpt = self.base / "ckpt"

    def tearDown(self):
        self._tmp.cleanup()

    def _argv(self, extra=()):
        return ["train.py", "--data-dir", str(self.data),
                "--ckpt-dir", str(self.ckpt),
                "--log-file", str(self.base / "train.log"),
                "--metrics-file", str(self.base / "metrics.csv"),
                "--pred-file", str(self.base / "pred.csv"),
                "--num-classes", "2", "--input-size", "16", "--batch-size", "4",
                "--epochs", "2", "--lp-head-epochs", "1", "--lp-head-lr", "0.05",
                "--lr", "2e-5", "--min-lr", "2e-6", "--warmup-epochs", "0",
                "--workers", "0", "--no-amp", "--no-tta", "--mixup", "0",
                "--cutmix", "0", "--ema-decay", "0", "--class-weights", "none",
                "--model-variant", "fusion", "--no-pretrained",
                "--pid-scheme", "bach", "--seed", "0", *extra]

    def _logs(self):
        return "\n".join(p.read_text(encoding="utf-8")
                         for p in sorted(self.base.glob("train*.log")))

    def _run(self, extra=()):
        with patch("sys.argv", self._argv(extra)), \
                patch.object(train, "build_configured_model",
                             side_effect=lambda **kw: TinyNet(kw["num_classes"])), \
                patch("torch.cuda.is_available", return_value=False), \
                redirect_stdout(io.StringIO()):
            train.main()

    def test_full_two_stage_and_boundary_resume(self):
        self._run()
        text = self._logs()
        self.assertIn("[LP-FT] 阶段1：epoch 0..0 仅训练 fc", text)
        self.assertIn("阶段1结束，解冻全部参数", text)
        payload = torch.load(self.ckpt / "last.pt", map_location="cpu",
                             weights_only=False)
        self.assertEqual(payload["epoch"], 1)
        # 阶段2优化器：非ViT + ViT 两组
        self.assertEqual(len(payload["optimizer"]["param_groups"]), 2)
        contract = payload["args"]["recipe_contract_state"]
        self.assertEqual(contract["lp_head_epochs"], 1)
        self.assertEqual(contract["lp_head_lr"], 0.05)

        # 人为构造阶段边界断点：epoch=0 且保存的是阶段1（单组）优化器
        boundary = dict(payload)
        boundary["epoch"] = 0
        head = torch.optim.AdamW(list(TinyNet().fc.parameters()), lr=0.05)
        boundary["optimizer"] = head.state_dict()
        torch.save(boundary, self.ckpt / "last.pt")

        self._run()
        text2 = self._logs()
        self.assertIn("本次从 boundary 继续", text2)
        self.assertIn("断点恰在阶段边界", text2)
        payload2 = torch.load(self.ckpt / "last.pt", map_location="cpu",
                              weights_only=False)
        self.assertEqual(payload2["epoch"], 1)
        self.assertEqual(len(payload2["optimizer"]["param_groups"]), 2)


if __name__ == "__main__":
    unittest.main()

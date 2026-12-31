# -*- coding: utf-8 -*-
"""来源级逐图损失权重的针对性测试（方案任务5，CPU，合成小数据）。

覆盖：公式与类内归一化、alpha=0 关闭语义、SourceWeightedLoss 的
加权/两参退回口径、WeightedSubset 不改长度与顺序、train_one_epoch
接线、run_training 入口互斥守卫、合同字段纳入。
"""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import experiment_contract as ec
import train
from source_weighting import (SourceWeightedLoss, WeightedSubset,
                              compute_source_weights, pick_group_key,
                              summarize_by_group, weights_sha256)


def _records(groups):
    """groups: [(label, group_id, n), ...] → 清单 records。"""
    rows = []
    for c, g, n in groups:
        for i in range(n):
            rows.append({"file": f"{g}_{i}.tif", "label": c, "source_id": g,
                         "group_id": g})
    return rows


class WeightFormulaTests(unittest.TestCase):
    def test_alpha_zero_all_ones(self):
        recs = _records([(0, "p1", 21), (0, "p2", 1)])
        self.assertEqual(compute_source_weights(recs, 0.0), [1.0] * 22)
        self.assertEqual(compute_source_weights(recs, -1.0), [1.0] * 22)

    def test_class_mean_is_one_and_large_group_smaller(self):
        recs = _records([(0, "big", 21), (0, "s", 1), (1, "big", 3), (1, "t", 1)])
        w = compute_source_weights(recs, 0.25)
        for c in (0, 1):
            cw = [x for rec, x in zip(recs, w) if rec["label"] == c]
            self.assertAlmostEqual(sum(cw) / len(cw), 1.0, places=9)
        # 大组单图权重必须小于 singleton
        self.assertLess(w[0], w[21])
        # 手算：类0 u=n^-0.25，归一化到均值1
        u = 21 ** -0.25
        mean = (21 * u + 1) / 22
        self.assertAlmostEqual(w[0], u / mean, places=9)
        self.assertAlmostEqual(w[21], 1.0 / mean, places=9)

    def test_group_key_selection(self):
        self.assertEqual(pick_group_key(_records([(0, "p", 2)])), "group_id")
        plain = [{"label": 0, "source_id": "b001"}]
        self.assertEqual(pick_group_key(plain), "source_id")

    def test_summarize_separates_classes(self):
        # 同一患者跨类：汇总必须按 (类别, 来源) 分开，不能合并
        recs = _records([(0, "p14", 2), (1, "p14", 3)])
        tot = summarize_by_group(recs, compute_source_weights(recs, 0.25),
                                 "group_id")
        self.assertEqual(set(tot), {(0, "p14"), (1, "p14")})

    def test_sha256_deterministic_and_sensitive(self):
        recs = _records([(0, "a", 4), (0, "b", 1)])
        w1 = compute_source_weights(recs, 0.25)
        w2 = compute_source_weights(recs, 0.25)
        self.assertEqual(weights_sha256(w1), weights_sha256(w2))
        self.assertNotEqual(weights_sha256(w1),
                            weights_sha256(compute_source_weights(recs, 0.5)))

    def test_032_benign_patient14_total_matches_plan(self):
        # 方案声称 alpha=0.25 时患者14良性总权重约 12.70；
        # 用 032 冻结清单核验（产物在仓库才跑）。
        p = Path(__file__).resolve().parents[1] / \
            "checkpoints_bach_ref032_20261029/seed0/split.json"
        if not p.exists():
            self.skipTest("032 split.json 不在")
        import json
        tr = json.loads(p.read_text(encoding="utf-8"))["train"]
        w = compute_source_weights(tr, 0.25)
        tot = summarize_by_group(tr, w, "group_id")
        self.assertAlmostEqual(tot[(0, "patient:14")], 12.70, delta=0.01)
        for c in range(4):
            s = sum(v for (cc, _), v in tot.items() if cc == c)
            self.assertAlmostEqual(s, 60.0, delta=0.01)


class LossSemanticsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(4, 3, requires_grad=True)
        self.labels = torch.tensor([0, 1, 2, 1])
        self.ls = 0.1

    def test_two_arg_call_equals_plain_ce(self):
        base = nn.CrossEntropyLoss(label_smoothing=self.ls)
        w = SourceWeightedLoss(None, self.ls)
        self.assertAlmostEqual(
            float(w(self.logits, self.labels)),
            float(base(self.logits, self.labels)), places=6)

    def test_weighted_mean_formula(self):
        weights = torch.tensor([1.0, 2.0, 0.5, 0.0])
        w = SourceWeightedLoss()
        per = F.cross_entropy(self.logits, self.labels, reduction="none")
        expected = (per * weights).mean()
        got = w(self.logits, self.labels, weights)
        self.assertAlmostEqual(float(got), float(expected), places=6)
        # 零权重样本不贡献梯度
        self.logits.grad = None
        w(self.logits, self.labels, torch.tensor([0., 0., 0., 0.])).backward()
        self.assertAlmostEqual(float(self.logits.grad.abs().sum()), 0.0, places=6)

    def test_class_weights_compose(self):
        cw = torch.tensor([1.0, 2.0, 0.5])
        w = SourceWeightedLoss(cw, 0.0)
        base = nn.CrossEntropyLoss(weight=cw)
        self.assertAlmostEqual(float(w(self.logits, self.labels)),
                               float(base(self.logits, self.labels)), places=6)


class _PairDS(Dataset):
    def __init__(self, n=6):
        g = torch.Generator().manual_seed(5)
        self.x = torch.randn(n, 3, generator=g)
        self.y = torch.randint(0, 2, (n,), generator=g)
        self.targets = self.y.tolist()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


class WiringTests(unittest.TestCase):
    def test_weighted_subset_preserves_length_order_and_targets(self):
        base = _PairDS()
        w = WeightedSubset(base, [1.0, 2.0] * 3)
        self.assertEqual(len(w), 6)
        self.assertEqual(w.targets, base.targets)
        img, label, weight = w[3]
        self.assertEqual(label, base[3][1])
        self.assertTrue(torch.allclose(img, base[3][0]))
        self.assertEqual(weight, 2.0)
        with self.assertRaises(ValueError):
            WeightedSubset(base, [1.0])

    def test_train_one_epoch_uses_sample_weights(self):
        base = _PairDS()
        weights = [1.0, 1.0, 1.0, 1.0, 1.0, 8.0]
        loader = DataLoader(WeightedSubset(base, weights), batch_size=6)
        model = nn.Linear(3, 2)
        with torch.no_grad():
            per = F.cross_entropy(model(base.x), base.y, reduction="none")
        expected = float((per * torch.tensor(weights)).mean())
        args = Namespace(mixup=0.0, cutmix=0.0, log_every=10)
        loss, acc, _ = train.train_one_epoch(
            model, loader, SourceWeightedLoss(), torch.optim.SGD(
                model.parameters(), lr=0.0), "cpu", 0, args, train.Logger(None))
        self.assertAlmostEqual(loss, expected, places=5)

    def test_unweighted_loader_path_unchanged(self):
        loader = DataLoader(_PairDS(), batch_size=3)
        model = nn.Linear(3, 2)
        args = Namespace(mixup=0.0, cutmix=0.0, log_every=10)
        loss, _, _ = train.train_one_epoch(
            model, loader, nn.CrossEntropyLoss(), torch.optim.SGD(
                model.parameters(), lr=0.0), "cpu", 0, args, train.Logger(None))
        self.assertTrue(math.isfinite(loss))

    def _argv(self, extra):
        return ["train.py", "--data-layout", "bach-whole", "--device", "cpu",
                "--workers", "0", "--no-amp", "--class-weights", "none",
                "--ema-decay", "0", "--mixup", "0", "--cutmix", "0",
                "--ckpt-dir", "tests/_tmp_guard", "--log-file", "",
                "--metrics-file", "tests/_tmp_guard/m.csv",
                "--pred-file", "tests/_tmp_guard/p.csv"] + extra

    def test_run_training_guards_reject_bad_combos(self):
        def boom(*a, **k):
            raise AssertionError("守卫必须在数据加载之前拒绝")

        cases = [
            (["--source-weight-alpha", "0.25", "--mixup", "0.5"], "mixup"),
            (["--source-weight-alpha", "0.25", "--cutmix", "0.5"], "cutmix"),
        ]
        for extra, pattern in cases:
            with self.subTest(pattern=pattern), \
                    patch("sys.argv", self._argv(extra)), \
                    patch.object(train, "get_dataloaders", side_effect=boom), \
                    redirect_stdout(io.StringIO()):
                args = train.parse_args()
                with self.assertRaisesRegex(ValueError, pattern):
                    train.run_training(args)

    def test_run_training_rejects_non_bach_whole_layout(self):
        with patch("sys.argv", ["train.py", "--device", "cpu", "--workers", "0",
                                "--source-weight-alpha", "0.25", "--log-file", "",
                                "--mixup", "0", "--cutmix", "0"]), \
                patch.object(train, "get_dataloaders",
                             side_effect=AssertionError("不得加载数据")), \
                redirect_stdout(io.StringIO()):
            args = train.parse_args()
            with self.assertRaisesRegex(ValueError, "bach-whole"):
                train.run_training(args)

    def test_contract_includes_source_weight_fields(self):
        a = {"source_weight_alpha": 0.0, "source_weights_sha256": None}
        b = {"source_weight_alpha": 0.25, "source_weights_sha256": "ab" * 32}
        result = ec.contract_diff(ec.training_contract(a), ec.training_contract(b))
        self.assertIn("source_weight_alpha", result["violations"])
        self.assertIn("source_weights_sha256", result["violations"])


if __name__ == "__main__":
    unittest.main()

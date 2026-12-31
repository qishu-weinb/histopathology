# -*- coding: utf-8 -*-
"""038 混合训练入口的针对性测试：每 epoch 抽样流、BRACS 池枚举与互斥、混合清单。

仅 CPU 与合成数据，不加载真实 BACH/BRACS 数据集。
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

import train
import train_bracs_mix as mix

ROOT = Path(__file__).resolve().parents[1]


def build_tree(root, spec):
    """按 {split: {类别目录: [(wsi, 亚型, roi)]}} 生成合成 BRACS 目录树。"""
    for split, folders in spec.items():
        for folder, ids in folders.items():
            d = root / split / folder
            d.mkdir(parents=True, exist_ok=True)
            for wsi, subtype, roi in ids:
                color = (wsi * 7 % 256, len(subtype) * 30 % 256, roi * 50 % 256)
                Image.new("RGB", (10, 8), color).save(d / f"BRACS_{wsi}_{subtype}_{roi}.png")


# train 池每类 5 张（> 每类抽样 2 张），val/test 各 1 张且 WSI 不重叠。
POOL_SPEC = {
    "train": {
        "0_N": [(100 + i, "N", 1) for i in range(5)],
        "1_PB": [(200 + i, "PB", 1) for i in range(5)],
        "5_DCIS": [(300 + i, "DCIS", 1) for i in range(5)],
        "6_IC": [(400 + i, "IC", 1) for i in range(5)],
    },
    "val": {"0_N": [(901, "N", 1)], "1_PB": [(902, "PB", 1)],
            "5_DCIS": [(903, "DCIS", 1)], "6_IC": [(904, "IC", 1)]},
    "test": {"0_N": [(911, "N", 1)], "1_PB": [(912, "PB", 1)],
             "5_DCIS": [(913, "DCIS", 1)], "6_IC": [(914, "IC", 1)]},
}
POOL_EXPECTED_TEST = {"0_N": 5, "1_PB": 5, "5_DCIS": 5, "6_IC": 5}


class SamplerTests(unittest.TestCase):
    """每 epoch 抽样器：确定性、组成、无重复、断点恢复等价、审计核对。"""

    def make(self, seed=0, per_class=2, audit=None):
        n_bach = 6
        by_label = {label: [n_bach + label * 5 + i for i in range(5)]
                    for label in range(4)}
        return mix.MixedEpochSampler(n_bach, by_label, seed, per_class, audit=audit)

    def test_deterministic_and_composition(self):
        s = self.make(seed=7)
        first = s.sample(3)
        second = self.make(seed=7).sample(3)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6 + 4 * 2)
        self.assertEqual(len(set(first)), len(first))  # 无重复
        bach_part = [i for i in first if i < 6]
        self.assertEqual(sorted(bach_part), list(range(6)))  # BACH 全量
        bracs_part = [i for i in first if i >= 6]
        by_label = {label: [6 + label * 5 + i for i in range(5)]
                    for label in range(4)}
        for label in range(4):
            picked = [i for i in bracs_part if i in by_label[label]]
            self.assertEqual(len(picked), 2)  # 每类恰 2 张

    def test_epoch_changes_realization(self):
        s = self.make(seed=0)
        realizations = {tuple(s.sample(e)) for e in range(8)}
        self.assertGreater(len(realizations), 1)  # 跨 epoch 抽样会变化

    def test_seed_changes_realization(self):
        a = self.make(seed=0).sample(0)
        b = self.make(seed=1).sample(0)
        self.assertNotEqual(a, b)

    def test_iter_requires_set_epoch(self):
        s = self.make()
        with self.assertRaises(RuntimeError):
            iter(s)

    def test_iter_matches_sample_after_set_epoch(self):
        s = self.make(seed=3)
        s.set_epoch(5)
        self.assertEqual(list(iter(s)), s.sample(5))

    def test_audit_mismatch_rejected(self):
        s_ok = self.make(seed=3)
        good = {str(5): s_ok.sample(5)}
        s = self.make(seed=3, audit={"epochs": good})
        s.set_epoch(5)
        self.assertEqual(list(iter(s)), s_ok.sample(5))
        bad = {str(5): s_ok.sample(5)[:-1] + [s_ok.sample(5)[0]]}
        s_bad = self.make(seed=3, audit={"epochs": bad})
        s_bad.set_epoch(5)
        with self.assertRaises(RuntimeError):
            iter(s_bad)


class PoolTests(unittest.TestCase):
    """BRACS 池枚举：标签映射、逐文件哈希、池规模与跨划分互斥。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.tmp = Path(self._tmp.name)
        self.data = self.tmp / "bracs"
        build_tree(self.data, POOL_SPEC)

    def tearDown(self):
        self._tmp.cleanup()

    def test_mapping_counts_and_hashes(self):
        items, records, pool_sha, val_wsi, test_wsi = mix.build_bracs_pool(
            str(self.data), expected=POOL_EXPECTED_TEST)
        self.assertEqual(len(items), 20)
        # 0_N→3(正常) 1_PB→0(良性) 5_DCIS→1(原位癌) 6_IC→2(浸润癌)
        labels = sorted(label for _, label, _ in items)
        self.assertEqual(labels, sorted([3] * 5 + [0] * 5 + [1] * 5 + [2] * 5))
        self.assertEqual({wsi for _, _, wsi in items},
                         {str(100 + i) for i in range(5)}
                         | {str(200 + i) for i in range(5)}
                         | {str(300 + i) for i in range(5)}
                         | {str(400 + i) for i in range(5)})
        for rec in records:
            path = self.data / rec["file"]
            self.assertTrue(path.is_file())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(rec["sha256"], digest)
        self.assertEqual(pool_sha, mix.canonical_sha256(records))
        self.assertEqual(val_wsi, [str(w) for w in (901, 902, 903, 904)])
        self.assertEqual(test_wsi, [str(w) for w in (911, 912, 913, 914)])

    def test_count_mismatch_rejected(self):
        wrong = dict(POOL_EXPECTED_TEST, **{"1_PB": 4})
        with self.assertRaises(ValueError):
            mix.build_bracs_pool(str(self.data), expected=wrong)

    def test_pool_val_wsi_overlap_rejected(self):
        spec = json.loads(json.dumps(POOL_SPEC))
        spec["train"]["1_PB"].append((902, "PB", 2))  # 902 在官方 val 中
        data = self.tmp / "bracs_leak"
        build_tree(data, spec)
        expected = dict(POOL_EXPECTED_TEST, **{"1_PB": 6})
        with self.assertRaises(ValueError):
            mix.build_bracs_pool(str(data), expected=expected)

    def test_malformed_name_rejected(self):
        bad = self.tmp / "bracs_bad"
        build_tree(bad, POOL_SPEC)
        (bad / "train" / "0_N" / "not_bracs.png").write_bytes(b"x")
        with self.assertRaises(ValueError):
            mix.build_bracs_pool(str(bad),
                                 expected=dict(POOL_EXPECTED_TEST, **{"0_N": 6}))


class ManifestTests(unittest.TestCase):
    """混合清单必须与训练 seed 无关（三 seed 合同除 seed 外一致）。"""

    def test_seed_independent(self):
        bach_manifest = {"data_dir": "X", "train": [{"file": "Benign\\b001.png",
                                                      "label": 0, "source_id": "b001"}],
                         "val": []}
        records = [{"file": "train/0_N/BRACS_1_N_1.png", "label": 3,
                    "source_id": "1", "sha256": "ab" * 32}]
        kwargs = dict(bach_manifest=bach_manifest, bracs_dir="bracs",
                      pool_records=records, pool_sha256="cd" * 32,
                      val_wsi=["9"], test_wsi=["10"], bracs_per_class=60)
        m1 = mix.build_mixed_manifest(**kwargs)
        m2 = mix.build_mixed_manifest(**kwargs)
        self.assertEqual(mix.canonical_sha256(m1), mix.canonical_sha256(m2))
        text = json.dumps(m1, ensure_ascii=False)
        self.assertNotIn('"seed"', text)  # 清单不嵌入任何 seed 值


class LoaderWiringTests(unittest.TestCase):
    """抽样器 + 静态数据集 + DataLoader 的联动（workers=0，CPU）。"""

    def test_two_epochs_composition(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            bach_files, items = [], []
            for i in range(6):  # 6 张合成 BACH 图（标签 0）
                p = tmp / f"bach_{i}.png"
                Image.new("RGB", (8, 8), (i * 30, 0, 0)).save(p)
                items.append((str(p), 0, f"b{i:03d}"))
            n_bach = len(items)
            by_label = {}
            for label in range(4):  # 每类 5 张合成 BRACS 图
                for i in range(5):
                    p = tmp / f"bracs_{label}_{i}.png"
                    Image.new("RGB", (8, 8), (0, label * 50, i * 40)).save(p)
                    items.append((str(p), label, str(1000 + label * 10 + i)))
                    by_label.setdefault(label, []).append(len(items) - 1)
            dataset = train.ManifestImageDataset(items, transforms.ToTensor())
            sampler = mix.MixedEpochSampler(n_bach, by_label, seed=1,
                                            bracs_per_class=2)
            loader = DataLoader(dataset, batch_size=4, sampler=sampler,
                                num_workers=0)
            for epoch in range(2):
                sampler.set_epoch(epoch)
                expected = sampler.sample(epoch)
                labels = []
                for _x, y in loader:
                    labels.extend(y.tolist())
                self.assertEqual(len(labels), 6 + 4 * 2)
                # BACH 6 张（标签 0）+ 每类 2 张：标签 0 共 6+2=8
                self.assertEqual(labels.count(0), 8)
                for label in (1, 2, 3):
                    self.assertEqual(labels.count(label), 2)
                self.assertEqual(len(expected), len(labels))


if __name__ == "__main__":
    unittest.main()

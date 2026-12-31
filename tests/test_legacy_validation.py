# -*- coding: utf-8 -*-
"""旧图块（split 布局）验证集固定预处理的针对性测试（方案任务3验收）。

验收：验证图片重复读取结果一致（不再共享训练随机增强），
训练集仍保持随机增强。
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def make_split_dir(root: Path):
    """2 类 × 2 来源 × 2 图块（bach 命名 {slide}_{x}_{y}.png）。"""
    rng = np.random.default_rng(5)
    for cls in ("0", "1"):
        folder = root / "train" / cls
        folder.mkdir(parents=True)
        for slide in range(2):
            for patch_idx in range(2):
                array = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
                Image.fromarray(array).save(
                    folder / f"s{cls}{slide}_{patch_idx}_0.png")


class LegacyValidationTests(unittest.TestCase):
    def _loaders(self, tmp):
        data = Path(tmp) / "data"
        make_split_dir(data)
        with patch("sys.argv", ["train.py", "--data-dir", str(data),
                                "--data-layout", "split", "--pid-scheme", "bach",
                                "--num-classes", "2",
                                "--input-size", "16", "--val-ratio", "0.5",
                                "--seed", "0", "--workers", "0", "--device", "cpu"]):
            args = train.parse_args()
        with patch("builtins.print"):
            return train.get_dataloaders(args)

    def test_validation_images_are_deterministic(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            _, val_loader, _ = self._loaders(tmp)
            dataset = val_loader.dataset
            self.assertGreater(len(dataset), 0)
            first = [dataset[i][0].clone() for i in range(len(dataset))]
            second = [dataset[i][0] for i in range(len(dataset))]
            for a, b in zip(first, second):
                self.assertTrue(torch.equal(a, b), "验证图片重复读取结果不一致")

    def test_training_images_still_randomized(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            train_loader, _, _ = self._loaders(tmp)
            dataset = train_loader.dataset.dataset  # Subset → 底层 ImageFolder
            indices = list(range(len(dataset)))
            a = [dataset[i][0] for i in indices]
            b = [dataset[i][0] for i in indices]
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(a, b)),
                            "训练集随机增强不应被关闭")


if __name__ == "__main__":
    unittest.main()

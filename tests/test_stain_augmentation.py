# -*- coding: utf-8 -*-
"""染色增强的针对性测试（方案任务6验收）。

验收：关闭增强和单位浓度倍率保持原像素；同随机状态可重复；
背景、空白/退化图、尺寸/范围/有限值正确；val/test 不调用增强。
全部合成图像，不触碰真实 BACH。
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train
from stain_augmentation import StainJitter
from stain_normalization import StainConfig
import experiment_contract as ec

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

_ANCHORS = np.array([[.65, .70, .29], [.07, .99, .11]])
_ANCHORS = _ANCHORS / np.linalg.norm(_ANCHORS, axis=1, keepdims=True)


def tissue_array(seed=0, size=64):
    """双染色合成组织图：浓度 Uniform(0.1,1.0)，上方 1/3 为纯白背景。"""
    rng = np.random.default_rng(seed)
    conc = rng.uniform(0.1, 1.0, (size, size, 2))
    od = conc @ _ANCHORS
    rgb = np.rint(255.0 * np.power(10.0, -od)).astype(np.uint8)
    rgb[: size // 3] = 255
    return rgb


class StainJitterUnitTests(unittest.TestCase):
    def setUp(self):
        self.img = tissue_array(0)

    def test_invalid_config_rejected(self):
        for kwargs in ({"prob": 1.5}, {"prob": -0.1},
                      {"h_lo": 1.2, "h_hi": 0.8}, {"e_lo": 0.0, "e_hi": 1.1},
                      {"h_lo": 0.9, "h_hi": 20.0}):
            with self.assertRaises(ValueError):
                StainJitter(**kwargs)

    def test_disabled_keeps_pixels_and_rng(self):
        jitter = StainJitter(prob=0.0)
        before = torch.get_rng_state()
        out = jitter(self.img)
        self.assertTrue(np.array_equal(out, self.img))
        self.assertTrue(torch.equal(before, torch.get_rng_state()),
                        "关闭增强不得消耗随机数")

    def test_unit_multipliers_are_identity(self):
        jitter = StainJitter(prob=1.0, h_lo=1.0, h_hi=1.0, e_lo=1.0, e_hi=1.0)
        out = jitter(self.img)
        self.assertEqual(jitter.stats["applied"], 1,
                        "合成组织图应能被估计，不得走回退")
        self.assertTrue(np.array_equal(out, self.img),
                        "单位浓度倍率必须逐像素还原原图")

    def test_pil_in_pil_out(self):
        jitter = StainJitter(prob=1.0, h_lo=1.0, h_hi=1.0, e_lo=1.0, e_hi=1.0)
        pil = Image.fromarray(self.img)
        out = jitter(pil)
        self.assertIsInstance(out, Image.Image)
        self.assertTrue(np.array_equal(np.asarray(out), self.img))

    def test_reproducible_with_same_rng_state(self):
        jitter = StainJitter(prob=1.0)
        torch.manual_seed(3)
        first = jitter(self.img)
        torch.manual_seed(3)
        second = jitter(self.img)
        self.assertTrue(np.array_equal(first, second))
        torch.manual_seed(4)
        other = jitter(self.img)
        self.assertFalse(np.array_equal(first, other),
                        "不同随机状态应产生不同增强结果")

    def test_output_shape_dtype_and_background(self):
        jitter = StainJitter(prob=1.0)
        out = jitter(self.img)
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.isfinite(out.astype(np.float64)).all())
        white = np.all(self.img >= StainConfig().white_threshold, axis=2)
        self.assertTrue(np.array_equal(out[white], self.img[white]),
                        "近白背景必须原样保留")

    def test_blank_image_falls_back_with_reason(self):
        jitter = StainJitter(prob=1.0)
        blank = np.full((32, 32, 3), 255, dtype=np.uint8)
        out = jitter(blank)
        self.assertTrue(np.array_equal(out, blank), "回退必须返回原图")
        self.assertEqual(jitter.stats["attempts"], 1)
        self.assertEqual(jitter.stats["applied"], 0)
        self.assertEqual(jitter.stats["fallback"], 1)
        self.assertIn("insufficient_tissue", jitter.stats["reasons"])

    def test_degenerate_gray_falls_back(self):
        jitter = StainJitter(prob=1.0)
        gray = np.full((32, 32, 3), 120, dtype=np.uint8)
        out = jitter(gray)
        self.assertTrue(np.array_equal(out, gray))
        self.assertEqual(jitter.stats["fallback"], 1)
        self.assertTrue(jitter.stats["reasons"])


class TrainPipelineIntegrationTests(unittest.TestCase):
    def _loaders(self, tmp, extra):
        data = Path(tmp) / "data"
        for cls in ("0", "1"):
            folder = data / "train" / cls
            folder.mkdir(parents=True)
            for slide in range(2):
                for patch_idx in range(2):
                    Image.fromarray(tissue_array(slide + int(cls))).save(
                        folder / f"s{cls}{slide}_{patch_idx}_0.png")
        with patch("sys.argv", ["train.py", "--data-dir", str(data),
                                "--data-layout", "split", "--pid-scheme", "bach",
                                "--num-classes", "2", "--input-size", "32",
                                "--val-ratio", "0.5", "--seed", "0",
                                "--workers", "0", "--device", "cpu", *extra]):
            args = train.parse_args()
        with patch("builtins.print"):
            loaders = train.get_dataloaders(args)
        return args, loaders

    def _val_deterministic(self, val_loader):
        dataset = val_loader.dataset
        first = [dataset[i][0].clone() for i in range(len(dataset))]
        second = [dataset[i][0] for i in range(len(dataset))]
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a, b),
                            "开启染色增强后验证图片仍必须逐次一致")

    def test_stain_jitter_only_in_train_pipeline(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            args, (train_loader, val_loader, _) = self._loaders(
                tmp, ["--stain-aug-prob", "0.5"])
            transforms = list(train_loader.dataset.dataset.transform.transforms)
            self.assertTrue(any(isinstance(t, StainJitter) for t in transforms),
                            "训练管线应包含 StainJitter")
            jitter = next(t for t in transforms if isinstance(t, StainJitter))
            self.assertEqual(jitter.prob, 0.5)
            self._val_deterministic(val_loader)
            eval_transforms = val_loader.dataset.dataset.transform.transforms
            self.assertFalse(any(isinstance(t, StainJitter) for t in eval_transforms),
                             "验证管线绝不能包含染色增强")

    def test_contract_records_stain_fields(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            args, _ = self._loaders(
                tmp, ["--stain-aug-prob", "0.5", "--stain-h-lo", "0.85",
                      "--stain-h-hi", "1.15"])
            contract = ec.training_contract(vars(args))
            self.assertEqual(contract["stain_aug_prob"], 0.5)
            self.assertEqual(contract["stain_h_lo"], 0.85)
            self.assertEqual(contract["stain_h_hi"], 1.15)
            self.assertEqual(contract["stain_e_lo"], 0.9)
            self.assertEqual(contract["stain_e_hi"], 1.1)

    def test_default_prob_zero_leaves_pipeline_untouched(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            args, (train_loader, _, _) = self._loaders(tmp, [])
            self.assertEqual(args.stain_aug_prob, 0.0)
            transforms = list(train_loader.dataset.dataset.transform.transforms)
            self.assertFalse(any(isinstance(t, StainJitter) for t in transforms),
                             "默认关闭时不得插入 StainJitter（旧基线行为不变）")


if __name__ == "__main__":
    unittest.main()

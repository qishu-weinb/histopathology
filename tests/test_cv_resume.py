# -*- coding: utf-8 -*-
"""交叉验证入口保护的针对性测试（方案任务3验收）。

验收：中断后只恢复未完成任务（已完成折跳过、缺记录的折单独重训）、
日志追加不覆盖、划分参数不一致的完成记录拒绝混用。
数据与模型均为合成（CPU 小图 + Tiny 模型），不触碰真实 BACH。
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import train_cv

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class TinyModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.vit = nn.Linear(3 * 16 * 16, 8)
        self.head = nn.Linear(8, num_classes)

    def forward(self, x):
        return self.head(self.vit(x.flatten(1)))


def make_data(root: Path):
    rng = np.random.default_rng(7)
    for cls in ("0", "1"):
        folder = root / "train" / cls
        folder.mkdir(parents=True)
        for slide in range(2):
            for patch_idx in range(2):
                array = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
                Image.fromarray(array).save(
                    folder / f"s{cls}{slide}_{patch_idx}_0.png")


class CvResumeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.base = Path(self._tmp.name)
        self.data = self.base / "data"
        make_data(self.data)
        self.ckpt = self.base / "ckpt"
        self.log = self.base / "cv.log"

    def tearDown(self):
        self._tmp.cleanup()

    def _argv(self, extra=()):
        return ["train_cv.py", "--data-dir", str(self.data),
                "--ckpt-dir", str(self.ckpt), "--log-file", str(self.log),
                "--pred-file", str(self.base / "pred.csv"),
                "--folds", "2", "--epochs", "1", "--input-size", "16",
                "--num-classes", "2", "--workers", "0", "--no-amp",
                "--mixup", "0", "--cutmix", "0", "--ema-decay", "0",
                "--class-weights", "none", "--batch-size", "4",
                "--pid-scheme", "bach", *extra]

    def _main(self, extra=()):
        with patch("sys.argv", self._argv(extra)), \
                patch.object(train_cv, "build_model",
                             side_effect=lambda args, device:
                             TinyModel(args.num_classes).to(device)), \
                patch("torch.cuda.is_available", return_value=False), \
                redirect_stdout(io.StringIO()):
            train_cv.main()

    def _marker(self, fold):
        return self.ckpt / f"fold{fold}" / "fold_metrics.json"

    def test_completed_folds_are_skipped_with_isolated_log(self):
        self._main()
        for fold in (0, 1):
            self.assertTrue(self._marker(fold).exists(), f"fold{fold} 缺完成记录")
            self.assertTrue((self.ckpt / f"fold{fold}" / "best.pt").exists())
        original = self.log.read_bytes()

        def fail_run_fold(*a, **k):
            raise AssertionError("已完成的折不得重训")

        with patch.object(train_cv, "run_fold", side_effect=fail_run_fold):
            self._main()
        # 每次启动独立日志：原文件原样保留，新启动写 attempt 文件。
        self.assertEqual(self.log.read_bytes(), original, "历史日志不得被追加或覆盖")
        attempt = self.base / "cv_attempt002.log"
        self.assertTrue(attempt.exists(), "第二次启动必须另起日志文件")
        text = attempt.read_text(encoding="utf-8")
        self.assertIn("日志隔离", text)
        self.assertIn("已完成，跳过", text)

    def test_interrupted_fold_is_refused(self):
        # 方案任务2：中断折不能接续训练——同目录静默重训会产生与日志
        # 对不上的折结果，必须拒绝并提示换新 --ckpt-dir。
        self._main()
        self._marker(1).unlink()

        def fail_run_fold(*a, **k):
            raise AssertionError("被拒绝的运行不得进入 run_fold")

        with patch.object(train_cv, "run_fold", side_effect=fail_run_fold):
            with self.assertRaisesRegex(ValueError, "折内续训"):
                self._main()
        self.assertTrue((self.ckpt / "fold1" / "best.pt").exists(),
                        "拒绝时中断残留的旧 best 必须原样保留")

    def test_marker_with_different_split_params_is_refused(self):
        self._main()
        marker = json.loads(self._marker(0).read_text(encoding="utf-8"))
        self.assertEqual(marker["recipe"]["epochs"], 1)
        with self.assertRaisesRegex(ValueError, "不一致"):
            self._main(["--epochs", "2"])

    def test_changed_lr_refuses_old_fold_markers(self):
        # 旧版只查 seed/folds/epochs/pid_scheme/input_size：改学习率仍会
        # 引用旧折结果。完整配方绑定后必须拒绝。
        self._main()
        with self.assertRaisesRegex(ValueError, "lr"):
            self._main(["--lr", "1e-3"])

    def test_legacy_marker_without_recipe_is_refused(self):
        self._main()
        path = self._marker(0)
        old = json.loads(path.read_text(encoding="utf-8"))
        legacy = {"fold": 0, "seed": old["recipe"]["seed"], "folds": 2,
                  "epochs": 1, "pid_scheme": "bach", "input_size": 16,
                  "best_file": "best.pt",
                  "val_index_sha256": old["val_index_sha256"],
                  "metrics": old["metrics"]}
        path.write_text(json.dumps(legacy), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "旧版记录"):
            self._main()

    def test_missing_best_file_of_completed_fold_is_refused(self):
        self._main()
        (self.ckpt / "fold0" / "best.pt").unlink()
        with self.assertRaisesRegex(ValueError, "文件缺失"):
            self._main()

    def test_holdout_source_overlap_is_refused(self):
        # val/ 与 train 共享同类相同来源 id：hold-out 集成指标不可信，训练前拒绝。
        val0 = self.data / "val" / "0"
        val0.mkdir(parents=True)
        array = np.random.default_rng(3).integers(
            0, 256, (24, 24, 3), dtype=np.uint8)
        Image.fromarray(array).save(val0 / "s00_9_9.png")
        with self.assertRaisesRegex(ValueError, "数据泄漏"):
            self._main()

    def test_changed_data_split_identity_is_refused(self):
        # 参数不变但训练数据新增图片：折划分身份变化，旧完成记录禁止混用。
        self._main()
        folder = self.data / "train" / "1"
        array = np.random.default_rng(4).integers(
            0, 256, (24, 24, 3), dtype=np.uint8)
        # 新增图块挂在类1已有来源 s11 下，避免触发来源分组校验。
        Image.fromarray(array).save(folder / "s11_9_0.png")
        with self.assertRaisesRegex(ValueError, "折划分身份"):
            self._main()


if __name__ == "__main__":
    unittest.main()

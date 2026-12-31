# -*- coding: utf-8 -*-
"""GPU 恢复训练随机状态的针对性测试（方案任务1验收）。

复现过的缺陷（2026-10-30 检查）：
- load_checkpoint 用 torch.load(map_location=device)，会把保存时属于 CPU 的
  rng_state ByteTensor 一起搬上显存；torch.set_rng_state 只接受 CPU ByteTensor，
  workers=0 恢复时直接报 TypeError。
- 旧代码 workers>0 时整段跳过恢复，主进程随机状态（模型初始化、dropout、
  mixup 等非增强类随机性）悄悄丢回 seed 级别。
修复：restore_rng_state 统一把张量转回 CPU uint8；run_training 无论 workers
都恢复主进程状态，workers>0 仅说明子进程增强不保证逐位一致。
"""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import train
from tests.test_resume_contract import ResumeContractTests, _stored_args

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

_HAS_CUDA = torch.cuda.is_available()


def _save_last_and_load(path, stored_args, map_location):
    model = torch.nn.Linear(2, 4)
    train.save_checkpoint(path, model, torch.optim.AdamW(model.parameters()),
                          None, 0, 0.5, Namespace(**stored_args))
    return torch.load(path, map_location=map_location, weights_only=False)


class RngRoundTripTests(unittest.TestCase):
    """capture → save → load → restore 的往返：恢复后随机流必须与连续运行一致。"""

    def _roundtrip(self, map_location):
        torch.manual_seed(123)
        _ = torch.rand(2)  # 先消耗一段，让状态非初始
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _save_last_and_load(Path(tmp) / "last.pt", _stored_args(),
                                       map_location)
        # 断点捕获的是保存时刻的状态：此后连续运行的序列，必须与
        # 恢复后重放的序列一致。
        reference = torch.rand(4)
        train.restore_rng_state(ckpt["rng_state"])
        self.assertTrue(torch.allclose(reference, torch.rand(4)),
                        "恢复后随机流与连续运行不一致")

    def test_cpu_roundtrip(self):
        self._roundtrip("cpu")


@unittest.skipUnless(_HAS_CUDA, "需要 CUDA 才能复现 rng_state 被搬上显存的缺陷")
class CudaRngRestoreTests(unittest.TestCase):
    def test_save_load_restore_on_cuda(self):
        torch.manual_seed(321)
        _ = torch.rand(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            # 断点里的 rng 状态保存时始终在 CPU
            probe = _save_last_and_load(path, _stored_args(), "cpu")
            self.assertEqual(probe["rng_state"]["torch_cpu"].device.type, "cpu")
            # 训练加载路径：map_location=cuda 把张量搬上显存（缺陷触发点）
            ckpt = torch.load(path, map_location="cuda", weights_only=False)
            self.assertEqual(ckpt["rng_state"]["torch_cpu"].device.type, "cuda")
            reference = torch.rand(4)
            train.restore_rng_state(ckpt["rng_state"])  # 修复前此处报 TypeError
        self.assertTrue(torch.allclose(reference, torch.rand(4)))


class ResumeMainProcessRngTests(unittest.TestCase):
    """run_training 续训：无论 workers 都必须恢复主进程随机状态。

    复用 test_resume_contract 的 mock 编排脚手架（组合而非继承，
    避免把父类 6 个用例重复跑一遍）。"""

    _h = ResumeContractTests("test_resume_none_with_existing_artifacts_is_refused")

    def _resume_with_workers(self, workers):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            folder = Path(tmp)
            stored = _stored_args()
            stored.pop("workers")  # 模拟旧实验：断点未记录 workers，legacy 比对跳过
            self._h._save_full_last(folder, stored, epoch=3)
            ckpt = torch.load(folder / "last.pt", weights_only=False)
            saved_cpu_state = ckpt["rng_state"]["torch_cpu"].clone()
            with patch("sys.argv", self._h._argv(tmp, folder, [
                    "--resume", str(folder / "last.pt"),
                    "--workers", str(workers)])):
                args = train.parse_args()
                self._h._run(args)
            log = (folder / "train.log").read_text(encoding="utf-8")
            current = torch.get_rng_state()
        self.assertTrue(torch.equal(current, saved_cpu_state),
                        f"workers={workers} 续训后主进程随机状态未恢复")
        self.assertIn("主进程随机状态已恢复", log)
        return log

    def test_workers_zero_restores(self):
        self._resume_with_workers(0)

    def test_workers_positive_restores_main_process(self):
        # 旧代码此路径整段跳过恢复；修复后主进程状态必须一致。
        log = self._resume_with_workers(2)
        self.assertIn("不能保证逐位一致", log)


if __name__ == "__main__":
    unittest.main()

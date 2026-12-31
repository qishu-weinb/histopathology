# -*- coding: utf-8 -*-
"""--init-from 迁移初始化的针对性测试（CPU、mock 编排，不触碰真实数据）。

覆盖三条约定：
1. 权重被替换且优化器/轮数全新开始（不继承源 checkpoint 的 epoch/best_metric）；
2. 结构不符时 strict 加载直接报错；
3. 断点恢复（restoring）时 --init-from 被忽略，续训状态优先。
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def _make_init_file(path, in_features=2, marker=7.0, epoch=7, best_metric=0.99):
    """用小型 Linear 造一个 full=False 的权重文件，模拟 028 best.pt。"""
    src = torch.nn.Linear(in_features, 4)
    with torch.no_grad():
        src.weight.zero_()
        src.weight[0][0] = marker
    from argparse import Namespace
    train.save_checkpoint(path, src, None, None, epoch, best_metric,
                          Namespace(data_layout='bracs'), full=False)
    return marker


class InitFromTests(unittest.TestCase):
    def _argv(self, tmp, folder, extra):
        return ['train.py', '--data-layout', 'bracs', '--num-classes', '4',
                '--device', 'cpu', '--epochs', '1', '--workers', '0', '--no-pretrained',
                '--no-amp', '--class-weights', 'none', '--ema-decay', '0',
                '--ckpt-dir', tmp, '--log-file', str(folder / 'train.log'),
                '--metrics-file', str(folder / 'metrics.csv'),
                '--pred-file', str(folder / 'pred.csv')] + extra

    def _fake_data(self, options):
        options.val_pids = options.test_pids = ['mixed_wsi'] * 4
        options.class_names = {i: str(i) for i in range(4)}
        options.bach_split = {'layout': 'bracs', 'synthetic': True}
        return [0], [0], [0]

    def _fake_evaluate(self, *_):
        labels = np.arange(4)
        probs = np.eye(4) * .8 + .05
        return dict(train.compute_metrics(labels, probs), loss=.1), labels, probs

    def _fake_epoch(self, model, loader, criterion, optimizer, *rest):
        optimizer.step()  # 无梯度 → 权重不变
        return .1, .75, .01

    def test_weights_replaced_with_fresh_optimizer_and_epoch(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            init_path = folder / 'init.pt'
            marker = _make_init_file(init_path, marker=7.0, epoch=7, best_metric=0.99)
            with patch('sys.argv', self._argv(tmp, folder, ['--init-from', str(init_path)])):
                args = train.parse_args()
            model = torch.nn.Linear(2, 4)
            model.vit = None
            with torch.no_grad():
                model.weight.zero_()
            with patch.object(train, 'get_dataloaders', side_effect=self._fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 patch.object(train, 'train_one_epoch', side_effect=self._fake_epoch), \
                 patch.object(train, 'evaluate', side_effect=self._fake_evaluate), \
                 patch.object(train, 'predict_tta',
                               return_value=(np.arange(4), np.eye(4) * .8 + .05)), \
                 redirect_stdout(io.StringIO()):
                train.run_training(args)
            last = torch.load(folder / 'last.pt', weights_only=False)
            # ① 权重来自 init 文件而非随机初始化
            self.assertEqual(last['model']['weight'][0][0].item(), marker)
            self.assertEqual(last['model']['weight'][1][1].item(), 0.0)
            # ② 轮数全新开始（不继承源 epoch=7）
            self.assertEqual(last['epoch'], 0)
            # ③ 源 best_metric 不污染选模（本测试 val AUC=1.0 必然刷新）
            self.assertGreater(last['best_metric'], 0.99 - 1e-9)
            self.assertEqual(last['best_metric'], 1.0)
            # ④ sha256 记入 ckpt args
            self.assertEqual(last['args']['init_from_sha256'],
                             train.file_sha256(str(init_path)))
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('迁移初始化', log)
            self.assertIn('源 epoch=7', log)

    def test_structure_mismatch_raises_strict_error(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            init_path = folder / 'init.pt'
            _make_init_file(init_path, in_features=3)  # Linear(3,4) 与模型 Linear(2,4) 不符
            with patch('sys.argv', self._argv(tmp, folder, ['--init-from', str(init_path)])):
                args = train.parse_args()
            model = torch.nn.Linear(2, 4)
            model.vit = None
            with patch.object(train, 'get_dataloaders', side_effect=self._fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
                    train.run_training(args)

    def test_ignored_when_restoring(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            # 预置完整 last.pt（epoch=2，marker=5.0），模拟已有续训状态
            from argparse import Namespace
            prev = torch.nn.Linear(2, 4)
            with torch.no_grad():
                prev.weight.zero_()
                prev.weight[0][0] = 5.0
            prev_args = Namespace(data_layout='bracs', resize_mode='stretch',
                                  bach_split={'layout': 'bracs', 'synthetic': True},
                                  seed=0,
                                  # 该断点当初就是迁移初始化训练出来的：
                                  # 续训必须保留源权重摘要，不能被本次 CLI 的 --init-from 覆盖或清空。
                                  init_from_sha256='prev-source-sha256')
            prev_optimizer = torch.optim.AdamW(prev.parameters(), lr=1e-4)
            prev_scheduler = torch.optim.lr_scheduler.LambdaLR(prev_optimizer, lambda e: 1.0)
            train.save_checkpoint(folder / 'last.pt', prev,
                                  prev_optimizer, prev_scheduler, 2, 0.5, prev_args)
            init_path = folder / 'init.pt'
            _make_init_file(init_path, marker=7.0)
            with patch('sys.argv', self._argv(tmp, folder, ['--init-from', str(init_path),
                                                            '--epochs', '4'])):
                args = train.parse_args()
            model = torch.nn.Linear(2, 4)
            model.vit = None
            with torch.no_grad():
                model.weight.zero_()
            with patch.object(train, 'get_dataloaders', side_effect=self._fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 patch.object(train, 'train_one_epoch', side_effect=self._fake_epoch), \
                 patch.object(train, 'evaluate', side_effect=self._fake_evaluate), \
                 patch.object(train, 'predict_tta',
                               return_value=(np.arange(4), np.eye(4) * .8 + .05)), \
                 redirect_stdout(io.StringIO()):
                train.run_training(args)
            last = torch.load(folder / 'last.pt', weights_only=False)
            # 续训权重来自 last.pt（5.0），不是 init 文件（7.0）
            self.assertEqual(last['model']['weight'][0][0].item(), 5.0)
            self.assertEqual(last['epoch'], 3)  # 从 epoch 2 恢复后继续
            # 续训保留断点里的源初始化摘要，不记录本次被忽略的 --init-from 文件。
            self.assertEqual(last['args']['init_from_sha256'], 'prev-source-sha256')
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('--init-from 被忽略', log)


if __name__ == '__main__':
    unittest.main()

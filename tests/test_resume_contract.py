# -*- coding: utf-8 -*-
"""续训加固的针对性测试（方案任务2验收，CPU、mock 编排，不触碰真实数据）。

验收条目（docs/superpowers/plans/2026-10-28-experiment-integrity-and-next-model.md）：
1. 不存在的 --resume 路径在数据加载/训练回调前失败；
2. best.pt（仅权重）不能冒充续训断点；
3. 完整 last.pt 恢复正确的下一轮与学习率日程位置；
4. 变更 min_lr / epochs 被拒绝（旧断点走 legacy args 重建，新断点走保存的合同）；
5. raw/EMA 选模口径不混用（EMA 状态缺失、多余或系数不同均报错）；
6. 续训保留断点里的源初始化摘要（见 test_init_from.py，此处不重复）。
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import experiment_contract as ec
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

SPLIT = {'layout': 'bracs', 'synthetic': True}


def _stored_args(**over):
    """与 CLI 默认值一致的完整配方（除 over 覆盖项），供合同比较。"""
    base = dict(data_layout='bracs', resize_mode='stretch', model_variant='fusion',
                num_classes=4, pretrained=False, input_size=128,
                batch_size=64, lr=1e-4, min_lr=1e-5, weight_decay=1e-4,
                epochs=50, warmup_epochs=3, vit_lr_scale=0.1,
                label_smoothing=0.1, mixup=0.2, cutmix=0.2,
                class_weights='none', ema_decay=0.0, seed=0,
                amp=False, workers=0,
                bach_split=SPLIT, init_from_sha256=None,
                selection_weight_source='raw',
                selection_policy=train.selection_policy('bracs'))
    base.update(over)
    return base


class ResumeContractTests(unittest.TestCase):
    def _argv(self, tmp, folder, extra):
        return ['train.py', '--data-layout', 'bracs', '--num-classes', '4',
                '--device', 'cpu', '--workers', '0', '--no-pretrained',
                '--no-amp', '--class-weights', 'none', '--ema-decay', '0',
                '--ckpt-dir', tmp, '--log-file', str(folder / 'train.log'),
                '--metrics-file', str(folder / 'metrics.csv'),
                '--pred-file', str(folder / 'pred.csv')] + extra

    def _fake_data(self, options):
        options.val_pids = options.test_pids = ['mixed_wsi'] * 4
        options.class_names = {i: str(i) for i in range(4)}
        options.bach_split = SPLIT
        return [0], [0], [0]

    def _fake_evaluate(self, *_):
        labels = np.arange(4)
        probs = np.eye(4) * .8 + .05
        return dict(train.compute_metrics(labels, probs), loss=.1), labels, probs

    def _run(self, args, epoch_spy=None, data_side_effect=None):
        model = torch.nn.Linear(2, 4)
        model.vit = None
        with patch.object(train, 'get_dataloaders',
                          side_effect=data_side_effect or self._fake_data), \
             patch.object(train, 'build_configured_model', return_value=model), \
             patch.object(train, 'train_one_epoch',
                          side_effect=epoch_spy or self._noop_epoch), \
             patch.object(train, 'evaluate', side_effect=self._fake_evaluate), \
             patch.object(train, 'predict_tta',
                          return_value=(np.arange(4), np.eye(4) * .8 + .05)), \
             redirect_stdout(io.StringIO()):
            train.run_training(args)

    @staticmethod
    def _noop_epoch(model, loader, criterion, optimizer, *rest):
        return .1, .75, .01

    def _save_full_last(self, folder, args_dict, epoch=3, with_ema=False,
                        with_contract=False, scheduler_steps=None, lr_lambda=None):
        from argparse import Namespace
        prev = torch.nn.Linear(2, 4)
        optimizer = torch.optim.AdamW(prev.parameters(), lr=args_dict.get('lr', 1e-4))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda or (lambda e: 1.0))
        for _ in range(scheduler_steps or 0):
            scheduler.step()
        ema = train.ModelEMA(prev, args_dict['ema_decay']) if with_ema else None
        stored = dict(args_dict)
        if with_contract:
            stored['recipe_contract_state'] = ec.training_contract(args_dict)
        train.save_checkpoint(folder / 'last.pt', prev, optimizer, scheduler,
                              epoch, 0.5, Namespace(**stored), ema=ema)
        return prev

    # ---- 验收 1：不存在的路径在数据加载前失败 ----
    def test_missing_resume_path_fails_before_data_loading(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            missing = str(folder / 'nope.pt')
            with patch('sys.argv', self._argv(tmp, folder, ['--resume', missing])):
                args = train.parse_args()
            with self.assertRaises(FileNotFoundError):
                self._run(args, data_side_effect=AssertionError('不得加载数据'))

    # ---- 验收 1 补充：resume none 但目录已有产物 → 拒绝静默重跑 ----
    def test_resume_none_with_existing_artifacts_is_refused(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            self._save_full_last(folder, _stored_args())
            with patch('sys.argv', self._argv(tmp, folder, ['--resume', 'none'])):
                args = train.parse_args()
            with self.assertRaisesRegex(ValueError, 'resume none'):
                self._run(args)

    # ---- 验收 2：best.pt（仅权重）不能续训 ----
    def test_best_only_checkpoint_cannot_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            from argparse import Namespace
            prev = torch.nn.Linear(2, 4)
            train.save_checkpoint(folder / 'best.pt', prev,
                                  torch.optim.AdamW(prev.parameters()), None,
                                  22, 0.8, Namespace(**_stored_args()), full=False)
            with patch('sys.argv', self._argv(tmp, folder,
                     ['--resume', str(folder / 'best.pt')])):
                args = train.parse_args()
            with self.assertRaisesRegex(ValueError, '完整 last.pt'):
                self._run(args)

    # ---- 验收 3：完整断点恢复下一轮与学习率日程位置 ----
    def test_resume_restores_next_epoch_and_schedule(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            # 模拟 0..3 轮已完成：epoch=3，scheduler 已 step 4 次（last_epoch=4），
            # 用与 run_training 相同的 warmup+余弦公式，使断点 optimizer 里的 lr
            # 就是第 4 轮该用的值（真实保存顺序：step 后才存 last.pt）。
            import math

            def lr_lambda(ep):
                if ep < 2:
                    return (ep + 1) / 2
                prog = (ep - 2) / (5 - 2)
                return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

            self._save_full_last(folder, _stored_args(epochs=5, warmup_epochs=2,
                                                      min_lr=1e-5),
                                 epoch=3, scheduler_steps=4, lr_lambda=lr_lambda)
            seen = []

            def spy(model, loader, criterion, optimizer, device, epoch, *rest):
                seen.append((epoch, optimizer.param_groups[0]['lr'],
                             optimizer.state_dict()['param_groups'][0]['initial_lr']))
                return .1, .75, .01

            with patch('sys.argv', self._argv(tmp, folder,
                     ['--epochs', '5', '--lr', '1e-4', '--min-lr', '1e-5',
                      '--warmup-epochs', '2'])):
                args = train.parse_args()
                # run_training 的 lr_lambda：warmup=2、epochs=5、floor=0.1。
                self._run(args, epoch_spy=spy)
            self.assertEqual([e for e, _, _ in seen], [4])
            # 日程位置必须与连续运行一致：ep4 → prog=(4-2)/(5-2)=2/3，
            # mult=0.1+0.9*0.5*(1+cos(2π/3))=0.325 → lr=3.25e-5。
            import math
            expected = 1e-4 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 2 / 3)))
            self.assertAlmostEqual(seen[0][1], expected, delta=1e-12)
            last = torch.load(folder / 'last.pt', weights_only=False)
            self.assertEqual(last['epoch'], 4)
            self.assertEqual(last['scheduler']['last_epoch'], 5)
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('从 epoch 4 继续', log)

    # ---- 验收 4a：旧断点（无合同）改 min_lr / epochs 被拒绝 ----
    def test_legacy_checkpoint_rejects_changed_min_lr_and_epochs(self):
        for over, pattern in ([dict(min_lr=2e-6), 'min_lr'],
                              [dict(epochs=60), 'epochs']):
            with self.subTest(**over), \
                    tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
                folder = Path(tmp)
                stored = _stored_args()
                self._save_full_last(folder, stored, epoch=3)
                cli = [f'--{k.replace("_", "-")}' for k in over]
                vals = ['2e-6' if 'min_lr' in over else '60']
                with patch('sys.argv', self._argv(tmp, folder,
                         ['--resume', str(folder / 'last.pt'), *cli, *vals])):
                    args = train.parse_args()
                with self.assertRaisesRegex(ValueError, pattern):
                    self._run(args)

    # ---- 验收 4b：新断点（带保存合同）同样拒绝 ----
    def test_stored_contract_rejects_changed_recipe(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            self._save_full_last(folder, _stored_args(), epoch=3, with_contract=True)
            with patch('sys.argv', self._argv(tmp, folder,
                     ['--resume', str(folder / 'last.pt'), '--min-lr', '2e-6'])):
                args = train.parse_args()
            with self.assertRaisesRegex(ValueError, 'min_lr'):
                self._run(args)

    # ---- 验收 5：EMA 口径不混用 ----
    def test_ema_states_are_not_mixed(self):
        cases = [
            # 断点含 EMA、当前关闭 → 明确拒绝
            (dict(with_ema=True, args_over={'ema_decay': 0.9}), ['--ema-decay', '0'],
             '断点含 EMA'),
            # 当前开启 EMA、断点无 EMA → 完整断点校验拒绝
            (dict(with_ema=False), ['--ema-decay', '0.9'], 'ema'),
            # 双方都开启但系数不同 → 拒绝静默改变平滑口径
            (dict(with_ema=True, args_over={'ema_decay': 0.9}), ['--ema-decay', '0.99'],
             'EMA 系数'),
        ]
        for setup, cli, pattern in cases:
            with self.subTest(pattern=pattern), \
                    tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
                folder = Path(tmp)
                stored = _stored_args(**setup.pop('args_over', {}))
                self._save_full_last(folder, stored, epoch=3, **setup)
                extra = ['--class-weights', 'none'] if '0.9' in cli else []
                with patch('sys.argv', self._argv(tmp, folder,
                         ['--resume', str(folder / 'last.pt'), *cli, *extra])):
                    args = train.parse_args()
                with self.assertRaisesRegex(ValueError, pattern):
                    self._run(args)


    # ---- v2：每次启动独立日志文件（032 多次启动追加同一日志的缺口） ----
    def test_second_launch_writes_new_log_and_resumes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            with patch('sys.argv', self._argv(tmp, folder, ['--epochs', '2'])):
                args = train.parse_args()
                self._run(args)  # 首次启动：从头训练，写 train.log
            first = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('从头开始训练', first)
            with patch('sys.argv', self._argv(tmp, folder, ['--epochs', '2'])):
                args = train.parse_args()
                self._run(args)  # 第二次启动：必须另起文件且续接 last.pt
            self.assertEqual((folder / 'train.log').read_text(encoding='utf-8'),
                             first, '历史日志不得被追加')
            attempt = folder / 'train_attempt002.log'
            self.assertTrue(attempt.exists())
            text = attempt.read_text(encoding='utf-8')
            self.assertIn('日志隔离', text)
            self.assertIn('从 epoch 2 继续', text)

    # ---- v2：旧 v1 保存合同缺 amp/workers 时从断点 stored args 回填 ----
    def _save_last_with_v1(self, folder, drop_amp_workers_in_args=False):
        """按真实 run_training 的方式用完整 CLI args 生成 v1 合同并保存断点。"""
        with patch('sys.argv', self._argv(str(folder), folder, [])):
            args = train.parse_args()
        # 与 run_training 一致：合同在设置选模口径字段之后生成
        args.selection_weight_source = 'raw'
        args.selection_policy = train.selection_policy(args.data_layout)
        args.bach_split = SPLIT  # 与真实流程一致：get_dataloaders 在合同生成前已挂上划分
        stored = dict(vars(args))
        v1 = ec.training_contract(stored)
        v1['contract_version'] = 1
        v1.pop('amp')
        v1.pop('workers')
        if drop_amp_workers_in_args:
            stored.pop('amp')
            stored.pop('workers')
        stored['recipe_contract_state'] = v1
        self._save_full_last(folder, stored, epoch=3)

    def test_v1_stored_contract_backfilled_on_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            self._save_last_with_v1(folder)
            with patch('sys.argv', self._argv(tmp, folder,
                     ['--resume', str(folder / 'last.pt')])):
                args = train.parse_args()
                self._run(args)  # 回填后不得误报违规
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('从 epoch 4 继续', log)

    def test_unrecorded_fields_not_guessed_on_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            self._save_last_with_v1(folder, drop_amp_workers_in_args=True)
            with patch('sys.argv', self._argv(tmp, folder,
                     ['--resume', str(folder / 'last.pt')])):
                args = train.parse_args()
            # 断点 args 也没记录 amp/workers → 保持缺失报违规，不猜默认值
            with self.assertRaisesRegex(ValueError, 'amp'):
                self._run(args)


if __name__ == '__main__':
    unittest.main()

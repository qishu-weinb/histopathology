"""Evaluation-unit regressions: synthetic CPU data only, no dataset experiments."""
from argparse import Namespace
from contextlib import redirect_stdout
import csv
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


class EvaluationUnitTests(unittest.TestCase):
    def test_mixed_source_labels_and_invalid_lengths_are_rejected(self):
        for labels in ([0, 0, 1], [0, 1, 2]):
            with self.assertRaisesRegex(ValueError, '多个类别'):
                train.slide_aggregate(['same'] * 3, labels, np.eye(3))
        for pids, labels, probs in [([], [], []), (['a'], [0, 1], [[1, 0]])]:
            with self.assertRaisesRegex(ValueError, '等长且非空'):
                train.slide_aggregate(pids, labels, probs)

    def test_homogeneous_patch_sources_keep_original_labels_and_mean(self):
        labels, probs = train.slide_aggregate(
            ['b001', 'b001', 'n001'], [0, 0, 1], [[.8, .2], [.6, .4], [.1, .9]])
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_allclose(probs, [[.7, .3], [.1, .9]])

    def test_bracs_uses_roi_metrics_even_when_wsi_has_multiple_classes(self):
        metrics = {'auc': .87}
        with patch.object(train, 'slide_aggregate', side_effect=AssertionError('no WSI labels')):
            self.assertIs(train.validation_selection(
                'bracs', metrics, ['wsi'] * 4, np.arange(4), np.eye(4)), metrics)

    def test_bach_image_metrics_equal_old_singleton_aggregation(self):
        labels = np.arange(4)
        probs = np.eye(4) * .8 + .05
        metrics = train.compute_metrics(labels, probs)
        pids = ['b001', 'is001', 'iv001', 'n001']
        old_y, old_p = train.slide_aggregate(pids, labels, probs)
        old = train.compute_metrics(old_y, old_p)
        for key in ('auc', 'acc', 'macro_f1'):
            self.assertEqual(train.validation_selection(
                'bach-whole', metrics, pids, labels, probs)[key], old[key])

    def test_historical_patch_selection_still_uses_sources(self):
        labels = [0, 0, 1, 1]
        probs = np.array([[.9, .1], [.7, .3], [.2, .8], [.4, .6]])
        result = train.validation_selection('split', {'auc': .123},
                                            ['b', 'b', 'n', 'n'], labels, probs)
        self.assertEqual(result['auc'], 1.)

    def test_bracs_csv_marks_roi_and_refuses_appending_to_legacy_schema(self):
        metrics = {'loss': .2, 'acc': .75, 'auc': .9, 'macro_f1': .7}
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            path = Path(tmp) / 'metrics.csv'
            args = Namespace(metrics_file=str(path), data_layout='bracs')
            train.write_metrics_row(args, 0, .1, .8, metrics, .001, None)
            with path.open(encoding='utf-8', newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['val_slide_auc'], '')
            self.assertEqual(row['evaluation_unit'], 'roi')
            self.assertEqual(row['val_auc'], '0.900000')
            path.write_text('epoch,val_auc,val_slide_auc\n0,.9,.8\n', encoding='utf-8')
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, '新的独立文件'):
                train.write_metrics_row(args, 1, .1, .8, metrics, .001, None)
            self.assertEqual(before, path.read_bytes())

    def test_checkpoint_policy_roundtrip_mismatch_and_legacy_guards(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            path = Path(tmp) / 'last.pt'
            model = torch.nn.Linear(2, 4)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
            args = Namespace(data_layout='bracs')
            train.save_checkpoint(path, model, optimizer, scheduler, 3, .9, args)
            payload = train.load_checkpoint(path, model, optimizer=optimizer, scheduler=scheduler)
            self.assertEqual(payload['selection_policy'], train.selection_policy('bracs'))
            with self.assertRaisesRegex(ValueError, '选模指标/评估单位不匹配'):
                train.load_checkpoint(path, model, optimizer=optimizer,
                                      expected_selection_policy=train.selection_policy('bach-whole'))
            payload.pop('selection_policy')
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, '旧 BRACS'):
                train.load_checkpoint(path, model, optimizer=optimizer)
            # Evaluation remains available without silently relabeling historical selection.
            self.assertNotIn('selection_policy', train.load_checkpoint(path, model))
            # Legacy BACH selection is numerically unchanged and can still restore state.
            payload['args']['data_layout'] = 'bach-whole'
            torch.save(payload, path)
            train.load_checkpoint(path, model, optimizer=optimizer,
                                  expected_selection_policy=train.selection_policy('bach-whole'))
            with self.assertRaisesRegex(ValueError, '旧 BRACS'):
                train.load_checkpoint(path, model, optimizer=optimizer,
                                      expected_selection_policy=train.selection_policy('bracs'))
            train.save_checkpoint(path, model, optimizer, None, 3, .9, args, full=False)
            with self.assertRaisesRegex(ValueError, '完整 last.pt'):
                train.load_checkpoint(path, model, optimizer=optimizer)

    def test_bracs_training_orchestration_selects_roi_and_reports_no_wsi_metric(self):
        # All data/model/epoch operations are synthetic; the real orchestration is exercised.
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            with patch('sys.argv', ['train.py', '--data-layout', 'bracs', '--num-classes', '4',
                       '--device', 'cpu', '--epochs', '2', '--workers', '0', '--no-pretrained',
                       '--no-amp', '--class-weights', 'none', '--ema-decay', '0',
                       '--ckpt-dir', tmp, '--log-file', str(folder / 'train.log'),
                       '--metrics-file', str(folder / 'metrics.csv'),
                       '--pred-file', str(folder / 'pred.csv')]):
                args = train.parse_args()
            model = torch.nn.Linear(2, 4)
            model.vit = None
            labels = np.arange(4)
            probs = np.eye(4) * .8 + .05
            low_probs = probs[[1, 0, 2, 3]]
            def fake_data(options):
                options.val_pids = options.test_pids = ['mixed_wsi'] * 4
                options.class_names = {i: str(i) for i in range(4)}
                options.bach_split = {'layout': 'bracs', 'synthetic': True}
                return [0], [0], [0]
            def fake_evaluate(*_):
                p = probs if fake_evaluate.calls == 0 else low_probs
                fake_evaluate.calls += 1
                return dict(train.compute_metrics(labels, p), loss=.1), labels, p
            fake_evaluate.calls = 0
            def fake_epoch(model, loader, criterion, optimizer, *rest):
                optimizer.step()
                return .1, .75, .01
            with patch.object(train, 'get_dataloaders', side_effect=fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 patch.object(train, 'train_one_epoch', side_effect=fake_epoch), \
                 patch.object(train, 'evaluate', side_effect=fake_evaluate), \
                 patch.object(train, 'predict_tta', return_value=(labels, probs)), \
                 patch.object(train, 'slide_aggregate', side_effect=AssertionError('must not aggregate WSI')), \
                 redirect_stdout(io.StringIO()):
                train.run_training(args)
            best = torch.load(folder / 'best.pt', weights_only=False)
            last = torch.load(folder / 'last.pt', weights_only=False)
            self.assertEqual(best['epoch'], 0)
            self.assertEqual(last['epoch'], 1)
            self.assertEqual(best['best_metric'], 1.)
            self.assertEqual(last['best_metric'], 1.)
            self.assertEqual(best['selection_policy']['evaluation_unit'], 'roi')
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('test ROI 区域级（正式口径）', log)
            self.assertNotIn('test 切片级', log)
            # Historical best remains evaluable, and its origin must be visible in the report.
            best.pop('selection_policy')
            torch.save(best, folder / 'best.pt')
            args.evaluate_only = True
            args.resume = 'none'
            with patch.object(train, 'get_dataloaders', side_effect=fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 patch.object(train, 'train_one_epoch', side_effect=AssertionError('evaluation only')), \
                 patch.object(train, 'predict_tta', return_value=(labels, probs)), \
                 patch.object(train, 'slide_aggregate', side_effect=AssertionError('must not aggregate WSI')), \
                 redirect_stdout(io.StringIO()):
                train.run_training(args)
            # 第二次启动（evaluate_only）按“每次独立日志”约定另写 attempt 文件。
            self.assertIn('[历史模型]',
                          (folder / 'train_attempt002.log').read_text(encoding='utf-8'))


    def test_bracs_dual_eval_selects_on_raw_and_logs_ema(self):
        # EMA 开启时每轮评估 raw 与 EMA 两套权重；选模、best.pt 与指标主列只用 raw。
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            folder = Path(tmp)
            with patch('sys.argv', ['train.py', '--data-layout', 'bracs', '--num-classes', '4',
                       '--device', 'cpu', '--epochs', '2', '--workers', '0', '--no-pretrained',
                       '--no-amp', '--class-weights', 'none', '--ema-decay', '0.9',
                       '--ckpt-dir', tmp, '--log-file', str(folder / 'train.log'),
                       '--metrics-file', str(folder / 'metrics.csv'),
                       '--pred-file', str(folder / 'pred.csv')]):
                args = train.parse_args()
            model = torch.nn.Linear(2, 4)
            model.vit = None
            with torch.no_grad():
                model.weight.zero_()
            labels = np.arange(4)
            high = np.eye(4) * .8 + .05
            low = high[[1, 0, 2, 3]]
            sequence = [low, high, high, low]  # e0: raw/ema；e1: raw/ema
            calls = []

            def fake_data(options):
                options.val_pids = options.test_pids = ['mixed_wsi'] * 4
                options.class_names = {i: str(i) for i in range(4)}
                options.bach_split = {'layout': 'bracs', 'synthetic': True}
                return [0], [0], [0]

            def fake_evaluate(*_):
                p = sequence[len(calls)]
                calls.append(p)
                return dict(train.compute_metrics(labels, p), loss=.1), labels, p

            def fake_epoch(m, loader, criterion, optimizer, *rest):
                with torch.no_grad():
                    m.weight[0][0] = len(calls) / 2.0  # raw 权重轮次标记
                optimizer.step()
                return .1, .75, .01

            with patch.object(train, 'get_dataloaders', side_effect=fake_data), \
                 patch.object(train, 'build_configured_model', return_value=model), \
                 patch.object(train, 'train_one_epoch', side_effect=fake_epoch), \
                 patch.object(train, 'evaluate', side_effect=fake_evaluate), \
                 patch.object(train, 'predict_tta', return_value=(labels, high)), \
                 patch.object(train, 'slide_aggregate', side_effect=AssertionError('must not aggregate WSI')), \
                 redirect_stdout(io.StringIO()):
                train.run_training(args)

            self.assertEqual(len(calls), 4)  # 每轮恰好 raw + EMA 各一次
            best = torch.load(folder / 'best.pt', weights_only=False)
            # epoch0 的 EMA AUC=1.0 不得参与选模；raw 在 epoch1 才达到 1.0。
            self.assertEqual(best['epoch'], 1)
            self.assertEqual(best['best_metric'], 1.)
            self.assertEqual(best['model']['weight'][0][0].item(), 1.)  # raw，非 EMA shadow
            with (folder / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn('val_auc_ema', rows[0])
            self.assertLess(float(rows[0]['val_auc']), float(rows[0]['val_auc_ema']))
            self.assertEqual(rows[0]['val_auc_ema'], rows[1]['val_auc'])
            log = (folder / 'train.log').read_text(encoding='utf-8')
            self.assertIn('[EMA 0.9]', log)
            self.assertIn('保存 best.pt（raw 权重', log)


if __name__ == '__main__':
    unittest.main()

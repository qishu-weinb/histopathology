"""Frozen-plan and validation selection checks; never launch real training."""
from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ablate_fusion_initialization as runner
import train
import torch
from model_factory import build_model, model_metadata
from experiment_io import file_sha256

ROOT = Path(__file__).resolve().parents[1]


class InitializationExperimentTests(unittest.TestCase):
    def baseline(self):
        return [{'variant': 'fusion', 'seed': seed, 'provenance': {'fake': str(seed)},
                 'validation': {'auc': .8, 'acc': .7, 'macro_f1': .7}} for seed in (0, 1, 2)]

    def test_six_jobs_are_isolated_validation_only_and_paired_except_se(self):
        jobs = runner.build_jobs(ROOT, ROOT/'checkpoints_initialization_test')
        self.assertEqual(len(jobs), 6)
        self.assertEqual(len({job['run_dir'] for job in jobs}), 6)
        for seed in (0, 1, 2):
            paired = []
            for job in [job for job in jobs if job['seed'] == seed]:
                args = job['train_args']
                self.assertNotIn('reuse_from', job)
                self.assertIn('--pretrained', args)
                self.assertIn('--validation-only', args)
                self.assertNotIn('--evaluate-only', args)
                for flag, expected in [('--resume', 'auto'), ('--epochs', '50'), ('--input-size', '256'), ('--batch-size', '16')]:
                    self.assertEqual(args[args.index(flag)+1], expected)
                for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
                    self.assertTrue(Path(args[args.index(flag)+1]).is_relative_to(Path(job['run_dir'])))
                normalized = [str(value).replace(job['variant'], 'VARIANT') for value in args]
                paired.append(normalized)
            self.assertEqual(paired[0], paired[1])

    def test_prepare_cannot_launch_and_rejects_changed_plan(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as folder:
            out = Path(folder)
            with patch.object(runner, 'load_reused_fusion', return_value=self.baseline()), \
                    patch.object(runner, 'validated_completed', return_value=None), \
                    patch.object(runner, 'launch_job') as launch, contextlib.redirect_stdout(io.StringIO()):
                report = runner.run_batch(Namespace(run=False), ROOT, out)
                launch.assert_not_called()
                self.assertEqual(len(report['missing']), 6)
                self.assertIsNone(report['selected_for_next_stage'])
                self.assertFalse((out/'validation_selection.json').exists())
                first = (out/'initialization_report.json').read_bytes()
                runner.run_batch(Namespace(run=False), ROOT, out)
                self.assertEqual(first, (out/'initialization_report.json').read_bytes())
                changed = json.loads((out/'plan.json').read_text())
                changed['recipe']['epochs'] = 1
                (out/'plan.json').write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    runner.run_batch(Namespace(run=False), ROOT, out)

    def test_selection_requires_all_seeds_and_ignores_test_scores(self):
        results = self.baseline()
        for variant, aucs in [('fusion_fixed', [.81]*3), ('fusion_se_identity', [.99, .6, .6])]:
            for seed, auc in enumerate(aucs):
                results.append({'variant': variant, 'seed': seed,
                                'validation': {'auc': auc, 'acc': .7, 'macro_f1': .7},
                                'test': {'auc': 1 if variant == 'fusion_se_identity' else 0}})
        report = runner.summarize_results(results)
        self.assertEqual(report['selected_for_next_stage'], 'fusion_fixed')
        self.assertFalse(report['test_evaluated'])
        self.assertEqual(len(report['se_identity_minus_fixed_paired']), 3)
        self.assertIsNone(runner.summarize_results(results[:-1])['selected_for_next_stage'])
        with self.assertRaises(ValueError):
            runner.summarize_results(results+[results[-1]])

    def test_invalid_new_model_options_fail_before_data_or_logs(self):
        for variant in runner.INITIALIZATION_VARIANTS:
            for extra in (['--no-pretrained'], ['--data-layout', 'split']):
                with patch('sys.argv', ['train.py', '--model-variant', variant, '--data-layout', 'bach-whole', *extra]):
                    args = train.parse_args()
                with patch.object(train, 'Logger') as logger, patch.object(train, 'get_dataloaders') as data:
                    with self.assertRaises(ValueError):
                        train.run_training(args)
                    logger.assert_not_called()
                    data.assert_not_called()

    def test_completed_artifacts_reject_changed_architecture_and_resume_state(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            variant = 'fusion_fixed'
            reference = {'val': [{'source_id': f'v{i}', 'label': i} for i in range(4)]}
            model = build_model(num_classes=4, pretrained=False, model_variant=variant)
            optimizer = torch.optim.AdamW(model.parameters())
            options = Namespace(**runner.RECIPE, model_variant=variant, seed=0,
                                bach_split=reference, pretrained=True, amp=True)
            train.save_checkpoint(folder/'best.pt', model, optimizer, None, 3, 1., options, full=False)
            train.save_checkpoint(folder/'last.pt', model, optimizer, None, 49, 1., options)
            with (folder/'val.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['pid', 'true', 'pred', 'p_0', 'p_1', 'p_2', 'p_3'])
                for i in range(4):
                    writer.writerow([f'v{i}', i, i, *[.85 if c == i else .05 for c in range(4)]])
            (folder/'metrics.csv').write_text('epoch\n'+'\n'.join(map(str, range(50)))+'\n')
            summary = {**model_metadata(model), 'training_seed': 0, 'epochs_completed': 50,
                       'selected_epoch': 3, 'split_sha256': 'synthetic', 'test_evaluated': False,
                       'checkpoint_sha256': file_sha256(folder/'best.pt'),
                       'code_sha256': train.training_code_hashes(), 'predictions': str(folder/'val.csv'),
                       'validation': {'auc': 1., 'acc': 1., 'macro_f1': 1.}}
            (folder/'validation_summary.json').write_text(json.dumps(summary))
            job = {'variant': variant, 'seed': 0, 'run_dir': str(folder)}
            result = runner.validated_completed(job, reference, 'synthetic')
            self.assertEqual(result['audit']['recall'], [1., 1., 1., 1.])
            saved = torch.load(folder/'last.pt', map_location='cpu', weights_only=False)
            for field, value in [('effective_config', {}), ('code_sha256', {}), ('seed', 1)]:
                bad = {**saved, 'args': {**saved['args'], field: value}}
                torch.save(bad, folder/'last.pt')
                with self.assertRaises(ValueError):
                    runner.validated_completed(job, reference, 'synthetic')
            torch.save({**saved, 'optimizer': None}, folder/'last.pt')
            with self.assertRaises(ValueError):
                runner.validated_completed(job, reference, 'synthetic')


if __name__ == '__main__':
    unittest.main()

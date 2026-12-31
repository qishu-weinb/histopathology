"""CPU-only checks with synthetic tensors; these do not run a dataset experiment."""

import importlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from model import SqueezeNetSEMautoMobileViT
from train import (get_dataloaders, load_checkpoint, parse_args, save_checkpoint,
                   save_validation_summary)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'checkpoints_bach_whole_256_patient602020/split.json'
torch.set_num_threads(2)


class AblationTests(unittest.TestCase):
    def model(self, variant, seed=7):
        torch.manual_seed(seed)
        try:
            return SqueezeNetSEMautoMobileViT(
                num_classes=4, pretrained=False, model_variant=variant)
        except TypeError as exc:
            self.fail(f'model variants are not supported: {exc}')

    def runner(self):
        try:
            return importlib.import_module('ablate_bach_whole')
        except ModuleNotFoundError as exc:
            self.fail(f'ablation runner is missing: {exc}')

    def test_single_branch_models_exclude_unused_parameters_and_classify(self):
        for variant, excluded in [('cnn', 'vit'), ('vit', 'cnn')]:
            with self.subTest(variant=variant):
                model = self.model(variant).eval()
                self.assertFalse(any(name.startswith(excluded + '.')
                                     for name, _ in model.named_parameters()))
                with torch.no_grad():
                    logits = model(torch.ones(2, 3, 64, 64))
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertTrue(torch.isfinite(logits).all())

    def test_neutral_gate_preserves_baseline_output_and_random_stream(self):
        baseline = self.model('fusion').eval()
        baseline_rng = torch.get_rng_state().clone()
        gated = self.model('gated').eval()
        self.assertTrue(torch.equal(baseline_rng, torch.get_rng_state()))
        image = torch.linspace(-1, 1, 3 * 64 * 64).reshape(1, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(baseline(image), gated(image), rtol=0, atol=0)

    def test_gated_classifier_trains_gate_and_both_backbones(self):
        model = self.model('gated').train()
        logits = model(torch.randn(2, 3, 64, 64))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        for prefix in ('branch_gate.', 'cnn.', 'vit.'):
            gradients = [p.grad.abs().sum().item() for name, p in model.named_parameters()
                         if name.startswith(prefix) and p.grad is not None]
            self.assertGreater(sum(gradients), 0, prefix)

    def test_gate_can_learn_different_weights_for_different_images(self):
        gate = self.model('gated').branch_gate
        cnn = torch.stack([torch.zeros(512, 2, 2), torch.ones(512, 2, 2)])
        vit = torch.zeros(2, 320, 2, 2)
        optimizer = torch.optim.SGD(gate.parameters(), lr=0.1)
        for _ in range(12):
            optimizer.zero_grad()
            loss = torch.nn.functional.nll_loss(gate(cnn, vit).log(), torch.tensor([0, 1]))
            loss.backward()
            optimizer.step()
        weights = gate(cnn, vit).detach()
        self.assertGreater(float(weights[0, 0] - weights[1, 0]), 0.01)

    def test_default_fusion_preserves_original_010_network(self):
        source = subprocess.check_output(['git', 'show',
            'ca7c8b920bd9ba2bd412de2440823a4b0cf1f659:model.py'], cwd=ROOT, text=True, encoding='utf-8')
        namespace = {'__name__': 'original_model_for_compatibility_check'}
        exec(compile(source, 'original_model.py', 'exec'), namespace)
        torch.manual_seed(7)
        original = namespace['SqueezeNetSEMautoMobileViT'](num_classes=4, pretrained=False).eval()
        current = self.model('fusion').eval()
        self.assertEqual(set(original.state_dict()), set(current.state_dict()))
        image = torch.ones(1, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(original(image), current(image), rtol=0, atol=0)

    def test_training_seed_changes_do_not_change_frozen_split(self):
        reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            for seed in (0, 17):
                argv = ['train.py', '--data-layout', 'bach-whole',
                        '--data-dir', str(ROOT / 'ICIAR2018_BACH_Challenge'),
                        '--num-classes', '4', '--input-size', '256',
                        '--patient-map', str(ROOT / 'data_metadata/bach_microscopy_patients.json'),
                        '--unknown-patient-policy', 'singleton',
                        '--val-ratio', '0.2', '--test-ratio', '0.2',
                        '--split-seed', '0', '--seed', str(seed),
                        '--split-reference', str(REFERENCE), '--workers', '0',
                        '--ckpt-dir', str(Path(folder) / str(seed))]
                with patch('sys.argv', argv):
                    try:
                        args = parse_args()
                    except SystemExit as exc:
                        self.fail(f'fixed split arguments are not supported: {exc}')
                train, val, test = get_dataloaders(args)
                actual = json.loads(Path(args.split_file).read_text(encoding='utf-8'))
                self.assertEqual(actual, reference)
                self.assertEqual([len(x.dataset) for x in (train, val, test)], [240, 80, 80])

    def test_checkpoint_refuses_a_different_training_seed(self):
        model = self.model('cnn')
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            checkpoint = Path(folder) / 'last.pt'
            from argparse import Namespace
            args = Namespace(model_variant='cnn', seed=0)
            optimizer = torch.optim.AdamW(model.parameters())
            save_checkpoint(checkpoint, model, optimizer, None, 3, 0.8, args)
            with self.assertRaisesRegex(ValueError, 'seed|种子'):
                load_checkpoint(checkpoint, model, expected_seed=1)

    def test_validation_summary_reports_actual_completion_and_preserves_prior_results(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            (Path(folder) / 'best.pt').write_bytes(b'checkpoint')
            args = Namespace(model_variant='gated', seed=2, epochs=50,
                             split_file=str(REFERENCE), ckpt_dir=folder,
                             pred_file=str(Path(folder) / 'val.csv'))
            first = Path(save_validation_summary(args, 2, {'auc': 0.7}, 5))
            original = first.read_bytes()
            second = Path(save_validation_summary(args, 3, {'auc': 0.8}, 6))
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            summary = json.loads(first.read_text(encoding='utf-8'))
            self.assertEqual(summary['epochs_completed'], 5)
            self.assertFalse(summary['test_evaluated'])

    def test_final_test_reuse_rejects_a_different_model_identity(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            path = Path(folder)
            (path / 'best.pt').write_bytes(b'checkpoint')
            summary = {'model_variant': 'cnn', 'training_seed': 0, 'selected_epoch': 7,
                       'split_sha256': 'frozen-split',
                       'checkpoint_sha256': hashlib.sha256(b'checkpoint').hexdigest(),
                       'test_count': 80, 'test': {'acc': 0.7}}
            (path / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            job = {'variant': 'gated', 'seed': 0, 'run_dir': folder}
            with self.assertRaises(ValueError):
                runner.final_test_result(job, 'frozen-split', 7)

    def test_plan_has_twelve_isolated_validation_only_runs(self):
        runner = self.runner()
        jobs = runner.build_jobs(ROOT, ROOT / 'checkpoints_ablation_test')
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job['run_dir'] for job in jobs}), 12)
        for job in jobs:
            args = job['train_args']
            self.assertIn('--validation-only', args)
            self.assertEqual(args[args.index('--split-seed') + 1], '0')
            self.assertEqual(args[args.index('--resume') + 1], 'auto')

    def test_winner_uses_all_seeds_and_never_test_scores(self):
        runner = self.runner()
        results = []
        for variant, aucs in [('fusion', [0.8, 0.8, 0.8]),
                              ('gated', [0.99, 0.6, 0.6])]:
            for seed, auc in enumerate(aucs):
                results.append({'variant': variant, 'seed': seed,
                                'validation': {'auc': auc, 'acc': 0.7, 'macro_f1': 0.7},
                                'test': {'auc': 1.0 if variant == 'gated' else 0.0}})
        report = runner.summarize_results(results, ['fusion', 'gated'], [0, 1, 2])
        self.assertEqual(report['selected_variant'], 'fusion')
        incomplete = runner.summarize_results(results[:-1], ['fusion', 'gated'], [0, 1, 2])
        self.assertIsNone(incomplete['selected_variant'])

    def test_failed_json_publish_does_not_leave_a_completion_marker(self):
        try:
            from experiment_io import write_new_json
        except ImportError as exc:
            self.fail(f'atomic result publishing is missing: {exc}')
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            path = Path(folder) / 'summary.json'
            with self.assertRaises(TypeError):
                write_new_json(path, {'bad': object()})
            self.assertFalse(path.exists())
            write_new_json(path, {'complete': True})
            self.assertEqual(json.loads(path.read_text()), {'complete': True})

    def test_experiment_lock_excludes_another_process_and_releases_after_exit(self):
        try:
            from experiment_io import exclusive_lock
        except ImportError as exc:
            self.fail(f'exclusive experiment ownership is missing: {exc}')
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            lock = Path(folder) / 'experiment.lock'
            code = ('import sys; from experiment_io import exclusive_lock; '
                    'lock=exclusive_lock(sys.argv[1]); lock.__enter__(); '
                    'print("locked", flush=True); sys.stdin.readline(); lock.__exit__(None,None,None)')
            child = subprocess.Popen([sys.executable, '-c', code, str(lock)], cwd=ROOT,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), 'locked')
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(lock):
                        self.fail('another process acquired an occupied experiment')
            finally:
                child.terminate()
                child.communicate(timeout=10)
            with exclusive_lock(lock):
                pass

    def test_failed_checkpoint_publish_preserves_the_last_good_checkpoint(self):
        from experiment_io import atomic_write
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            path = Path(folder) / 'last.pt'
            path.write_bytes(b'last completed epoch')

            def interrupted_write(temporary):
                temporary.write_bytes(b'incomplete next epoch')
                raise RuntimeError('simulated interruption')

            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                atomic_write(path, interrupted_write, replace=True)
            self.assertEqual(path.read_bytes(), b'last completed epoch')


if __name__ == '__main__':
    unittest.main()

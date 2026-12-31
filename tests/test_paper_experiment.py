"""Synthetic experiment artifacts; no image inference or training subprocesses."""
from argparse import Namespace
import csv
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from experiment_io import file_sha256, exclusive_lock

ROOT = Path(__file__).resolve().parents[1]


class PaperExperimentTests(unittest.TestCase):
    def runner(self):
        return importlib.import_module('ablate_paper_fusion')

    def test_plan_six_isolated_validation_only_jobs(self):
        runner = self.runner()
        jobs = runner.build_jobs(ROOT, ROOT / 'checkpoints_paper_test')
        self.assertEqual({(j['variant'], j['seed']) for j in jobs},
                         {(v, s) for v in ('paper_avg', 'paper_aag') for s in (0, 1, 2)})
        self.assertEqual(len({j['run_dir'] for j in jobs}), 6)
        for job in jobs:
            args = job['train_args']
            self.assertIn('--validation-only', args)
            self.assertIn('--no-pretrained', args)
            for flag, value in [('--resume', 'auto'), ('--fusion-dim', '256'),
                                ('--dropout', '0.3'), ('--split-seed', '0')]:
                self.assertEqual(args[args.index(flag) + 1], value)

    def test_selection_requires_all_runs_and_ignores_test(self):
        runner = self.runner()
        rows = [{'variant': v, 'seed': s, 'validation': {'auc': auc, 'acc': .7, 'macro_f1': .6},
                 'test': {'auc': 1 if v == 'paper_aag' else 0}}
                for v, auc in [('fusion', .9), ('paper_avg', .8), ('paper_aag', .85)]
                for s in range(3)]
        self.assertEqual(runner.summarize_results(rows)['selected_variant'], 'fusion')
        self.assertIsNone(runner.summarize_results(rows[:-1])['selected_variant'])
        with self.assertRaises(ValueError):
            runner.summarize_results(rows + [rows[0]])
        for row in rows:
            row['validation']['auc'] = .9
        self.assertEqual(runner.summarize_results(rows)['selected_variant'], 'fusion')

    def fixtures(self, root):
        runner = self.runner()
        reference = {'val': [{'source_id': f'v{i}', 'label': i} for i in range(4)],
                     'test': [{'source_id': f't{i}', 'label': i} for i in range(4)]}
        ref_dir = root / 'checkpoints_bach_whole_256_patient602020'
        ref_dir.mkdir()
        (ref_dir / 'split.json').write_text(json.dumps(reference), encoding='utf-8')
        ref_hash = file_sha256(ref_dir / 'split.json')
        for seed in range(3):
            folder = ref_dir if seed == 0 else root / f'checkpoints_bach_ablation_20261022/fusion/seed{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            args = dict(runner.BASELINE_RECIPE, seed=seed, model_variant='fusion',
                        pretrained=True, amp=True, bach_split=reference)
            for name, epoch in [('best.pt', 7), ('last.pt', 49)]:
                torch.save({'args': args, 'epoch': epoch, 'model': {}}, folder / name)
            prediction = (root / 'predictions_bach_whole_256_patient602020_val.csv'
                          if seed == 0 else folder / 'val.csv')
            with prediction.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['pid', 'true', 'pred', 'p_0', 'p_1', 'p_2', 'p_3'])
                for i in range(4):
                    writer.writerow([f'v{i}', i, i, *[.7 if k == i else .1 for k in range(4)]])
            metric_path = (root / 'metrics_bach_whole_256_patient602020.csv'
                           if seed == 0 else folder / 'metrics.csv')
            metric_path.write_text('epoch\n' + '\n'.join(map(str, range(50))) + '\n', encoding='utf-8')
            summary = {'model_variant': 'fusion', 'training_seed': seed,
                       'epochs_completed': 50, 'selected_epoch': 7, 'split_sha256': ref_hash,
                       'test_evaluated': False, 'checkpoint_sha256': file_sha256(folder / 'best.pt'),
                       'validation': {'acc': 1., 'auc': 1., 'macro_f1': 1.}, 'predictions': str(prediction)}
            (folder / ('summary.json' if seed == 0 else 'validation_summary.json')).write_text(
                json.dumps(summary), encoding='utf-8')
        return reference, ref_hash

    def test_reuse_checks_artifacts_and_rejects_tampering(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            root = Path(temporary)
            reference, ref_hash = self.fixtures(root)
            rows = runner.load_reused_fusion(root, reference, ref_hash)
            self.assertEqual([r['seed'] for r in rows], [0, 1, 2])
            self.assertTrue(all(r['provenance']['predictions_sha256'] for r in rows))
            path = root / 'checkpoints_bach_ablation_20261022/fusion/seed1/last.pt'
            payload = torch.load(path, weights_only=False)
            payload['args']['seed'] = 5
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                runner.load_reused_fusion(root, reference, ref_hash)

    def test_prepare_never_launches_and_changed_plan_is_rejected(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            root = Path(temporary)
            self.fixtures(root)
            output = root / 'output'
            output.mkdir()
            args = Namespace(run=False, final_test=False)
            with patch.object(runner, 'code_hashes', return_value={'frozen': 'one'}), \
                    patch.object(runner, 'launch_job', side_effect=AssertionError('unexpected experiment')):
                runner.run_batch(args, root, output)
                original = (output / 'plan.json').read_bytes()
                runner.run_batch(args, root, output)
                self.assertEqual((output / 'plan.json').read_bytes(), original)
                changed = json.loads(original)
                changed['seeds'] = [4]
                (output / 'plan.json').write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaises(ValueError):
                    runner.run_batch(args, root, output)

    def test_prediction_audit_rejects_wrong_identity_and_nonfinite_probs(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            root = Path(temporary)
            reference, _ = self.fixtures(root)
            path = root / 'predictions_bach_whole_256_patient602020_val.csv'
            text = path.read_text(encoding='utf-8')
            path.write_text(text.replace('v0,', 'wrong,'), encoding='utf-8')
            with self.assertRaises(ValueError):
                runner.audit_predictions(path, reference['val'], {'auc': 1., 'acc': 1., 'macro_f1': 1.})
            path.write_text(text.replace('0.7', 'nan'), encoding='utf-8')
            with self.assertRaises(ValueError):
                runner.audit_predictions(path, reference['val'], {'auc': 1., 'acc': 1., 'macro_f1': 1.})

    def test_completed_groups_are_skipped_and_partial_test_is_forbidden(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            root = Path(temporary)
            reference, ref_hash = self.fixtures(root)
            output = root / 'output'
            output.mkdir()
            def completed(job, *_):
                return {'variant': job['variant'], 'seed': job['seed'], 'selected_epoch': 7,
                        'validation': {'acc': .8, 'auc': .8, 'macro_f1': .8}}
            with patch.object(runner, 'code_hashes', return_value={}), \
                    patch.object(runner, 'validated_completed', side_effect=completed), \
                    patch.object(runner, 'launch_job', side_effect=AssertionError('must skip')):
                runner.run_batch(Namespace(run=True, final_test=False), root, output)
            rows = runner.load_reused_fusion(root, reference, ref_hash)
            partial = runner.summarize_results(rows)
            with self.assertRaises(ValueError):
                runner.finalize(output, root, [], rows, partial, reference, ref_hash)
            self.assertFalse((output / 'selection.json').exists())

    def test_finalization_freezes_seed0_and_rejects_changed_identity(self):
        runner = self.runner()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            reference = {'test': [{'source_id': f't{i}', 'label': i % 4} for i in range(80)]}
            jobs = runner.build_jobs(root, output)
            rows = [{'variant': v, 'seed': s, 'selected_epoch': 7,
                     'validation': {'auc': auc + s * .001, 'acc': .8, 'macro_f1': .8}}
                    for v, auc in [('fusion', .7), ('paper_avg', .8), ('paper_aag', .9)] for s in range(3)]
            selected = next(j for j in jobs if j['variant'] == 'paper_aag' and j['seed'] == 0)
            folder = Path(selected['run_dir'])
            folder.mkdir(parents=True)
            (folder / 'best.pt').write_bytes(b'frozen synthetic model')
            def finish(_root, job, final_test=False):
                self.assertTrue(final_test)
                self.assertEqual(job['seed'], 0)
                selection = json.loads((output / 'selection.json').read_text())
                self.assertEqual((selection['variant'], selection['seed']), ('paper_aag', 0))
                prediction = folder / 'test.csv'
                with prediction.open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['pid', 'true', 'pred', 'p_0', 'p_1', 'p_2', 'p_3'])
                    for i in range(80):
                        writer.writerow([f't{i}', i % 4, i % 4,
                                         *[.7 if c == i % 4 else .1 for c in range(4)]])
                summary = dict(runner.expected_identity('paper_aag'), training_seed=0,
                               code_sha256=runner.training_code_hashes(),
                               selected_epoch=7, split_sha256='reference', test_count=80,
                               checkpoint_sha256=file_sha256(folder / 'best.pt'),
                               test={'acc': 1., 'auc': 1., 'macro_f1': 1.}, test_predictions=str(prediction))
                (folder / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            with patch.object(runner, 'launch_job', side_effect=finish):
                report = runner.summarize_results(rows)
                runner.finalize(output, root, jobs, rows, report, reference, 'reference')
            self.assertEqual(report['final_test']['seed'], 0)
            summary_path = folder / 'summary.json'
            changed = json.loads(summary_path.read_text())
            changed['architecture_version'] = 'wrong'
            summary_path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                runner.finalize(output, root, jobs, rows, runner.summarize_results(rows), reference, 'reference')


if __name__ == '__main__':
    unittest.main()

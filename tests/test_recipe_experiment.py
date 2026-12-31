"""Synthetic CPU checks for the frozen recipe batch; no dataset experiments."""
from argparse import Namespace
import contextlib
import copy
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import ablate_whole_recipe as runner
from experiment_io import file_sha256, write_new_json
from split_identity import partition_sha256
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class RecipeExperimentTests(unittest.TestCase):
    def rows(self):
        rows = []
        for condition in (runner.BASELINE, *runner.FACTORS):
            for seed in runner.SEEDS:
                cm = [[10, 0, 0, 10], [0, 20, 0, 0], [0, 0, 20, 0], [0, 0, 0, 20]]
                if condition != runner.BASELINE:
                    cm[0] = [12, 0, 0, 8]
                rows.append({'condition': condition, 'variant': runner.MODEL, 'seed': seed,
                             'validation': {'acc': .8, 'auc': .95, 'macro_f1': .8},
                             'provenance': {'fake': f'{condition}/{seed}'},
                             'audit': {'cm': cm, 'recall': [cm[0][0]/20, 1., 1., 1.]}})
        return rows

    def test_nine_jobs_each_changes_exactly_one_recipe_field(self):
        jobs = runner.build_jobs(ROOT, ROOT/'checkpoints_recipe_test')
        self.assertEqual(len(jobs), 9)
        self.assertEqual(len({j['run_dir'] for j in jobs}), 9)
        from ablate_bach_whole import RECIPE
        base = dict(RECIPE, input_size=384)
        for job in jobs:
            recipe, args = runner.recipe_for(job), job['train_args']
            self.assertEqual({k for k in base if recipe[k] != base[k]}, set(runner.FACTORS[job['condition']]))
            self.assertEqual(args[args.index('--model-variant')+1], runner.MODEL)
            self.assertEqual(args[args.index('--resume')+1], 'auto')
            self.assertIn('--partition-reference', args)
            self.assertIn('--validation-only', args)
            self.assertIn('--no-tta', args)
            self.assertNotIn('--evaluate-only', args)
            for key, val in recipe.items():
                self.assertEqual(args[args.index('--'+key.replace('_', '-'))+1], str(val))

    def test_all_results_required_and_each_condition_is_independent(self):
        rows = self.rows()
        report = runner.summarize(rows)
        self.assertEqual(report['eligible_for_next_stage'], list(runner.FACTORS))
        self.assertIsNone(runner.summarize(rows[:-1])['eligible_for_next_stage'])
        changed = copy.deepcopy(rows)
        row = next(r for r in changed if r['condition'] == 'ema_099' and r['seed'] == 1)
        row['audit']['cm'][1] = [1, 19, 0, 0]
        row['audit']['recall'][1] = .95
        row['test'] = {'auc': 1., 'acc': 1.}
        self.assertEqual(runner.summarize(changed)['eligible_for_next_stage'], list(runner.FACTORS)[:2])
        with self.assertRaises(ValueError):
            runner.summarize(rows+[rows[-1]])

    def test_prepare_never_launches_and_plan_is_immutable(self):
        baseline = [r for r in self.rows() if r['condition'] == runner.BASELINE]
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            output = Path(tmp)
            with patch.object(runner, 'load_baseline', return_value=(baseline, {'input_size': 384})), \
                    patch.object(runner, 'validate_result', return_value=None), \
                    patch.object(runner, 'validate_resume', return_value=0), \
                    patch.object(runner, 'launch_isolated') as launch, contextlib.redirect_stdout(io.StringIO()):
                report = runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertEqual(len(report['missing']), 9)
                launch.assert_not_called()
                first = (output/'recipe_report.json').read_bytes()
                runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertEqual((output/'recipe_report.json').read_bytes(), first)
                with patch.object(runner, 'code_hashes', return_value={'changed': 'code'}):
                    with self.assertRaises(ValueError):
                        runner.run_batch(Namespace(run=False), ROOT, output)

    def fixture(self, folder, condition):
        job = next(j for j in runner.build_jobs(ROOT, folder) if j['condition'] == condition and j['seed'] == 0)
        manifest = {'input_size': 384, 'grouping': 'known-patient',
                    'class_to_idx': {str(i): i for i in range(4)}, 'train': [], 'test': [],
                    'val': [{'source_id': f'v{i}', 'file': f'v{i}.tif', 'group_id': f'g{i}',
                             'patient_id': None, 'label': i} for i in range(4)]}
        args = dict(runner.expected_identity(runner.MODEL), **runner.recipe_for(job), seed=0,
                    bach_split=manifest, code_sha256={'train.py': 'synthetic'}, amp=True,
                    pretrained=True, tta=False, validation_only=True, data_layout='bach-whole',
                    partition_sha256=partition_sha256(manifest), partition_reference_sha256='ref',
                    pretrained_report={'conv1_bias_loaded': True, 'fire_convolutions_loaded': 24})
        payload = {'args': args, 'epoch': 4, 'model': {'weight': torch.ones(2)},
                   'optimizer': {'state': 'synthetic'}, 'scaler': {'scale': 1024.},
                   'scheduler': {'base_lrs': [args['lr'], args['lr']*args['vit_lr_scale']], 'last_epoch': 5},
                   'ema': {'weight': torch.ones(2)} if condition == 'ema_099' else None}
        folder = Path(job['run_dir'])
        folder.mkdir(parents=True)
        torch.save(payload, folder/'last.pt')
        return job, manifest, payload

    def test_resume_rejects_recipe_seed_schedule_or_missing_ema_state(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            job, manifest, payload = self.fixture(Path(tmp), 'ema_099')
            path = Path(job['run_dir'])/'last.pt'
            self.assertEqual(runner.validate_resume(job, manifest, {'train.py': 'synthetic'}, 'ref'), 5)
            for mutate in (lambda c: c['args'].update(ema_decay=.999),
                           lambda c: c['args'].update(seed=1),
                           lambda c: c.update(ema=None),
                           lambda c: c.update(ema={'weight': torch.ones(3)}),
                           lambda c: c['scheduler'].update(last_epoch=4),
                           lambda c: c['scheduler'].update(base_lrs=[1e-4, 1e-5])):
                wrong = copy.deepcopy(payload)
                mutate(wrong)
                torch.save(wrong, path)
                with self.assertRaises(ValueError):
                    runner.validate_resume(job, manifest, {'train.py': 'synthetic'}, 'ref')

    def test_each_attempt_gets_its_own_training_log(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            job = runner.build_jobs(ROOT, Path(tmp))[0]
            folder = Path(job['run_dir'])
            folder.mkdir(parents=True)
            write_new_json(folder/'train_attempt01.json', {'preserve': True})
            original = list(job['train_args'])
            with patch.object(runner, 'launch_job') as launch:
                runner.launch_isolated(ROOT, job)
            argv = launch.call_args.args[1]['train_args']
            self.assertEqual(Path(argv[argv.index('--log-file')+1]).name, 'train_attempt02.train.log')
            self.assertEqual(job['train_args'], original)

    def test_completed_ema_result_is_audited_and_incomplete_state_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            job, manifest, payload = self.fixture(Path(tmp), 'ema_099')
            folder = Path(job['run_dir'])
            write_new_json(folder/'split.json', manifest)
            best = copy.deepcopy(payload)
            for key in ('optimizer', 'scheduler', 'scaler', 'ema'):
                best.pop(key)
            torch.save(best, folder/'best.pt')
            payload['epoch'], payload['scheduler']['last_epoch'] = 49, 50
            torch.save(payload, folder/'last.pt')
            (folder/'metrics.csv').write_text('epoch\n'+'\n'.join(map(str, range(50)))+'\n')
            pred = folder/'val.csv'
            with pred.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['pid', 'true', 'pred', 'p_0', 'p_1', 'p_2', 'p_3'])
                for i in range(4):
                    writer.writerow([f'v{i}', i, i, *[.85 if i == j else .05 for j in range(4)]])
            summary = dict(runner.expected_identity(runner.MODEL), training_seed=0, epochs_completed=50,
                           selected_epoch=best['epoch'], test_evaluated=False,
                           split_sha256=file_sha256(folder/'split.json'), checkpoint_sha256=file_sha256(folder/'best.pt'),
                           predictions=str(pred), code_sha256={'train.py': 'synthetic'},
                           input_size=384, partition_sha256=partition_sha256(manifest), partition_reference_sha256='ref',
                           validation={'acc': 1., 'auc': 1., 'macro_f1': 1.})
            write_new_json(folder/'validation_summary.json', summary)
            row = runner.validate_result(job, manifest, {'train.py': 'synthetic'}, 'ref')
            self.assertEqual(row['audit']['acc'], 1.)
            self.assertEqual(row['condition'], 'ema_099')
            self.assertEqual(row['metrics_rows'], 50)
            payload['ema'] = None
            torch.save(payload, folder/'last.pt')
            with self.assertRaises(ValueError):
                runner.validate_result(job, manifest, {'train.py': 'synthetic'}, 'ref')

    def test_actual_ema_and_checkpoint_roundtrip_preserve_shadow_not_just_training_weights(self):
        model = torch.nn.BatchNorm1d(2)
        ema = train.ModelEMA(model, .99)
        before = ema.shadow['weight'].clone()
        with torch.no_grad():
            model.weight.fill_(3.)
            model.num_batches_tracked.fill_(4)
        ema.update(model)
        torch.testing.assert_close(ema.shadow['weight'], .99*before+.01*model.weight)
        self.assertEqual(ema.shadow['num_batches_tracked'].item(), 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            path = Path(tmp)/'last.pt'
            train.save_checkpoint(path, model, optimizer, scheduler, 3, .9,
                                  Namespace(model_variant='fusion'), ema=ema)
            restored_model = torch.nn.BatchNorm1d(2)
            restored_ema = train.ModelEMA(restored_model, .99)
            train.load_checkpoint(path, restored_model, ema=restored_ema)
            torch.testing.assert_close(restored_model.weight, model.weight)
            torch.testing.assert_close(restored_ema.shadow['weight'], ema.shadow['weight'])
            self.assertFalse(torch.equal(restored_model.weight, restored_ema.shadow['weight']))


if __name__ == '__main__':
    unittest.main()

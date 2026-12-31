"""CPU-only synthetic safeguards for global/local experiment and resume."""
from argparse import Namespace
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import ablate_global_local as runner
from experiment_io import write_new_json
from image_preprocessing import GlobalLocalTransform
from model_factory import build_model
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class GlobalLocalExperimentTests(unittest.TestCase):
    def rows(self):
        baseline = [{'variant': runner.BASELINE, 'seed': s, 'provenance': {'fake': str(s)},
                     'validation': {'auc': .94, 'acc': .8, 'macro_f1': .79},
                     'audit': {'cm': [[10, 2, 2, 6], [1, 18, 1, 0], [1, 0, 19, 0], [0, 0, 0, 20]],
                               'recall': [.5, .9, .95, 1.]}} for s in runner.SEEDS]
        return baseline

    def test_jobs_preserve_recipe_grouping_resume_and_bag_transform(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            jobs = runner.build_jobs(ROOT, Path(tmp))
            self.assertEqual(len(jobs), 3)
            self.assertEqual(len({j['run_dir'] for j in jobs}), 3)
            for job in jobs:
                argv = job['train_args']
                self.assertIn('--validation-only', argv)
                self.assertNotIn('--evaluate-only', argv)
                for flag, value in [('--model-variant', runner.VARIANT), ('--input-size', '384'),
                                    ('--batch-size', '16'), ('--epochs', '50'), ('--resume', 'auto')]:
                    self.assertEqual(argv[argv.index(flag)+1], value)
            with patch('sys.argv', ['train.py', *jobs[0]['train_args'], '--workers', '0']):
                args = train.parse_args()
            train.validate_model_args(args)
            with contextlib.redirect_stdout(io.StringIO()):
                loaders = train.get_dataloaders(args)
            self.assertEqual([len(x.dataset) for x in loaders], [240, 80, 80])
            self.assertEqual(args.bach_split, dict(runner.read(
                ROOT/'checkpoints_bach_whole_256_patient602020/split.json'), input_size=384))
            for loader in loaders:
                self.assertIsInstance(loader.dataset.dataset.transform, GlobalLocalTransform)
            args.tta = True
            with self.assertRaises(ValueError):
                train.validate_model_args(args)

    def test_prepare_never_trains_and_cannot_select_incomplete_results(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            output = Path(tmp)
            with patch.object(runner, 'load_baseline', return_value=(self.rows(), {})), \
                    patch.object(runner, 'validate_result', return_value=None), \
                    patch.object(runner, 'launch_job') as launch, contextlib.redirect_stdout(io.StringIO()):
                result = runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertIsNone(result['selected_for_next_stage'])
                self.assertEqual(len(result['missing']), 3)
                launch.assert_not_called()
                original = (output/'global_local_report.json').read_bytes()
                runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertEqual((output/'global_local_report.json').read_bytes(), original)
                with patch.object(runner, 'code_hashes', return_value={'changed': 'source'}):
                    with self.assertRaises(ValueError):
                        runner.run_batch(Namespace(run=False), ROOT, output)

    def test_mean_gain_cannot_hide_an_added_cancer_to_benign_error(self):
        rows = self.rows()
        for row in rows[:]:
            rows.append(dict(row, variant=runner.VARIANT,
                validation={'auc': .95, 'acc': .85, 'macro_f1': .84},
                audit={'cm': [[14, 2, 2, 2], [1, 18, 1, 0], [1, 0, 19, 0], [0, 0, 0, 20]],
                       'recall': [.7, .9, .95, 1.]}))
        self.assertEqual(runner.summarize(rows)['selected_for_next_stage'], runner.VARIANT)
        rows[-1]['audit']['cm'][1] = [2, 17, 1, 0]
        rows[-1]['audit']['recall'][1] = .85
        self.assertEqual(runner.summarize(rows)['selected_for_next_stage'], runner.BASELINE)
        self.assertIsNone(runner.summarize(rows[:-1])['selected_for_next_stage'])
        with self.assertRaises(ValueError):
            runner.summarize(rows+[rows[-1]])

    def test_completed_resume_skips_training_and_pretrained_initialization(self):
        from model import SqueezeNetSEMauto
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            output = Path(tmp)
            job = runner.build_jobs(ROOT, output)[0]
            folder = Path(job['run_dir'])
            folder.mkdir(parents=True)
            manifest = {'input_size': 384, 'val': [
                {'source_id': f'v{i}', 'label': i} for i in range(4)]}
            write_new_json(folder/'split.json', manifest)
            options = Namespace(**runner.RECIPE_384, model_variant=runner.VARIANT, seed=0,
                                bach_split=manifest, pretrained_report={'conv1_bias_loaded': True,
                                'fire_convolutions_loaded': 24}, training_seconds=10.,
                                peak_cuda_memory_allocated_bytes=100)
            model = build_model(num_classes=4, pretrained=False, model_variant=runner.VARIANT)
            vit_ids = {id(p) for p in model.vit.parameters()}
            optimizer = torch.optim.AdamW([
                {'params': [p for p in model.parameters() if id(p) not in vit_ids]},
                {'params': model.vit.parameters()}])
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
            for name, epoch in [('best.pt', 3), ('last.pt', 49)]:
                train.save_checkpoint(folder/name, model, optimizer, scheduler, epoch, .95, options, full=name=='last.pt')
            with patch('sys.argv', ['train.py', *job['train_args'], '--device', 'cpu', '--workers', '0']):
                args = train.parse_args()
            def data(opt):
                opt.bach_split = manifest
                opt.split_file = str(folder/'split.json')
                opt.partition_sha256, opt.partition_reference_sha256 = 'partition', 'reference'
                opt.class_names = {i: str(i) for i in range(4)}
                opt.class_labels = list(opt.class_names.values())
                opt.val_pids = [f'v{i}' for i in range(4)]
                loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
                    torch.randn(4, 5, 3, 64, 64), torch.arange(4)), batch_size=2)
                return loader, loader, None
            with patch.object(train, 'get_dataloaders', side_effect=data), \
                    patch.object(train, 'train_one_epoch') as epoch, \
                    patch.object(SqueezeNetSEMauto, 'load_imagenet_pretrained', side_effect=AssertionError), \
                    contextlib.redirect_stdout(io.StringIO()):
                train.run_training(args)
            epoch.assert_not_called()
            summary = runner.read(folder/'validation_summary.json')
            self.assertEqual(summary['epochs_completed'], 50)
            self.assertEqual(summary['preprocessing']['local_grid'], [2, 2])
            self.assertTrue(summary['pretrained_report']['conv1_bias_loaded'])
            self.assertFalse(summary['test_evaluated'])


if __name__ == '__main__':
    unittest.main()

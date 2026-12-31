"""Resolution batch safeguards; synthetic artifacts only, never real training."""
from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import ablate_fusion_resolution as runner
from experiment_io import file_sha256, write_new_json
from model_factory import build_model, model_metadata
from split_identity import partition_sha256
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class ResolutionExperimentTests(unittest.TestCase):
    def baseline(self):
        return [{'variant': runner.VARIANT, 'input_size': 256, 'seed': seed,
                 'provenance': {'fake': str(seed)}, 'audit': {'recall': [.5]*4},
                 'validation': {'auc': .94, 'acc': .775, 'macro_f1': .76}} for seed in runner.SEEDS]

    def test_only_three_new_384_jobs_with_frozen_recipe_and_auto_resume(self):
        jobs = runner.build_jobs(ROOT, ROOT/'checkpoints_resolution_test')
        self.assertEqual(len(jobs), 3)
        self.assertEqual(len({job['run_dir'] for job in jobs}), 3)
        for job in jobs:
            args = job['train_args']
            self.assertEqual(job['variant'], 'fusion_se_identity')
            self.assertIn('--partition-reference', args)
            self.assertNotIn('--split-reference', args)
            self.assertIn('--validation-only', args)
            self.assertNotIn('--evaluate-only', args)
            for flag, value in [('--input-size', '384'), ('--batch-size', '16'), ('--epochs', '50'),
                                ('--resume', 'auto'), ('--split-seed', '0')]:
                self.assertEqual(args[args.index(flag)+1], value)
            for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
                self.assertTrue(Path(args[args.index(flag)+1]).is_relative_to(Path(job['run_dir'])))

    def test_prepare_does_not_launch_or_select_partial_results_and_freezes_code(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            with patch.object(runner, 'load_reused_256', return_value=(self.baseline(), {'commit': 'old'})), \
                    patch.object(runner, 'validate_result', return_value=None), \
                    patch.object(runner, 'launch_job') as launch, contextlib.redirect_stdout(io.StringIO()):
                result = runner.run_batch(Namespace(run=False), ROOT, folder)
                self.assertEqual(len(result['missing']), 3)
                self.assertIsNone(result['selected_input_size'])
                launch.assert_not_called()
                original = (folder/'resolution_report.json').read_bytes()
                runner.run_batch(Namespace(run=False), ROOT, folder)
                self.assertEqual(original, (folder/'resolution_report.json').read_bytes())
                changed = runner.read(folder/'plan.json')
                changed['new_input_size'] = 512
                (folder/'plan.json').write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    runner.run_batch(Namespace(run=False), ROOT, folder)

    def test_all_seeds_required_and_test_values_never_select_size(self):
        rows = self.baseline()
        for seed, auc in enumerate([.96, .91, .91]):
            rows.append({'variant': runner.VARIANT, 'input_size': 384, 'seed': seed,
                         'audit': {'recall': [.6]*4}, 'test': {'auc': 1},
                         'validation': {'auc': auc, 'acc': .8, 'macro_f1': .77}})
        report = runner.summarize_results(rows)
        self.assertEqual(report['selected_input_size'], 256)
        self.assertEqual(len(report['paired_384_minus_256']), 3)
        self.assertIsNone(runner.summarize_results(rows[:-1])['selected_input_size'])
        with self.assertRaises(ValueError):
            runner.summarize_results(rows+[rows[-1]])

    def fixture(self, folder, size, hashes, ref_hash=None):
        manifest = {'input_size': size, 'grouping': 'known-patient', 'class_to_idx': {'a': 0},
                    'train': [], 'val': [{'source_id': f'v{i}', 'file': f'v{i}.tif', 'label': i,
                                         'group_id': f'g{i}', 'patient_id': None} for i in range(4)]}
        model = build_model(num_classes=4, pretrained=False, model_variant=runner.VARIANT)
        options = Namespace(**dict(runner.RECIPE, input_size=size), model_variant=runner.VARIANT, seed=0,
                            bach_split=manifest, pretrained=True, amp=True, data_layout='bach-whole',
                            pretrained_report={'conv1_bias_loaded': True, 'fire_convolutions_loaded': 24})
        if ref_hash:
            options.partition_sha256 = partition_sha256(manifest)
            options.partition_reference_sha256 = ref_hash
        write_new_json(folder/'split.json', manifest)
        vit_ids = {id(p) for p in model.vit.parameters()}
        optimizer = torch.optim.AdamW([
            {'params': [p for p in model.parameters() if id(p) not in vit_ids]},
            {'params': model.vit.parameters()}])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        for name, epoch in [('best.pt', 3), ('last.pt', 49)]:
            train.save_checkpoint(folder/name, model, optimizer, scheduler, epoch, 1., options, full=name=='last.pt')
            payload = torch.load(folder/name, map_location='cpu', weights_only=False)
            payload['args']['code_sha256'] = hashes
            if name == 'last.pt':
                payload['scaler'] = {'scale': 1024.}
            torch.save(payload, folder/name)
        with (folder/'val.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pid', 'true', 'pred', 'p_0', 'p_1', 'p_2', 'p_3'])
            for i in range(4):
                writer.writerow([f'v{i}', i, i, *[.85 if j == i else .05 for j in range(4)]])
        (folder/'metrics.csv').write_text('epoch\n'+'\n'.join(map(str, range(50)))+'\n')
        summary = {**model_metadata(model), 'code_sha256': hashes, 'training_seed': 0,
                   'epochs_completed': 50, 'selected_epoch': 3, 'test_evaluated': False,
                   'split_sha256': file_sha256(folder/'split.json'),
                   'checkpoint_sha256': file_sha256(folder/'best.pt'), 'predictions': str(folder/'val.csv'),
                   'validation': {'auc': 1., 'acc': 1., 'macro_f1': 1.}}
        if ref_hash:
            summary.update(input_size=size, partition_sha256=partition_sha256(manifest),
                           partition_reference_sha256=ref_hash)
        write_new_json(folder/'validation_summary.json', summary)
        return manifest, model

    def test_historical_hashes_are_explicit_and_resume_cannot_change_resolution(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            manifest, model = self.fixture(folder, 256, {'train.py': 'historical'})
            row = runner.validate_result(folder, 0, manifest, {'train.py': 'historical'})
            self.assertEqual(row['validation']['auc'], 1.)
            with self.assertRaises(ValueError):
                runner.validate_result(folder, 0, manifest, train.training_code_hashes())
            payload = torch.load(folder/'last.pt', map_location='cpu', weights_only=False)
            payload['args']['code_sha256'] = train.training_code_hashes()
            torch.save(payload, folder/'last.pt')
            with self.assertRaisesRegex(ValueError, '划分'):
                train.load_checkpoint(folder/'last.pt', model, expected_split=dict(manifest, input_size=384))

    def test_completed_384_metadata_rejects_changed_partition_and_seed(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            hashes = train.training_code_hashes()
            manifest, _ = self.fixture(folder, 384, hashes, 'reference')
            self.assertIsNotNone(runner.validate_result(folder, 0, manifest, hashes, 'reference'))
            with self.assertRaises(ValueError):
                runner.validate_result(folder, 1, manifest, hashes, 'reference')
            with self.assertRaises(ValueError):
                runner.validate_result(folder, 0, manifest, hashes, 'other-reference')
            saved = torch.load(folder/'last.pt', map_location='cpu', weights_only=False)
            saved['args']['partition_sha256'] = 'changed'
            torch.save(saved, folder/'last.pt')
            with self.assertRaises(ValueError):
                runner.validate_result(folder, 0, manifest, hashes, 'reference')

    def test_completed_384_resume_preserves_partition_metadata_and_skips_reinitialization(self):
        from model import SqueezeNetSEMauto
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            manifest, _ = self.fixture(folder, 384, train.training_code_hashes(), 'reference')
            with patch('sys.argv', ['train.py', '--data-layout', 'bach-whole',
                    '--model-variant', runner.VARIANT, '--num-classes', '4', '--input-size', '384',
                    '--partition-reference', str(ROOT/'checkpoints_bach_whole_256_patient602020/split.json'),
                    '--patient-map', 'synthetic-map.json', '--device', 'cpu', '--workers', '0',
                    '--epochs', '50', '--validation-only', '--class-weights', 'none', '--ema-decay', '0',
                    # 续训必须与断点配方逐字段一致（RECIPE：batch16、无日程增强）；
                    # 缺省值 mixup/cutmix/label-smoothing/warmup/vit-lr-scale 会构成静默改配方。
                    '--batch-size', '16', '--vit-lr-scale', '1.0', '--warmup-epochs', '0',
                    '--label-smoothing', '0', '--mixup', '0', '--cutmix', '0',
                    # 断点配方 amp=True（与真实 384 批次一致），续训端不得 --no-amp 静默改配方。
                    '--no-tta', '--ckpt-dir', str(folder), '--log-file', str(folder/'train.log'),
                    '--metrics-file', str(folder/'metrics.csv'), '--pred-file', str(folder/'new_val.csv')]):
                args = train.parse_args()
            def data(options):
                options.bach_split = manifest
                options.split_file = str(folder/'split.json')
                options.partition_sha256 = partition_sha256(manifest)
                options.partition_reference_sha256 = 'reference'
                options.class_names = {i: str(i) for i in range(4)}
                options.class_labels = list(options.class_names.values())
                options.val_pids = [f'v{i}' for i in range(4)]
                loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
                    torch.randn(4, 3, 384, 384), torch.arange(4)), batch_size=2)
                return loader, loader, None
            with patch.object(train, 'get_dataloaders', side_effect=data), \
                    patch.object(train, 'train_one_epoch') as epoch, \
                    patch.object(SqueezeNetSEMauto, 'load_imagenet_pretrained', side_effect=AssertionError), \
                    contextlib.redirect_stdout(io.StringIO()):
                train.run_training(args)
            epoch.assert_not_called()
            summary = runner.read(folder/'validation_summary_02.json')
            self.assertEqual(summary['input_size'], 384)
            self.assertEqual(summary['partition_sha256'], partition_sha256(manifest))
            self.assertEqual(summary['epochs_completed'], 50)
            self.assertFalse(summary['test_evaluated'])


if __name__ == '__main__':
    unittest.main()

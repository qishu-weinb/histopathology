"""Metadata/checkpoint/CLI checks with CPU tensors and temporary artifacts only."""
from argparse import Namespace
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from model_factory import build_model
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class PaperTrainingTests(unittest.TestCase):
    def args(self, extra=()):
        argv = ['train.py', '--data-layout', 'bach-whole', '--model-variant', 'paper_avg',
                '--no-pretrained', '--fusion-dim', '256', '--dropout', '0.3', *extra]
        with patch('sys.argv', argv):
            return train.parse_args()

    def make(self, variant='paper_avg'):
        return build_model(num_classes=4, fusion_dim=256, dropout=0.3,
                           pretrained=False, model_variant=variant)

    def test_cli_rejects_invalid_options_before_side_effects(self):
        valid = self.args()
        train.validate_model_args(valid)
        for field, value in [('pretrained', True), ('fusion_dim', 512),
                             ('dropout', 0.5), ('data_layout', 'split')]:
            args = copy.copy(valid)
            setattr(args, field, value)
            with patch.object(train, 'Logger') as logger, patch.object(train, 'get_dataloaders') as data:
                with self.assertRaises(ValueError):
                    train.run_training(args)
                logger.assert_not_called()
                data.assert_not_called()

    def test_checkpoint_roundtrip_and_identity_rejection(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            path = Path(folder) / 'last.pt'
            model = self.make()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
            torch.nn.functional.cross_entropy(model(torch.randn(2, 3, 64, 64)),
                                               torch.tensor([0, 1])).backward()
            optimizer.step()
            scheduler.step()
            args = Namespace(model_variant='paper_avg', seed=2, bach_split={'fixed': True})
            train.save_checkpoint(path, model, optimizer, scheduler, 3, 0.8, args)
            restored = self.make()
            other_opt = torch.optim.AdamW(restored.parameters(), lr=0.5)
            other_sched = torch.optim.lr_scheduler.StepLR(other_opt, 1)
            payload = train.load_checkpoint(path, restored, other_opt, other_sched,
                                            expected_seed=2, expected_split={'fixed': True})
            self.assertEqual(other_opt.param_groups[0]['lr'], 0.0001)
            self.assertTrue(other_opt.state)
            self.assertEqual(other_sched.last_epoch, scheduler.last_epoch)
            self.assertEqual(payload['args']['architecture_version'], 'paper256-v1')
            self.assertTrue(payload['args']['code_sha256'])
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
            for key, value in [('architecture_version', 'other'), ('effective_config', {}),
                               ('initialization', 'imagenet'), ('code_sha256', {})]:
                changed = copy.deepcopy(payload)
                changed['args'][key] = value
                torch.save(changed, path)
                with self.assertRaises(ValueError):
                    train.load_checkpoint(path, self.make())
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, self.make('paper_aag'))
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, self.make(), expected_seed=1)
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, self.make(), expected_split={'fixed': False})
            train.save_checkpoint(path, model, optimizer, scheduler, 3, 0.8, args, full=False)
            with self.assertRaisesRegex(ValueError, 'optimizer|优化器|续训'):
                train.load_checkpoint(path, model, optimizer)

    def test_export_refuses_paper_checkpoint_before_model_creation(self):
        import export_model
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder, \
                patch('sys.argv', ['export_model.py', '--ckpt', str(Path(folder) / 'synthetic.pt')]), \
                patch.object(export_model, 'load_model_state', return_value=({}, {'model_variant': 'paper_avg'})), \
                patch.object(export_model, 'SqueezeNetSEMautoMobileViT') as constructor:
            with self.assertRaisesRegex(ValueError, 'train.py'):
                export_model.main()
            constructor.assert_not_called()

    def test_evaluate_best_without_resume_uses_saved_resource_metadata(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            folder = Path(temporary)
            args = self.args(['--num-classes', '4', '--device', 'cpu', '--workers', '0',
                              '--evaluate-only', '--resume', 'none', '--validation-only',
                              '--ckpt-dir', str(folder), '--log-file', str(folder / 'train.log'),
                              '--pred-file', str(folder / 'val.csv')])
            saved_args = Namespace(model_variant='paper_avg', seed=0, training_seconds=12.5,
                                   peak_cuda_memory_allocated_bytes=None)
            model = self.make()
            train.save_checkpoint(folder / 'best.pt', model, None, None, 0, .8, saved_args, full=False)
            def synthetic_data(options):
                options.class_names = {i: str(i) for i in range(4)}
                options.class_labels = list(options.class_names.values())
                options.val_pids = ['v0', 'v1', 'v2', 'v3']
                options.split_file = str(folder / 'split.json')
                (folder / 'split.json').write_text('{}')
                loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
                    torch.randn(4, 3, 64, 64), torch.arange(4)), batch_size=4)
                return loader, loader, None
            with patch.object(train, 'get_dataloaders', side_effect=synthetic_data):
                train.run_training(args)
            import json
            summary = json.loads((folder / 'validation_summary.json').read_text())
            self.assertEqual(summary['training_seconds'], 12.5)

    def integration_args(self, folder, extra=()):
        return self.args(['--num-classes', '4', '--device', 'cpu', '--workers', '0',
                          '--epochs', '50', '--validation-only', '--class-weights', 'none',
                          '--ema-decay', '0', '--no-amp', '--no-tta',
                          '--ckpt-dir', str(folder), '--log-file', str(folder / 'train.log'),
                          '--pred-file', str(folder / 'val.csv'), *extra])

    def integration_checkpoint(self, folder):
        model = self.make()
        vit_ids = {id(p) for p in model.vit.parameters()}
        optimizer = torch.optim.AdamW([
            {'params': [p for p in model.parameters() if id(p) not in vit_ids]},
            {'params': model.vit.parameters()}])
        saved = Namespace(model_variant='paper_avg', seed=0, bach_split={'fixed': True},
                          training_seconds=123., peak_cuda_memory_allocated_bytes=456)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
        train.save_checkpoint(folder / 'last.pt', model, optimizer, scheduler, 49, .8, saved)
        train.save_checkpoint(folder / 'best.pt', model, optimizer, None, 22, .8, saved, full=False)

    def integration_data(self, options):
        folder = Path(options.ckpt_dir)
        options.class_names = {i: str(i) for i in range(4)}
        options.class_labels = list(options.class_names.values())
        options.val_pids = ['v0', 'v1', 'v2', 'v3']
        options.bach_split = {'fixed': True}
        options.split_file = str(folder / 'split.json')
        (folder / 'split.json').write_text('{}')
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
            torch.randn(4, 3, 64, 64), torch.arange(4)), batch_size=4)
        return loader, loader, None

    def test_seed_change_is_refused_without_split_reference(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            folder = Path(temporary)
            self.integration_checkpoint(folder)
            args = self.integration_args(folder, ['--seed', '1'])
            with patch.object(train, 'get_dataloaders', side_effect=self.integration_data), \
                    redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'seed|种子'):
                train.run_training(args)

    def test_completed_training_resume_keeps_resource_metadata(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            folder = Path(temporary)
            self.integration_checkpoint(folder)
            args = self.integration_args(folder)
            with patch.object(train, 'get_dataloaders', side_effect=self.integration_data), \
                    redirect_stdout(io.StringIO()):
                train.run_training(args)
            summary = json.loads((folder / 'validation_summary.json').read_text())
            self.assertEqual(summary['training_seconds'], 123.)
            self.assertEqual(summary['peak_cuda_memory_allocated_bytes'], 456)
            self.assertEqual(summary['epochs_completed'], 50)

    def test_evaluate_resume_best_does_not_require_optimizer(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
            folder = Path(temporary)
            self.integration_checkpoint(folder)
            args = self.integration_args(folder, ['--evaluate-only', '--resume', str(folder / 'best.pt')])
            with patch.object(train, 'get_dataloaders', side_effect=self.integration_data), \
                    redirect_stdout(io.StringIO()):
                train.run_training(args)
            summary = json.loads((folder / 'validation_summary.json').read_text())
            self.assertEqual(summary['selected_epoch'], 22)
            self.assertEqual(summary['training_seconds'], 123.)


if __name__ == '__main__':
    unittest.main()

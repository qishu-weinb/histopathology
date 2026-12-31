"""Geometry and experiment safeguards, CPU only; no dataset training/inference."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np
import torch
from torchvision import transforms

import ablate_fusion_aspect as runner
from image_preprocessing import ResizePadSquare, resize_transform
import train

ROOT = Path(__file__).resolve().parents[1]


class AspectTests(unittest.TestCase):
    def test_geometry_portrait_landscape_square_odd_and_thin(self):
        for width, height in [(200, 150), (150, 200), (40, 40), (11, 7), (1, 100)]:
            image = Image.new('RGB', (width, height), (100, 0, 0))
            result = ResizePadSquare(40)(image)
            self.assertEqual(result.size, (40, 40))
            mask = np.asarray(result)[:, :, 1] == 0
            ys, xs = np.where(mask)
            scale = 40/max(width, height)
            self.assertEqual(xs.max()-xs.min()+1, max(1, round(width*scale)))
            self.assertEqual(ys.max()-ys.min()+1, max(1, round(height*scale)))
            self.assertTrue(np.all(np.asarray(result)[~mask] == 255))

    def test_default_stretch_pixels_are_unchanged(self):
        rng = np.random.default_rng(3)
        image = Image.fromarray(rng.integers(0, 256, (75, 100, 3), dtype=np.uint8))
        np.testing.assert_array_equal(np.asarray(resize_transform(40)(image)),
                                      np.asarray(transforms.Resize((40, 40))(image)))
        with self.assertRaises(ValueError):
            resize_transform(40, 'invalid')

    def test_resume_rejects_other_geometry_and_restores_same_geometry(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            path = Path(tmp)/'last.pt'
            model = torch.nn.Linear(3, 4)
            model.model_variant = 'fusion'
            model._resize_mode = 'letterbox'
            optimizer = torch.optim.AdamW(model.parameters())
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
            train.save_checkpoint(path, model, optimizer, scheduler, 2, .9,
                                  Namespace(resize_mode='letterbox', model_variant='fusion'))
            train.load_checkpoint(path, model, optimizer=optimizer, scheduler=scheduler)
            model._resize_mode = 'stretch'
            with self.assertRaisesRegex(ValueError, '预处理'):
                train.load_checkpoint(path, model, optimizer=optimizer)
            # Missing metadata on old checkpoints means the historical stretch.
            train.validate_checkpoint_model(model, {'model_variant': 'fusion'})
            model._resize_mode = 'letterbox'
            with self.assertRaises(ValueError):
                train.validate_checkpoint_model(model, {'model_variant': 'fusion'})

    def test_jobs_loader_partition_and_safe_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            jobs = runner.build_jobs(ROOT, Path(tmp))
            self.assertEqual(len(jobs), 3)
            self.assertEqual(len({j['run_dir'] for j in jobs}), 3)
            job = jobs[0]
            with patch('sys.argv', ['train.py', *job['train_args'], '--workers', '0']):
                args = train.parse_args()
            train.validate_model_args(args)
            with contextlib.redirect_stdout(io.StringIO()):
                loaders = train.get_dataloaders(args)
            original = json.loads((ROOT/'checkpoints_bach_fusion_resolution_20261023/384/seed0/split.json').read_text())
            self.assertEqual(args.bach_split, original)
            self.assertEqual([len(x.dataset) for x in loaders], [240, 80, 80])
            for loader in loaders:
                self.assertIsInstance(loader.dataset.dataset.transform.transforms[0], ResizePadSquare)
            for job in jobs:
                argv = job['train_args']
                self.assertIn('--validation-only', argv)
                self.assertNotIn('--evaluate-only', argv)
                for flag, value in [('--resume', 'auto'), ('--input-size', '384'),
                                    ('--epochs', '50'), ('--batch-size', '16')]:
                    self.assertEqual(argv[argv.index(flag)+1], value)
            args.data_layout = 'split'
            with self.assertRaises(ValueError):
                train.validate_model_args(args)

    def baseline(self):
        return [{'resize_mode': 'stretch', 'seed': seed, 'provenance': {'fake': str(seed)},
                 'audit': {'recall': [.5]*4}, 'validation': {'auc': .94, 'acc': .8, 'macro_f1': .79}}
                for seed in runner.SEEDS]

    def test_prepare_never_launches_and_freezes_plan(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            output = Path(tmp)
            with patch.object(runner, 'load_baseline', return_value=(self.baseline(), {})), \
                    patch.object(runner, 'write_error_review'), \
                    patch.object(runner.resolution, 'validate_result', return_value=None), \
                    patch.object(runner, 'launch_job') as launch, contextlib.redirect_stdout(io.StringIO()):
                result = runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertIsNone(result['selected_resize_mode'])
                self.assertEqual(len(result['missing']), 3)
                launch.assert_not_called()
                original = (output/'aspect_report.json').read_bytes()
                runner.run_batch(Namespace(run=False), ROOT, output)
                self.assertEqual(original, (output/'aspect_report.json').read_bytes())
                with patch.object(runner, 'code_hashes', return_value={'changed': 'code'}):
                    with self.assertRaises(ValueError):
                        runner.run_batch(Namespace(run=False), ROOT, output)

    def test_selection_requires_all_seeds_and_ignores_test(self):
        rows = self.baseline()
        rows += [dict(row, resize_mode='letterbox', test={'auc': 1.},
                      validation={'auc': .93, 'acc': .99, 'macro_f1': .98}) for row in rows[:]]
        self.assertEqual(runner.summarize(rows)['selected_resize_mode'], 'stretch')
        self.assertIsNone(runner.summarize(rows[:-1])['selected_resize_mode'])
        with self.assertRaises(ValueError):
            runner.summarize(rows+[rows[-1]])


if __name__ == '__main__':
    unittest.main()

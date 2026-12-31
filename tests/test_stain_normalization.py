"""CPU checks: stain math, train-only reference, immutable/resumable outputs."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import normalize_bracs as runner
from stain_normalization import (StainConfig, StainEstimationError, concentrations,
                                 estimate_profile, normalize_rgb)

TEST_ROOT = Path(__file__).resolve().parent


def synthetic(seed=0, shape=(64, 80)):
    rng = np.random.default_rng(seed)
    stains = np.array([[.65, .70, .29], [.07, .99, .11]])
    stains /= np.linalg.norm(stains, axis=1, keepdims=True)
    c = rng.uniform(.02, .65, (shape[0] * shape[1], 2))
    c[:500, 0] = 0
    c[500:1000, 1] = 0
    rgb = np.rint(255 * 10 ** (-c @ stains)).astype(np.uint8).reshape(*shape, 3)
    rgb[:2] = 255
    return rgb, stains


class StainMathTests(unittest.TestCase):
    def test_recovers_two_known_stains(self):
        rgb, known = synthetic()
        profile = estimate_profile(rgb)
        recovered = np.array(profile['stains'])
        self.assertTrue(np.all(np.sum(recovered * known, axis=1) > .999))

    def test_nnls_matches_independent_solver(self):
        from scipy.optimize import nnls
        _, stains = synthetic()
        od = np.random.default_rng(9).uniform(0, 2, (60, 3))
        expected = np.array([nnls(stains.T, pixel)[0] for pixel in od])
        np.testing.assert_allclose(concentrations(od, stains), expected, atol=1e-10)

    def test_shape_background_input_and_repeatability(self):
        rgb, _ = synthetic()
        before = rgb.copy()
        profile = estimate_profile(rgb)
        result, info = normalize_rgb(rgb, profile, chunk_pixels=137)
        second, _ = normalize_rgb(rgb, profile, chunk_pixels=10000)
        np.testing.assert_array_equal(rgb, before)
        np.testing.assert_array_equal(result, second)
        np.testing.assert_array_equal(result[:2], rgb[:2])
        self.assertEqual(result.shape, rgb.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertLess(np.abs(result.astype(float) - rgb).mean(), 1)
        np.testing.assert_allclose(info['scale'], [1, 1])

    def test_rejects_blank_constant_invalid_and_extreme_target(self):
        for rgb in [np.full((64, 64, 3), 255, np.uint8), np.full((64, 64, 3), 80, np.uint8)]:
            with self.assertRaises(StainEstimationError):
                estimate_profile(rgb)
        with self.assertRaises(ValueError):
            estimate_profile(np.zeros((10, 10, 3), float))
        rgb, _ = synthetic()
        target = estimate_profile(rgb)
        target['concentration_high'] = [100, 100]
        with self.assertRaisesRegex(StainEstimationError, 'scale'):
            normalize_rgb(rgb, target)
        target['stains'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            normalize_rgb(rgb, target)

    def test_configuration_rejects_invalid_values(self):
        for kwargs in [{'max_fit_pixels': 1}, {'od_threshold': float('nan')},
                       {'angle_percentile': 60}, {'white_threshold': 256},
                       {'min_scale': 0}, {'max_fit_pixels': 400.5}]:
            with self.assertRaises(ValueError):
                StainConfig(**kwargs)


class StainPipelineTests(unittest.TestCase):
    def fixture(self, root):
        photos = root / 'Photos'
        photos.mkdir()
        Image.fromarray(synthetic()[0]).save(photos / 'train.png')
        # Deliberately nonexistent heldout files: reference fitting must not read them.
        split = {'train': [{'file': 'train.png', 'label': 0, 'group_id': 't', 'patient_id': 1}],
                 'val': [{'file': 'unread_val.png', 'label': 0, 'group_id': 'v', 'patient_id': 2}],
                 'test': [{'file': 'unread_test.png', 'label': 0, 'group_id': 'z', 'patient_id': 3}]}
        split_path = root / 'split.json'
        split_path.write_text(json.dumps(split))
        reference = root / 'reference.json'
        runner.fit_reference(split_path, photos, reference)
        source = root / 'source'
        for split_name in ('train', 'val', 'test'):
            for cls in runner.CLASSES:
                folder = source / split_name / cls
                folder.mkdir(parents=True)
                pixels = synthetic()[0] if cls != '0_N' else np.full((64, 80, 3), 255, np.uint8)
                Image.fromarray(pixels).save(folder / 'image.png')
        return photos, split_path, reference, source

    def test_train_only_selection_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp:
            photos, split, reference, _ = self.fixture(Path(tmp))
            result, _ = runner.read_reference(reference)
            self.assertEqual(result['selected']['file'], 'train.png')
            self.assertEqual(result['heldout_images_read'], 0)
            with self.assertRaises(FileExistsError):
                runner.fit_reference(split, photos, reference)

    def test_reference_rejects_partition_patient_and_path_overlap(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp:
            root = Path(tmp)
            photos, split_path, _, _ = self.fixture(root)
            original = json.loads(split_path.read_text())
            for kind in ('file', 'group_id', 'patient_id'):
                split = json.loads(json.dumps(original))
                split['val'][0][kind] = split['train'][0][kind]
                split_path.write_text(json.dumps(split))
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    runner.fit_reference(split_path, photos, root / 'bad.json')
            with self.assertRaisesRegex(ValueError, 'escapes'):
                runner.safe_relative(photos, '../outside.png')

    def test_full_apply_fallback_resume_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            _, _, reference, source = self.fixture(root)
            originals = {p: runner.file_hash(p) for p in source.rglob('*.png')}
            out = root / 'output'
            result = runner.apply_dataset(source, out, reference, workers=2)
            self.assertEqual(result['total'], 12)
            self.assertEqual(result['status'], {'unchanged_fallback': 3, 'normalized': 9})
            self.assertEqual(originals, {p: runner.file_hash(p) for p in originals})
            for p in source.glob('*/0_N/*.png'):
                self.assertEqual(runner.file_hash(p), runner.file_hash(out / p.relative_to(source)))
            second = runner.apply_dataset(source, out, reference, workers=2)
            self.assertEqual(second['resumed'], 12)
            (out / 'train/1_PB/image.png').write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError, 'resume identity'):
                runner.apply_dataset(source, out, reference, workers=2)
            self.assertFalse((out / '.normalizing.lock').exists())

    def test_crash_between_image_and_record_can_resume_without_overwrite(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            _, _, reference, source = self.fixture(root)
            out = root / 'output'
            runner.apply_dataset(source, out, reference, limit=4)
            record = out / '.records/train/1_PB/image.png.json'
            record.unlink()
            image = out / 'train/1_PB/image.png'
            before = image.stat().st_mtime_ns
            result = runner.apply_dataset(source, out, reference, limit=4)
            self.assertEqual(result['resumed'], 3)
            self.assertEqual(image.stat().st_mtime_ns, before)

    def test_rejects_shared_roots_changed_reference_and_preview_plan(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            _, _, reference, source = self.fixture(root)
            for out in [source, source / 'nested', root]:
                with self.assertRaisesRegex(ValueError, 'disjoint'):
                    runner.apply_dataset(source, out, reference)
            out = root / 'preview'
            runner.apply_dataset(source, out, reference, limit=4)
            self.assertEqual(len(list((out / 'train').rglob('*.png'))), 4)
            self.assertFalse((out / 'test').exists())
            with self.assertRaisesRegex(ValueError, 'plan mismatch'):
                runner.apply_dataset(source, out, reference)
            data = json.loads(reference.read_text())
            data['code'] = {}
            reference.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                runner.read_reference(reference)


if __name__ == '__main__':
    unittest.main()

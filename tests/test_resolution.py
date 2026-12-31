"""Resolution/data identity checks with CPU synthetic data and metadata only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from model_factory import build_model
from split_identity import partition_sha256, validate_partition_reference
import train

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'checkpoints_bach_whole_256_patient602020/split.json'
torch.set_num_threads(2)


class ResolutionIdentityTests(unittest.TestCase):
    def reference(self):
        return json.loads(REFERENCE.read_text(encoding='utf-8'))

    def test_only_input_size_can_change_in_partition_reference(self):
        reference = self.reference()
        changed = dict(reference, input_size=384)
        validate_partition_reference(changed, reference)
        self.assertEqual(partition_sha256(changed), partition_sha256(reference))
        for key, value in [('source_id', 'other'), ('patient_id', 'other'),
                           ('group_id', 'other'), ('label', 3), ('file', 'other.tif')]:
            bad = copy.deepcopy(changed)
            bad['train'][0][key] = value
            with self.assertRaises(ValueError):
                validate_partition_reference(bad, reference)
        bad = copy.deepcopy(changed)
        bad['assumptions'] = ['changed']
        with self.assertRaises(ValueError):
            validate_partition_reference(bad, reference)

    def test_partition_identity_still_rejects_cross_split_images_and_patients(self):
        for key in ('source_id', 'file', 'group_id', 'patient_id'):
            bad = self.reference()
            if key == 'patient_id':
                bad['train'][0][key] = 'patient-x'
                bad['val'][0][key] = 'patient-x'
            else:
                bad['val'][0][key] = bad['train'][0][key]
            with self.assertRaises(ValueError):
                partition_sha256(bad)

    def args(self, folder, extra=()):
        argv = ['train.py', '--data-layout', 'bach-whole', '--model-variant', 'fusion_se_identity',
                '--data-dir', str(ROOT/'ICIAR2018_BACH_Challenge'), '--num-classes', '4',
                '--input-size', '384', '--patient-map', str(ROOT/'data_metadata/bach_microscopy_patients.json'),
                '--unknown-patient-policy', 'singleton', '--val-ratio', '.2', '--test-ratio', '.2',
                '--split-seed', '0', '--partition-reference', str(REFERENCE), '--workers', '0',
                '--test-pred-file', str(folder/'test.csv'), '--ckpt-dir', str(folder), *extra]
        with patch('sys.argv', argv):
            return train.parse_args()

    def test_384_loader_preserves_every_image_and_patient_without_reading_pixels(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            folder = Path(temporary)
            args = self.args(folder)
            train.validate_model_args(args)
            loaders = train.get_dataloaders(args)
            actual = json.loads(Path(args.split_file).read_text(encoding='utf-8'))
            self.assertEqual(actual, dict(self.reference(), input_size=384))
            self.assertEqual([len(loader.dataset) for loader in loaders], [240, 80, 80])
            self.assertEqual(args.partition_sha256, partition_sha256(self.reference()))
            # The old exact-reference contract must not be weakened.
            other = self.args(folder, ['--partition-reference', '', '--split-reference', str(REFERENCE)])
            with self.assertRaises(ValueError):
                train.get_dataloaders(other)
            with self.assertRaises(ValueError):
                train.get_dataloaders(self.args(folder, ['--input-size', '256']))

    def test_two_reference_modes_cannot_be_combined(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
            args = self.args(Path(temporary), ['--split-reference', str(REFERENCE)])
            with patch.object(train, 'Logger') as logger, self.assertRaises(ValueError):
                train.run_training(args)
            logger.assert_not_called()

    def test_384_forward_uses_same_parameters_and_larger_spatial_grids(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity').eval()
        grids = {}
        hooks = [model.cnn.register_forward_hook(lambda m, i, o: grids.update(cnn=o.shape[-2:])),
                 model.fusion_conv.register_forward_pre_hook(lambda m, i: grids.update(fused=i[0].shape[-2:]))]
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 384, 384))
        for hook in hooks:
            hook.remove()
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertEqual(tuple(grids['cnn']), (24, 24))
        self.assertEqual(tuple(grids['fused']), (24, 24))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2168580)


if __name__ == '__main__':
    unittest.main()

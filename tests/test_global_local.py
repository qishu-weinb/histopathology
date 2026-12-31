"""CPU synthetic checks: view geometry, RNG, shared encoder and checkpointing."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from image_preprocessing import GlobalLocalTransform
from model_factory import build_model, model_metadata
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class GlobalLocalTests(unittest.TestCase):
    def test_first_view_and_augmentation_rng_match_original_pipeline(self):
        image = Image.fromarray(np.random.default_rng(5).integers(0, 256, (61, 83, 3), dtype=np.uint8))
        transform = transforms.Compose([transforms.Resize((32, 32)), transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(), transforms.RandomRotation((90, 90)),
            transforms.ColorJitter(brightness=.2, contrast=.2), transforms.ToTensor()])
        torch.manual_seed(10)
        baseline = transform(image)
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(10)
        views = GlobalLocalTransform(transform)(image)
        self.assertEqual(tuple(views.shape), (5, 3, 32, 32))
        torch.testing.assert_close(views[0], baseline, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_original_quadrants_preserve_order_and_odd_image_coverage(self):
        pixels = np.zeros((7, 9, 3), dtype=np.uint8)
        pixels[:3, :4] = [255, 0, 0]
        pixels[:3, 4:] = [0, 255, 0]
        pixels[3:, :4] = [0, 0, 255]
        pixels[3:, 4:] = [255, 255, 255]
        views = GlobalLocalTransform(transforms.Compose([
            transforms.Resize((16, 16)), transforms.ToTensor()]))(Image.fromarray(pixels))
        for index, rgb in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)], 1):
            torch.testing.assert_close(views[index].mean((1, 2)), torch.tensor(rgb, dtype=torch.float32))

    def test_shared_parameters_match_old_candidate_and_eval_aggregation(self):
        torch.manual_seed(6)
        baseline = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity')
        torch.manual_seed(6)
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_global_local').eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2168580)
        self.assertEqual(list(baseline.state_dict()), list(model.state_dict()))
        for name, tensor in baseline.state_dict().items():
            torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)
        x = torch.randn(2, 5, 3, 64, 64)
        with torch.no_grad():
            expected = model.fc(.5*model.encode_view(x[:, 0])+
                                .125*sum(model.encode_view(x[:, i]) for i in range(1, 5)))
            torch.testing.assert_close(model(x), expected)
            repeated = x[:, :1].expand(-1, 5, -1, -1, -1)
            baseline.eval()
            torch.testing.assert_close(model(repeated), baseline(x[:, 0]))

    def test_checkpoint_recompute_matches_gradients_and_updates_bn_only_once(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_global_local').train()
        reference = copy.deepcopy(model)
        reference.activation_checkpointing = False
        x = torch.randn(2, 5, 3, 64, 64)
        torch.manual_seed(71)
        actual = model(x)
        actual.square().sum().backward()
        actual_rng = torch.get_rng_state().clone()
        torch.manual_seed(71)
        expected = reference(x)
        expected.square().sum().backward()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(actual_rng, torch.get_rng_state()))
        for (name, param), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
            self.assertIsNotNone(param.grad, name)
            torch.testing.assert_close(param.grad, other.grad, rtol=2e-4, atol=1e-5, msg=name)
        for name, buffer in model.named_buffers():
            torch.testing.assert_close(buffer, dict(reference.named_buffers())[name], rtol=0, atol=0, msg=name)
        self.assertEqual(int(model.fusion_bn.num_batches_tracked), 5)

    def test_checkpoint_identity_and_invalid_input_are_rejected(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_global_local')
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 64, 64))
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            path = Path(tmp)/'best.pt'
            from argparse import Namespace
            train.save_checkpoint(path, model, None, None, 0, .9, Namespace(), full=False)
            train.load_checkpoint(path, model)
            baseline = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity')
            with self.assertRaises(ValueError):
                train.load_checkpoint(path, baseline)
            self.assertEqual(model_metadata(model)['effective_config']['input_views'], 5)

    def test_checkpoint_runs_with_cpu_mixed_precision(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_global_local').train()
        x = torch.randn(2, 5, 3, 64, 64)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.fc.weight.grad).all())
        self.assertEqual(int(model.fusion_bn.num_batches_tracked), 5)


if __name__ == '__main__':
    unittest.main()

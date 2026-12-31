"""CPU synthetic checks; no pathology data, downloads or training experiments."""
from argparse import Namespace
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from fusion_heads_model import GeM, HEAD_VARIANTS
from model import SqueezeNetSEMautoMobileViT
from model_factory import build_model, model_metadata
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class FusionHeadTests(unittest.TestCase):
    def test_gem_starts_at_average_with_finite_nonzero_parameter_gradient(self):
        pool = GeM()
        x = torch.tensor([[[[0., 1., 2., 7.]]]], requires_grad=True)
        actual = pool(x)
        torch.testing.assert_close(pool.p, torch.tensor(1.))
        torch.testing.assert_close(actual, x.mean((2, 3), keepdim=True), atol=1e-6, rtol=1e-6)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(pool.raw_p.grad.item(), 0)
        torch.testing.assert_close(x.grad[..., 1:], torch.full_like(x.grad[..., 1:], .25))

    def test_gem_matches_generalized_mean_and_emphasizes_large_responses(self):
        pool = GeM(p=3.)
        x = torch.tensor([[[[1., 2., 3., 10.]]]])
        result = pool(x)
        torch.testing.assert_close(result, x.pow(3).mean((2, 3), keepdim=True).pow(1/3))
        self.assertGreater(result.item(), x.mean().item())
        self.assertLess(result.item(), x.max().item())

    def test_gem_half_precision_large_values_zero_maps_and_gradients_are_finite(self):
        for raw in (-20., 20.):
            pool = GeM()
            with torch.no_grad():
                pool.raw_p.fill_(raw)
            x = torch.tensor([[[[0., .001, 1., 50000.]]], [[[0., 0., 0., 0.]]]],
                             dtype=torch.float16, requires_grad=True)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                y = pool(x)
            self.assertEqual(y.dtype, x.dtype)
            self.assertTrue(torch.isfinite(y).all())
            y.float().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(pool.raw_p.grad))

    def test_paired_parameters_random_stream_and_gem_initial_output(self):
        torch.manual_seed(19)
        baseline = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity').eval()
        rng = torch.get_rng_state().clone()
        x = torch.randn(2, 3, 64, 64)
        for variant in HEAD_VARIANTS:
            torch.manual_seed(19)
            model = build_model(num_classes=4, pretrained=False, model_variant=variant).eval()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for key, value in baseline.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            extra = 1 if variant == 'fusion_se_gem' else 0
            self.assertEqual(sum(p.numel() for p in model.parameters()), 2168580 + extra)
            if extra:
                with torch.no_grad():
                    torch.testing.assert_close(model(x), baseline(x), rtol=1e-5, atol=1e-6)

    def test_vector_head_matches_independent_vector_linear_math_without_interpolation(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_vector').eval()
        cnn, vit = torch.randn(2, 512, 4, 6), torch.randn(2, 320, 2, 3)
        vectors = torch.cat((cnn.mean((2, 3)), vit.mean((2, 3))), dim=1)
        projected = F.linear(vectors, model.fusion_conv.weight[..., 0, 0], model.fusion_conv.bias)
        normalized = F.batch_norm(projected, model.fusion_bn.running_mean,
                                  model.fusion_bn.running_var, model.fusion_bn.weight,
                                  model.fusion_bn.bias, training=False, eps=model.fusion_bn.eps)
        expected = model.fc(F.relu(normalized))
        with patch.object(model.cnn, 'forward', return_value=cnn), \
                patch.object(model.vit, 'forward_features', return_value=vit), \
                patch('model.F.interpolate', side_effect=AssertionError('No spatial alignment needed')):
            actual = model(torch.empty(2, 3, 64, 64))
        torch.testing.assert_close(actual, expected)

    def test_full_models_backpropagate_into_both_branches_and_roundtrip_optimizer(self):
        for variant in HEAD_VARIANTS:
            model = build_model(num_classes=4, pretrained=False, model_variant=variant)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            x, labels = torch.randn(2, 3, 64, 64), torch.tensor([0, 3])
            F.cross_entropy(model(x), labels).backward()
            for branch in (model.cnn, model.vit):
                gradients = [p.grad for p in branch.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
            optimizer.step()
            with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
                path = Path(tmp)/'last.pt'
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
                train.save_checkpoint(path, model, optimizer, scheduler, 3, .9,
                                      Namespace(model_variant=variant, seed=0, bach_split={'fixed': True}))
                restored = build_model(num_classes=4, pretrained=False, model_variant=variant)
                restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
                restored_scheduler = torch.optim.lr_scheduler.LambdaLR(restored_optimizer, lambda e: 1.0)
                train.load_checkpoint(path, restored, optimizer=restored_optimizer,
                                      scheduler=restored_scheduler,
                                      expected_seed=0, expected_split={'fixed': True})
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
                self.assertEqual(len(optimizer.state), len(restored_optimizer.state))
                if variant == 'fusion_se_gem':
                    torch.testing.assert_close(optimizer.state[model.gap.raw_p]['exp_avg'],
                                               restored_optimizer.state[restored.gap.raw_p]['exp_avg'])

    def test_checkpoint_identity_rejects_other_variant_and_changed_head_config(self):
        models = [build_model(num_classes=4, pretrained=False, model_variant=v)
                  for v in ('fusion_se_identity', *HEAD_VARIANTS)]
        for model in models:
            saved = dict(model_metadata(model), code_sha256=train.training_code_hashes())
            train.validate_checkpoint_model(model, saved)
            for other in models:
                if other is not model:
                    with self.assertRaises(ValueError):
                        train.validate_checkpoint_model(other, saved)
            with self.assertRaises(ValueError):
                train.validate_checkpoint_model(model, {**saved, 'effective_config': {}})
            with self.assertRaises(ValueError):
                train.validate_checkpoint_model(model, {**saved, 'code_sha256': {}})
        self.assertIn('fusion_heads_model.py', train.training_code_hashes())

    def test_old_candidate_route_still_matches_original_constructor(self):
        torch.manual_seed(4)
        old = SqueezeNetSEMautoMobileViT(num_classes=4, pretrained=False,
                                        initialization_profile='se_identity').eval()
        torch.manual_seed(4)
        routed = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity').eval()
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, routed.state_dict()[key], rtol=0, atol=0)
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(old(x), routed(x), rtol=0, atol=0)
        self.assertEqual(model_metadata(routed)['architecture_version'], 'fusion-init-v1')


if __name__ == '__main__':
    unittest.main()

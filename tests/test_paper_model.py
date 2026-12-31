"""CPU synthetic checks; never loads a dataset or pretrained weights."""
import unittest

import torch
from torch import nn

torch.set_num_threads(2)


class PaperBranchTests(unittest.TestCase):
    def test_branch_shapes_and_layers(self):
        from paper_model import PaperCNN, PaperGlobalBranch
        cnn, vit = PaperCNN().eval(), PaperGlobalBranch().eval()
        for side, spatial, tokens in [(128, 8, 64), (256, 16, 256)]:
            x = torch.randn(2, 3, side, side)
            with torch.no_grad():
                self.assertEqual(tuple(cnn.forward_features(x).shape), (2, 256, spatial, spatial))
                self.assertEqual(tuple(vit.forward_features(x).shape), (2, 96, spatial, spatial))
                self.assertEqual(tuple(vit.encode_tokens(x).shape), (2, tokens, 160))
                self.assertEqual(tuple(cnn(x).shape), (2, 256))
                self.assertEqual(tuple(vit(x).shape), (2, 256))
                self.assertTrue(torch.isfinite(vit(x)).all())
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in cnn.modules()), 19)
        self.assertEqual(sum(isinstance(m, nn.MaxPool2d) for m in cnn.modules()), 3)
        self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in cnn.modules()))
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in vit.modules()), 10)
        self.assertFalse(any(isinstance(m, nn.MaxPool2d) for m in vit.modules()))
        attention = [m for m in vit.modules() if isinstance(m, nn.MultiheadAttention)]
        self.assertEqual(len(attention), 2)
        self.assertTrue(all(m.num_heads == 4 and m.embed_dim == 160 for m in attention))
        self.assertIsNot(attention[0].in_proj_weight, attention[1].in_proj_weight)
        self.assertFalse(torch.equal(attention[0].in_proj_weight, attention[1].in_proj_weight))

    def test_non_square_tokens_are_dynamic(self):
        from paper_model import PaperCNN, PaperGlobalBranch
        x = torch.ones(1, 3, 128, 256)
        with torch.no_grad():
            self.assertEqual(tuple(PaperGlobalBranch().eval().encode_tokens(x).shape), (1, 128, 160))
            self.assertEqual(tuple(PaperCNN().eval()(x).shape), (1, 256))


class PaperFusionTests(unittest.TestCase):
    def make(self, variant):
        from model_factory import build_model
        torch.manual_seed(7)
        return build_model(num_classes=4, pretrained=False, fusion_dim=256,
                           dropout=0.3, model_variant=variant)

    def test_neutral_gate_matches_average_and_rng(self):
        avg = self.make('paper_avg').eval()
        rng = torch.get_rng_state().clone()
        aag = self.make('paper_aag').eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in avg.state_dict().items():
            torch.testing.assert_close(value, aag.state_dict()[key], rtol=0, atol=0)
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(avg(x), aag(x), rtol=0, atol=0)
            alpha = aag.gate_weights(x)
        self.assertEqual(tuple(alpha.shape), (2, 256))
        self.assertTrue(torch.equal(alpha, torch.full_like(alpha, 0.5)))

    def test_gate_formula_is_feature_wise(self):
        aag = self.make('paper_aag').eval()
        with torch.no_grad():
            aag.gate.net[-2].bias.copy_(torch.linspace(-2, 2, 256))
        c, t = torch.ones(2, 256), torch.zeros(2, 256)
        alpha = aag.gate(c, t)
        self.assertGreater(float((alpha[0, -1] - alpha[0, 0]).detach()), 0.5)
        torch.testing.assert_close(aag.fuse(c, t), alpha)
        self.assertTrue(((alpha > 0) & (alpha < 1)).all())

    def test_both_branches_and_gate_can_learn(self):
        aag = self.make('paper_aag').train()
        optimizer = torch.optim.SGD(aag.parameters(), lr=0.1)
        x, y = torch.randn(2, 3, 64, 64), torch.tensor([0, 3])
        for step in range(2):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(aag(x), y).backward()
            for module in [aag.cnn, aag.vit, aag.gate.net[-2]]:
                self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()
                                       if p.grad is not None), 0)
            if step:
                self.assertGreater(aag.gate.net[0].weight.grad.abs().sum().item(), 0)
            optimizer.step()

    def test_factory_preserves_legacy_and_rejects_false_pretraining(self):
        from model_factory import build_model, model_metadata, validate_legacy_entrypoint
        from model import SqueezeNetSEMautoMobileViT
        torch.manual_seed(3)
        old = SqueezeNetSEMautoMobileViT(num_classes=4, pretrained=False)
        rng = torch.get_rng_state().clone()
        torch.manual_seed(3)
        routed = build_model(num_classes=4, pretrained=False)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, routed.state_dict()[key], rtol=0, atol=0)
        for change in [{'pretrained': True}, {'fusion_dim': 512}, {'dropout': 0.5}, {'ordinal': True}]:
            kwargs = dict(num_classes=4, model_variant='paper_aag', pretrained=False,
                          fusion_dim=256, dropout=0.3)
            kwargs.update(change)
            with self.assertRaises(ValueError):
                build_model(**kwargs)
        metadata = model_metadata(self.make('paper_aag'))
        self.assertEqual(metadata['architecture_version'], 'paper256-v1')
        self.assertEqual(metadata['initialization'], 'random')
        self.assertEqual(metadata['effective_config']['cnn']['fire_count'], 6)
        with self.assertRaisesRegex(ValueError, 'train.py'):
            validate_legacy_entrypoint({'model_variant': 'paper_aag'}, 'export_model.py')
        validate_legacy_entrypoint({}, 'export_model.py')


if __name__ == '__main__':
    unittest.main()

"""Synthetic attention and recovery checks; no dataset training."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from cross_attention_model import CROSS_VARIANTS, CrossBranchBridge, CrossRead
from model_factory import build_model, model_metadata
import train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class CrossAttentionTests(unittest.TestCase):
    def test_attention_matches_manual_qkv_math_on_unequal_token_counts(self):
        read = CrossRead(6, 10, dim=8, heads=2)
        torch.nn.init.normal_(read.out.weight)
        q, source = torch.randn(2, 7, 6), torch.randn(2, 3, 10)
        split = lambda x: x.reshape(2, -1, 2, 4).transpose(1, 2)
        weights = (split(read.q(q)) @ split(read.k(source)).transpose(-2, -1) / 2).softmax(-1)
        expected = read.out((weights @ split(read.v(source))).transpose(1, 2).reshape(2, 7, 8))
        torch.testing.assert_close(read(q, source, capture=True), expected)
        self.assertTrue(0 <= read.diagnostics['normalized_entropy'] <= 1.000001)

    def test_zero_output_initialization_and_two_stage_gradients(self):
        torch.manual_seed(6)
        read = CrossRead(6, 10, dim=8, heads=2)
        optimizer = torch.optim.SGD(read.parameters(), lr=.1)
        query, source = torch.randn(2, 7, 6), torch.randn(2, 3, 10)
        target = torch.randn(2, 7, 6)
        output = read(query, source)
        self.assertEqual(output.count_nonzero().item(), 0)
        (output * target).sum().backward()
        self.assertGreater(read.out.weight.grad.norm().item(), 0)
        for layer in (read.q, read.k, read.v):
            self.assertEqual(layer.weight.grad.count_nonzero().item(), 0)
        optimizer.step(); optimizer.zero_grad()
        (read(query, source) * target).sum().backward()
        for layer in (read.q, read.k, read.v, read.out):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_synchronous_update_direction_and_batch_isolation(self):
        torch.manual_seed(8)
        bridge = CrossBranchBridge('fusion_ca_bidir', 6, 10, dim=8, heads=2)
        torch.nn.init.normal_(bridge.cnn_read.out.weight)
        torch.nn.init.normal_(bridge.vit_read.out.weight)
        cnn, vit = torch.randn(2, 6, 4, 6), torch.randn(2, 10, 2, 3)
        c, t = cnn.flatten(2).transpose(1, 2), vit.flatten(2).transpose(1, 2)
        cn, tn = bridge.cnn_norm(c), bridge.vit_norm(t)
        expected_c = (c + bridge.cnn_read(cn, tn)).transpose(1, 2).reshape_as(cnn)
        expected_t = (t + bridge.vit_read(tn, cn)).transpose(1, 2).reshape_as(vit)
        actual_c, actual_t = bridge(cnn, vit)
        torch.testing.assert_close(actual_c, expected_c)
        torch.testing.assert_close(actual_t, expected_t)
        altered = vit.clone(); altered[1] = torch.randn_like(altered[1])
        other_c, other_t = bridge(cnn, altered)
        torch.testing.assert_close(other_c[0], actual_c[0], rtol=0, atol=0)
        torch.testing.assert_close(other_t[0], actual_t[0], rtol=0, atol=0)
        self.assertFalse(torch.allclose(other_c[1], actual_c[1]))
        for variant, unchanged in (('fusion_ca_cnn', 1), ('fusion_ca_vit', 0)):
            single = CrossBranchBridge(variant, 6, 10, dim=8, heads=2)
            torch.testing.assert_close(single(cnn, vit)[unchanged], (cnn, vit)[unchanged], rtol=0, atol=0)

    def test_paired_parameters_rng_initial_outputs_and_direction_weights(self):
        torch.manual_seed(19)
        baseline = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity').eval()
        rng = torch.get_rng_state().clone()
        x = torch.randn(2, 3, 64, 64)
        models = {}
        for variant in CROSS_VARIANTS:
            torch.manual_seed(19)
            model = build_model(num_classes=4, pretrained=False, model_variant=variant).eval()
            models[variant] = model
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for key, value in baseline.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            extra = 214656 if variant == 'fusion_ca_bidir' else 108160
            self.assertEqual(sum(p.numel() for p in model.parameters()), 2168580 + extra)
            with torch.no_grad():
                torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)
        both = models['fusion_ca_bidir'].cross_attention
        for variant, name in (('fusion_ca_cnn', 'cnn_read'), ('fusion_ca_vit', 'vit_read')):
            a, b = getattr(models[variant].cross_attention, name), getattr(both, name)
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)

    def test_mixed_precision_nonzero_attention_is_finite_and_diagnostics_are_detached(self):
        bridge = CrossBranchBridge('fusion_ca_bidir', 6, 10, dim=8, heads=2)
        bridge.capture_diagnostics = True
        torch.nn.init.normal_(bridge.cnn_read.out.weight, std=.01)
        torch.nn.init.normal_(bridge.vit_read.out.weight, std=.01)
        cnn = (torch.randn(2, 6, 4, 6)*1000).requires_grad_()
        vit = (torch.randn(2, 10, 2, 3)*1000).requires_grad_()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            outputs = bridge(cnn, vit)
            loss = sum(o.float().square().mean() for o in outputs)
        loss.backward()
        for value in (*outputs, cnn.grad, vit.grad):
            self.assertTrue(torch.isfinite(value).all())
        stats = bridge.diagnostic_summary()
        self.assertEqual(set(stats), {'cnn_read', 'vit_read'})
        self.assertGreater(stats['cnn_read']['residual_ratio'], 0)
        self.assertGreater(stats['vit_read']['q_grad_norm'], 0)
        self.assertFalse(any('diagnostic' in k for k in bridge.state_dict()))

    def test_full_model_gradients_and_optimizer_resume(self):
        for variant in CROSS_VARIANTS:
            model = build_model(num_classes=4, pretrained=False, model_variant=variant)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            x, labels = torch.randn(2, 3, 64, 64), torch.tensor([0, 3])
            for _ in range(2):
                optimizer.zero_grad()
                F.cross_entropy(model(x), labels).backward()
                optimizer.step()
            for branch in (model.cnn, model.vit, model.cross_attention):
                grads = [p.grad for p in branch.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
            with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
                path = Path(tmp)/'last.pt'
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
                train.save_checkpoint(path, model, optimizer, scheduler, 3, .9,
                                      Namespace(model_variant=variant, seed=0, bach_split={'fixed': True}))
                restored = build_model(num_classes=4, pretrained=False, model_variant=variant)
                opt = torch.optim.AdamW(restored.parameters(), lr=1e-4)
                restored_scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
                train.load_checkpoint(path, restored, optimizer=opt, scheduler=restored_scheduler,
                                      expected_seed=0, expected_split={'fixed': True})
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
                for (name, p), (other_name, rp) in zip(model.named_parameters(), restored.named_parameters()):
                    self.assertEqual(name, other_name)
                    if name.startswith('cross_attention.'):
                        torch.testing.assert_close(optimizer.state[p]['exp_avg'], opt.state[rp]['exp_avg'], rtol=0, atol=0)

    def test_checkpoint_rejects_other_direction_config_and_source(self):
        models = [build_model(num_classes=4, pretrained=False, model_variant=v) for v in CROSS_VARIANTS]
        for model in models:
            saved = dict(model_metadata(model), code_sha256=train.training_code_hashes())
            train.validate_checkpoint_model(model, saved)
            for other in models:
                if other is not model:
                    with self.assertRaises(ValueError): train.validate_checkpoint_model(other, saved)
            for key in ('effective_config', 'code_sha256'):
                with self.assertRaises(ValueError): train.validate_checkpoint_model(model, {**saved, key: {}})
        self.assertIn('cross_attention_model.py', train.training_code_hashes())

    def test_invalid_head_geometry_is_rejected(self):
        with self.assertRaises(ValueError): CrossRead(6, 10, dim=7, heads=2)
        with self.assertRaises(ValueError): CrossBranchBridge('unknown')


if __name__ == '__main__': unittest.main()

"""CPU synthetic checks for corrected initialization; no dataset experiments."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torchvision import models

from model import SqueezeNetSEMauto, SqueezeNetSEMautoMobileViT
from model_factory import build_model, model_metadata
from train import load_checkpoint, save_checkpoint
import train

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]


class FusionInitializationTests(unittest.TestCase):
    def reference(self):
        ref = models.squeezenet1_0(weights=None)
        with torch.no_grad():
            ref.features[0].weight.fill_(0.03)
            ref.features[0].bias.fill_(0.17)
        return ref

    def test_corrected_transfer_includes_conv1_bias_and_all_fire_convolutions(self):
        ref = self.reference()
        with patch.object(models, 'squeezenet1_0', return_value=ref):
            cnn = SqueezeNetSEMauto(initialization_profile='fixed')
            report = cnn.load_imagenet_pretrained()
        torch.testing.assert_close(cnn.conv1.bias, ref.features[0].bias)
        torch.testing.assert_close(cnn.conv1.weight, ref.features[0].weight[:, :, 2:5, 2:5])
        torch.testing.assert_close(cnn.fire9_fire.expand3x3.weight, ref.features[12].expand3x3.weight)
        self.assertEqual(report['fire_convolutions_loaded'], 24)
        self.assertTrue(report['conv1_bias_loaded'])

    def test_corrected_pretraining_cannot_silently_fall_back_to_random(self):
        cnn = SqueezeNetSEMauto(initialization_profile='fixed')
        with patch.object(models, 'squeezenet1_0', side_effect=OSError('missing cached weights')):
            with self.assertRaisesRegex(RuntimeError, '预训练|pretrain'):
                cnn.load_imagenet_pretrained()

    def test_incomplete_fire_transfer_is_rejected(self):
        ref = self.reference()
        ref.features[3].expand1x1 = torch.nn.Conv2d(16, 63, 1)
        cnn = SqueezeNetSEMauto(initialization_profile='fixed')
        with patch.object(models, 'squeezenet1_0', return_value=ref):
            with self.assertRaisesRegex(RuntimeError, '不完整'):
                cnn.load_imagenet_pretrained()

    def test_identity_se_starts_as_identity_and_can_learn(self):
        ref = self.reference()
        for profile, scale in [('fixed', 0.5), ('se_identity', 1.0)]:
            cnn = SqueezeNetSEMauto(initialization_profile=profile)
            with patch.object(models, 'squeezenet1_0', return_value=ref):
                cnn.load_imagenet_pretrained()
            for name in ('fire2', 'fire3', 'fire4', 'fire5', 'fire6', 'fire7', 'fire8', 'fire9'):
                se = getattr(cnn, name + '_se')
                channels = se.fc[-2].out_features
                x = torch.ones(2, channels, 2, 2, requires_grad=True)
                torch.testing.assert_close(se(x), x * scale, rtol=0, atol=0)
                se(x).sum().backward()
                self.assertGreater(se.fc[-2].bias.grad.abs().sum().item(), 0)

    def test_channel_detection_preserves_batchnorm_statistics_and_modes(self):
        model = SqueezeNetSEMautoMobileViT(pretrained=False, initialization_profile='fixed')
        model.vit.train()
        next(module for module in model.vit.modules() if isinstance(module, torch.nn.BatchNorm2d)).eval()
        state = {name: value.clone() for name, value in model.vit.state_dict().items()}
        modes = [module.training for module in model.vit.modules()]
        # Exercise the safe probing fallback as well as the metadata fast path.
        for features in (model.vit.num_features, None):
            with patch.object(model.vit, 'num_features', features):
                self.assertEqual(model._detect_vit_channels('mobilevit_xxs'), 320)
            self.assertEqual(modes, [module.training for module in model.vit.modules()])
            for name, value in model.vit.state_dict().items():
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    def test_corrected_models_do_not_probe_batchnorm_during_construction(self):
        model = build_model(num_classes=4, pretrained=False, model_variant='fusion_fixed')
        counters = [value.item() for name, value in model.vit.state_dict().items()
                    if name.endswith('num_batches_tracked')]
        self.assertTrue(counters)
        self.assertEqual(set(counters), {0})

    def test_se_comparison_preserves_initial_parameters_and_random_stream(self):
        torch.manual_seed(11)
        fixed = build_model(num_classes=4, pretrained=False, model_variant='fusion_fixed')
        rng = torch.get_rng_state().clone()
        torch.manual_seed(11)
        identity = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in fixed.state_dict().items():
            torch.testing.assert_close(value, identity.state_dict()[name], rtol=0, atol=0)

    def test_new_checkpoint_rejects_changed_profile_code_and_legacy_entrypoint(self):
        from model_factory import validate_legacy_entrypoint
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as folder:
            path = Path(folder)/'last.pt'
            model = build_model(num_classes=4, pretrained=False, model_variant='fusion_fixed')
            optimizer = torch.optim.AdamW(model.parameters())
            args = Namespace(model_variant='fusion_fixed', seed=0, bach_split={'fixed': True})
            save_checkpoint(path, model, optimizer, None, 2, .8, args)
            saved = torch.load(path, map_location='cpu', weights_only=False)
            self.assertEqual(saved['args']['architecture_version'], 'fusion-init-v1')
            load_checkpoint(path, model, expected_seed=0, expected_split={'fixed': True})
            changed = build_model(num_classes=4, pretrained=False, model_variant='fusion_se_identity')
            with self.assertRaises(ValueError):
                load_checkpoint(path, changed)
            with self.assertRaises(ValueError):
                load_checkpoint(path, model, expected_seed=1)
            for key, value in [('effective_config', {}), ('code_sha256', {})]:
                bad = {**saved, 'args': {**saved['args'], key: value}}
                torch.save(bad, path)
                with self.assertRaises(ValueError):
                    load_checkpoint(path, model)
            with self.assertRaisesRegex(ValueError, 'train.py'):
                validate_legacy_entrypoint(saved['args'], 'export')
            self.assertNotEqual(model_metadata(model), model_metadata(changed))

    def test_resume_and_evaluate_reuse_weights_without_loading_imagenet_again(self):
        for variant in ('fusion_fixed', 'fusion_se_identity', 'fusion_se_vector', 'fusion_se_gem',
                        'fusion_ca_cnn', 'fusion_ca_vit', 'fusion_ca_bidir'):
            for evaluate_only in (False, True):
                with self.subTest(variant=variant, evaluate_only=evaluate_only), \
                        tempfile.TemporaryDirectory(dir=ROOT/'tests') as temporary:
                    folder = Path(temporary)
                    model = build_model(num_classes=4, pretrained=False, model_variant=variant)
                    vit_ids = {id(p) for p in model.vit.parameters()}
                    optimizer = torch.optim.AdamW([
                        {'params': [p for p in model.parameters() if id(p) not in vit_ids]},
                        {'params': model.vit.parameters()}])
                    saved = Namespace(model_variant=variant, seed=0, bach_split={'fixed': True},
                                      training_seconds=123., peak_cuda_memory_allocated_bytes=456,
                                      pretrained_report={'conv1_bias_loaded': True})
                    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)
                    save_checkpoint(folder/'last.pt', model, optimizer, scheduler, 49, .8, saved)
                    save_checkpoint(folder/'best.pt', model, optimizer, None, 22, .8, saved, full=False)
                    extra = ['--evaluate-only', '--resume', 'none'] if evaluate_only else []
                    with patch('sys.argv', ['train.py', '--model-variant', variant,
                            '--data-layout', 'bach-whole', '--num-classes', '4', '--input-size', '64',
                            '--device', 'cpu', '--workers', '0', '--epochs', '50', '--validation-only',
                            '--class-weights', 'none', '--ema-decay', '0', '--no-amp', '--no-tta',
                            '--ckpt-dir', str(folder), '--log-file', str(folder/'train.log'),
                            '--metrics-file', str(folder/'metrics.csv'), '--pred-file', str(folder/'val.csv'), *extra]):
                        args = train.parse_args()
                    def synthetic_data(options):
                        options.class_names = {i: str(i) for i in range(4)}
                        options.class_labels = list(options.class_names.values())
                        options.val_pids = ['v0', 'v1', 'v2', 'v3']
                        options.bach_split = {'fixed': True}
                        options.split_file = str(folder/'split.json')
                        (folder/'split.json').write_text('{}')
                        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
                            torch.randn(4, 3, 64, 64), torch.arange(4)), batch_size=4)
                        return loader, loader, None
                    with patch.object(train, 'get_dataloaders', side_effect=synthetic_data), \
                            patch.object(train, 'train_one_epoch') as epoch, \
                            patch.object(SqueezeNetSEMauto, 'load_imagenet_pretrained',
                                         side_effect=AssertionError('resume must not reload pretraining')), \
                            contextlib.redirect_stdout(io.StringIO()):
                        train.run_training(args)
                        epoch.assert_not_called()
                    summary = json.loads((folder/'validation_summary.json').read_text())
                    self.assertEqual(summary['training_seconds'], 123.)
                    self.assertEqual(summary['pretrained_report'], {'conv1_bias_loaded': True})
                    self.assertFalse(summary['test_evaluated'])
                    if not evaluate_only:
                        self.assertEqual(summary['epochs_completed'], 50)


if __name__ == '__main__':
    unittest.main()

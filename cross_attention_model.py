"""Residual cross-branch attention on native spatial grids."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import SqueezeNetSEMautoMobileViT


CROSS_VARIANTS = ('fusion_ca_cnn', 'fusion_ca_vit', 'fusion_ca_bidir')


class CrossRead(nn.Module):
    """Queries retain their positions; keys/values come from the other branch."""
    def __init__(self, query_channels, source_channels, dim=64, heads=2):
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError('Attention dimension must be positive and divisible by heads.')
        self.dim, self.heads = dim, heads
        self.q = nn.Linear(query_channels, dim, bias=False)
        self.k = nn.Linear(source_channels, dim, bias=False)
        self.v = nn.Linear(source_channels, dim, bias=False)
        self.out = nn.Linear(dim, query_channels, bias=False)
        nn.init.zeros_(self.out.weight)
        self.diagnostics = {}

    def forward(self, query, source, capture=False):
        batch, count, _ = query.shape
        if source.shape[0] != batch:
            raise ValueError('Both branches must contain the same paired samples.')
        def split(x):
            return x.reshape(batch, -1, self.heads, self.dim // self.heads).transpose(1, 2)
        q, k, v = split(self.q(query)), split(self.k(source)), split(self.v(source))
        # Both products and softmax stay FP32 under AMP. No dropout or RNG use.
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-2, -1) / math.sqrt(q.shape[-1])
            weights = scores.softmax(dim=-1)
            read = weights @ v.float()
            if capture:
                with torch.no_grad():
                    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1)
                    self.diagnostics = {'normalized_entropy': float(
                        entropy.mean() / max(math.log(source.shape[1]), 1e-12))}
        read = read.transpose(1, 2).reshape(batch, count, self.dim).to(q.dtype)
        return self.out(read)


class CrossBranchBridge(nn.Module):
    def __init__(self, direction, cnn_channels=512, vit_channels=320, dim=64, heads=2):
        super().__init__()
        if direction not in CROSS_VARIANTS:
            raise ValueError(f'Unknown attention direction: {direction}')
        self.cnn_norm = nn.LayerNorm(cnn_channels)
        self.vit_norm = nn.LayerNorm(vit_channels)
        # Isolated RNG scopes make each direction identically initialized
        # in its single-direction and bidirectional counterparts.
        if direction in ('fusion_ca_cnn', 'fusion_ca_bidir'):
            with torch.random.fork_rng(devices=[]):
                self.cnn_read = CrossRead(cnn_channels, vit_channels, dim, heads)
        if direction in ('fusion_ca_vit', 'fusion_ca_bidir'):
            with torch.random.fork_rng(devices=[]):
                self.vit_read = CrossRead(vit_channels, cnn_channels, dim, heads)
        self.capture_diagnostics = False
        self.diagnostics = {}

    def forward(self, cnn, vit):
        c, t = cnn.flatten(2).transpose(1, 2), vit.flatten(2).transpose(1, 2)
        cn, tn = self.cnn_norm(c), self.vit_norm(t)
        outputs = []
        for name, original, query, source, shape in (
                ('cnn_read', c, cn, tn, cnn.shape), ('vit_read', t, tn, cn, vit.shape)):
            reader = getattr(self, name, None)
            if reader is None:
                updated = original
            else:
                delta = reader(query, source, self.capture_diagnostics)
                updated = original + delta
                if self.capture_diagnostics:
                    with torch.no_grad():
                        self.diagnostics[name] = dict(reader.diagnostics,
                            residual_ratio=float(delta.float().norm() / original.float().norm().clamp_min(1e-12)))
            outputs.append(updated.transpose(1, 2).reshape(shape))
        return tuple(outputs)

    def diagnostic_summary(self):
        """Called after optimizer.step, when AMP gradients have been unscaled."""
        result = {}
        for name, stats in self.diagnostics.items():
            reader = getattr(self, name)
            result[name] = dict(stats)
            for projection in ('q', 'k', 'v', 'out'):
                weight = getattr(reader, projection).weight
                result[name][projection + '_weight_norm'] = float(weight.detach().float().norm())
                result[name][projection + '_grad_norm'] = (
                    None if weight.grad is None else float(weight.grad.detach().float().norm()))
        return result


class CrossAttentionFusion(SqueezeNetSEMautoMobileViT):
    architecture_version = 'fusion-cross-attention-v1'

    def __init__(self, num_classes=4, fusion_dim=512, dropout=0.5, se_ratio=32,
                 pretrained=True, vit_variant='mobilevit_xxs', model_variant='fusion_ca_cnn'):
        if model_variant not in CROSS_VARIANTS:
            raise ValueError(f'Unknown attention variant: {model_variant}')
        super().__init__(num_classes=num_classes, fusion_dim=fusion_dim, dropout=dropout,
                         se_ratio=se_ratio, pretrained=pretrained, vit_variant=vit_variant,
                         model_variant='fusion', initialization_profile='se_identity')
        self.model_variant = model_variant
        with torch.random.fork_rng(devices=[]):
            self.cross_attention = CrossBranchBridge(model_variant, self.cnn.out_channels, self.vit.num_features)
        self.initialization_config = {
            'num_classes': num_classes, 'fusion_dim': fusion_dim, 'dropout': dropout,
            'se_ratio': se_ratio, 'vit_variant': vit_variant,
            'initialization_profile': 'se_identity', 'se_scale': 2.0,
            'conv1_bias_transfer': True, 'channel_detection': 'metadata_or_eval',
            'strict_pretrained': True, 'fusion': 'residual_cross_then_spatial_concat',
            'head_pool': 'gap', 'cross_attention': {
                'direction': model_variant, 'dim': 64, 'heads': 2,
                'bias': False, 'normalization': 'per_token_layernorm',
                'update': 'simultaneous_native_grids', 'output_init': 'zero',
                'attention_math': 'fp32_scores_softmax_values', 'attention_dropout': 0.0,
                'ffn': False, 'position_encoding': False, 'learnable_gate': False,
                'direction_rng': 'isolated_same_start', 'diagnostics': 'first_train_batch_each_epoch',
            },
        }

    def forward(self, x):
        cnn, vit = self.cross_attention(self.cnn(x), self.vit.forward_features(x))
        if cnn.shape[2:] != vit.shape[2:]:
            vit = F.interpolate(vit, size=cnn.shape[2:], mode='bilinear', align_corners=False)
        features = self.fusion_act(self.fusion_bn(self.fusion_conv(torch.cat((cnn, vit), dim=1))))
        return self.fc(self.dropout(self.gap(features).flatten(1)))

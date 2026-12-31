"""Two isolated head ablations; the pretrained encoders remain unchanged."""
import math

import torch
from torch import nn

from model import SqueezeNetSEMautoMobileViT


HEAD_VARIANTS = ('fusion_se_vector', 'fusion_se_gem')


class GeM(nn.Module):
    """Scalar generalized mean on nonnegative post-ReLU features.

    p starts at 1 (GAP up to epsilon). A sigmoid keeps p in (0.5, 6).
    FP32 log-space reduction avoids half-precision power overflow under AMP.
    """
    def __init__(self, p=1.0, eps=1e-6):
        super().__init__()
        if not 0.5 < p < 6.0 or eps <= 0:
            raise ValueError('GeM requires 0.5 < p < 6 and positive epsilon.')
        fraction = (p - 0.5) / 5.5
        self.raw_p = nn.Parameter(torch.tensor(math.log(fraction / (1 - fraction))))
        self.eps = eps

    @property
    def p(self):
        return 0.5 + 5.5 * self.raw_p.sigmoid()

    def forward(self, x):
        dtype = x.dtype
        values = x.float().clamp_min(self.eps).log()
        p = self.p.float()
        count = x.shape[-2] * x.shape[-1]
        result = ((torch.logsumexp(values * p, dim=(-2, -1), keepdim=True)
                   - math.log(count)) / p).exp()
        return result.to(dtype)


class FusionHeadAblation(SqueezeNetSEMautoMobileViT):
    architecture_version = 'fusion-head-v1'

    def __init__(self, num_classes=4, fusion_dim=512, dropout=0.5,
                 se_ratio=32, pretrained=True, vit_variant='mobilevit_xxs',
                 model_variant='fusion_se_vector'):
        if model_variant not in HEAD_VARIANTS:
            raise ValueError(f'Unknown head variant: {model_variant}')
        super().__init__(num_classes=num_classes, fusion_dim=fusion_dim,
                         dropout=dropout, se_ratio=se_ratio, pretrained=pretrained,
                         vit_variant=vit_variant, model_variant='fusion',
                         initialization_profile='se_identity')
        self.model_variant = model_variant
        self.initialization_config = {
            'num_classes': num_classes, 'fusion_dim': fusion_dim, 'dropout': dropout,
            'se_ratio': se_ratio, 'vit_variant': vit_variant,
            'initialization_profile': 'se_identity', 'se_scale': 2.0,
            'conv1_bias_transfer': True, 'channel_detection': 'metadata_or_eval',
            'strict_pretrained': True,
            'fusion': 'independent_gap_then_concat' if model_variant == 'fusion_se_vector'
                      else 'spatial_concat',
            'projection': 'conv1x1_bn2d_relu',
            'head_pool': 'gem' if model_variant == 'fusion_se_gem' else 'gap',
        }
        if model_variant == 'fusion_se_gem':
            # No random initialization: paired encoders/head and RNG are retained.
            self.gap = GeM()
            self.initialization_config['gem'] = {
                'initial_p': 1.0, 'p_bounds': [0.5, 6.0], 'eps': 1e-6,
                'shared_across_channels': True, 'reduction': 'fp32_logsumexp',
            }

    def forward(self, x):
        if self.model_variant == 'fusion_se_gem':
            return super().forward(x)
        cnn = self.cnn(x).mean((2, 3), keepdim=True)
        vit = self.vit.forward_features(x).mean((2, 3), keepdim=True)
        # On a 1x1 map Conv2d is an ordinary vector projection. Retaining it
        # preserves every initialized parameter and its optimizer registration.
        # BN now sees B samples rather than B*H*W: part of this head strategy.
        features = self.fusion_act(self.fusion_bn(self.fusion_conv(
            torch.cat((cnn, vit), dim=1))))
        return self.fc(self.dropout(features.flatten(1)))

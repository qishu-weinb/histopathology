"""Shared pretrained encoder for one global view and four source-image crops."""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model import SqueezeNetSEMautoMobileViT


@contextmanager
def recompute_without_bn_updates(module):
    """Keep training batch statistics, but do not update running buffers twice."""
    batch_norms = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
                   and m.training and m.track_running_stats]
    saved = [(m, m.momentum, m.num_batches_tracked.clone()) for m in batch_norms]
    try:
        for m, _, _ in saved:
            m.momentum = 0.
        yield
    finally:
        for m, momentum, tracked in saved:
            m.momentum = momentum
            m.num_batches_tracked.copy_(tracked)


class GlobalLocalFusion(SqueezeNetSEMautoMobileViT):
    def __init__(self, num_classes=4, fusion_dim=512, dropout=.5, se_ratio=32,
                 pretrained=True, vit_variant='mobilevit_xxs'):
        super().__init__(num_classes=num_classes, fusion_dim=fusion_dim, dropout=dropout,
                         se_ratio=se_ratio, pretrained=pretrained, vit_variant=vit_variant,
                         model_variant='fusion', initialization_profile='se_identity')
        self.model_variant = 'fusion_se_global_local'
        self.architecture_version = 'fusion-global-local-v1'
        self.activation_checkpointing = True
        self.initialization_config = {
            'num_classes': num_classes, 'fusion_dim': fusion_dim, 'dropout': dropout,
            'se_ratio': se_ratio, 'vit_variant': vit_variant,
            'initialization_profile': 'se_identity', 'se_scale': 2.,
            'conv1_bias_transfer': True, 'channel_detection': 'metadata_or_eval',
            'strict_pretrained': True, 'input_views': 5, 'local_grid': [2, 2],
            'global_weight': .5, 'local_weight_each': .125,
            'activation_checkpointing': 'nonreentrant_bn_recompute_no_update'}

    def encode_view(self, x):
        cnn = self.cnn(x)
        vit = self.vit.forward_features(x)
        if vit.shape[2:] != cnn.shape[2:]:
            vit = F.interpolate(vit, size=cnn.shape[2:], mode='bilinear', align_corners=False)
        features = self.fusion_act(self.fusion_bn(self.fusion_conv(torch.cat([cnn, vit], dim=1))))
        return self.gap(features).flatten(1)

    def checkpoint_contexts(self):
        return nullcontext(), recompute_without_bn_updates(self)

    def forward(self, views):
        if views.ndim != 5 or views.shape[1] != 5 or views.shape[2] != 3:
            raise ValueError('Global/local model requires [batch, 5, 3, height, width].')
        features = []
        for index in range(5):
            image = views[:, index]
            if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
                features.append(checkpoint(self.encode_view, image, use_reentrant=False,
                                           context_fn=self.checkpoint_contexts))
            else:
                features.append(self.encode_view(image))
        combined = .5*features[0]+.125*torch.stack(features[1:]).sum(0)
        return self.fc(self.dropout(combined))

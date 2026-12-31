"""Paper-inspired branches; explicit project choices, not an exact reproduction.

See .scratch/paper-adaptive-fusion/spec.md for the fixed layer configuration.
No pretrained initialization, position embeddings, SE or spatial fusion.
"""
import torch
from torch import nn

from model import Fire


class PaperCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.fire2 = Fire(32, 16, 64)
        self.fire3 = Fire(128, 16, 64)
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)
        self.fire4 = Fire(128, 32, 128)
        self.fire5 = Fire(256, 32, 128)
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)
        self.fire6 = Fire(256, 32, 128)
        self.fire7 = Fire(256, 32, 128)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(nn.Linear(256, 256), nn.ReLU())

    def forward_features(self, x):
        x = self.pool1(self.stem(x))
        x = self.pool2(self.fire3(self.fire2(x)))
        x = self.pool3(self.fire5(self.fire4(x)))
        return self.fire7(self.fire6(x))

    def forward(self, x):
        return self.projection(self.gap(self.forward_features(x)).flatten(1))


class MBConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden = 3 * in_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.SiLU(),
            nn.Conv2d(hidden, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x):
        return self.net(x)


class PaperGlobalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(16), nn.SiLU())
        self.blocks = nn.Sequential(MBConv(16, 24), MBConv(24, 48), MBConv(48, 96))
        self.token_projection = nn.Linear(96, 160)
        # Construct separately: TransformerEncoder cloning would initialize both alike.
        self.encoders = nn.ModuleList([
            nn.TransformerEncoderLayer(160, 4, dim_feedforward=320, dropout=0.0,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(2)])
        self.projection = nn.Sequential(nn.Linear(160, 256), nn.ReLU())

    def forward_features(self, x):
        return self.blocks(self.stem(x))

    def encode_tokens(self, x):
        tokens = self.token_projection(self.forward_features(x).flatten(2).transpose(1, 2))
        for encoder in self.encoders:
            tokens = encoder(tokens)
        return tokens

    def forward(self, x):
        return self.projection(self.encode_tokens(x).mean(dim=1))


class AdaptiveAttentionGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, 256), nn.Sigmoid())
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, c, t):
        return self.net(torch.cat((c, t), dim=1))


class PaperInspiredFusion(nn.Module):
    architecture_version = 'paper256-v1'

    def __init__(self, num_classes=4, model_variant='paper_aag', dropout=0.3):
        super().__init__()
        if model_variant not in ('paper_avg', 'paper_aag') or dropout != 0.3:
            raise ValueError('论文参考模型要求 paper_avg/paper_aag 和 dropout=0.3。')
        self.model_variant = model_variant
        self.num_classes = num_classes
        self.cnn = PaperCNN()
        self.vit = PaperGlobalBranch()
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Dropout(dropout),
                                        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(128, num_classes))
        self.gate = None
        if model_variant == 'paper_aag':
            with torch.random.fork_rng(devices=[]):
                self.gate = AdaptiveAttentionGate()

    def fuse(self, c, t):
        alpha = self.gate(c, t) if self.gate is not None else 0.5
        return alpha * c + (1 - alpha) * t

    def gate_weights(self, x):
        c, t = self.cnn(x), self.vit(x)
        return self.gate(c, t) if self.gate is not None else torch.full_like(c, 0.5)

    def forward(self, x):
        return self.classifier(self.fuse(self.cnn(x), self.vit(x)))

    def effective_config(self):
        return {
            'num_classes': self.num_classes, 'embedding_dim': 256,
            'cnn': {'stem': [3, 32, 3, 2, 1], 'fire_count': 6,
                    'squeeze': [16, 16, 32, 32, 32, 32],
                    'expand_per_path': [64, 64, 128, 128, 128, 128],
                    'pool_after': ['stem', 'fire3', 'fire5'], 'pool': [3, 2, 1],
                    'se': False, 'batch_norm': False, 'activation': 'relu'},
            'vit': {'stem': [3, 16, 3, 2, 1], 'channels': [16, 24, 48, 96],
                    'expansion': 3, 'block_stride': 2, 'batch_norm': True,
                    'activation': 'silu', 'token_dim': 160, 'depth': 2, 'heads': 4,
                    'ffn_dim': 320, 'ffn_activation': 'gelu', 'pre_norm': True,
                    'dropout': 0.0, 'position_encoding': False, 'cls_token': False},
            'fusion': {'mode': self.model_variant, 'gate_hidden': 256,
                       'gate_dropout': 0.1, 'neutral_initialization': 0.5},
            'classifier': {'layer_norm': True, 'hidden': 128, 'dropout': [0.3, 0.2]},
        }

# -*- coding: utf-8 -*-
"""乳腺癌病理图像分类 —— 复合模型定义

架构：SqueezeNetSEMauto 分支 + MobileViT-XXS 分支。

融合策略（严格按需求，融合阶段不引入任何注意力机制 SE/CBAM 等）：
    通道拼接 -> 1x1 卷积降维 -> BatchNorm+ReLU -> 全局平均池化 -> 全连接分类
    （SE 仅存在于 CNN 分支内部，来自参考实现的原始结构）

依赖：torch, torchvision, timm
    pip install torch torchvision timm
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# timm 中各 MobileViT 变体最终特征图的通道数（用于稳健回退，避免硬编码失败）
_MOBILENETVIT_FEAT_CH = {
    "mobilevit_xxs": 320,
    "mobilevit_xs": 384,
    "mobilevit_s": 640,
}


class Fire(nn.Module):
    """SqueezeNet 的 fire module（与参考实现一致：卷积 + ReLU，无 BatchNorm）。

    squeeze 1x1 -> (expand 1x1 与 expand 3x3 并行) -> 通道拼接。
    """

    def __init__(self, in_channels, squeeze_channels, expand_channels,
                 use_bypass=False):
        super().__init__()
        self.use_bypass = use_bypass
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.squeeze_act = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand_channels,
                                   kernel_size=1)
        self.expand1x1_act = nn.ReLU(inplace=True)
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand_channels,
                                   kernel_size=3, padding=1)
        self.expand3x3_act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x if self.use_bypass else None
        s = self.squeeze_act(self.squeeze(x))
        e1 = self.expand1x1_act(self.expand1x1(s))
        e3 = self.expand3x3_act(self.expand3x3(s))
        out = torch.cat([e1, e3], dim=1)  # 通道数 = 2 * expand_channels
        if self.use_bypass:
            # 本架构中相邻 fire 通道数一致，bypass 可直接相加
            out = out + identity
        return out


class SELayer(nn.Module):
    """Squeeze-and-Excitation（仅 CNN 分支内部，参考实现自带）。

    参考实现默认 ratio=32，由 GlobalAveragePooling -> FC(relu) -> FC(sigmoid) -> 逐通道缩放。
    """

    def __init__(self, channels, ratio=32):
        super().__init__()
        reduced = max(1, channels // ratio)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        # 全局平均池化
        y = x.mean(dim=(2, 3)).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SqueezeNetSEMauto(nn.Module):
    """SqueezeNetSEMauto 特征提取分支（PyTorch 重写自 Keras 参考实现）。

    按参考实现 SqueezeNetSEAutoModel 的默认 NAS 超参固化为确定结构：
      compression=1.0, num_fire=2, num_fire_2=2, pooling=max,
      SE 在每个 fire 之后全部开启、ratio=32, bypass 关闭。

    输入 224x224x3 -> 输出 (B, 512, 14, 14)。
    """

    def __init__(self, compression=1.0, se_ratio=32, use_bypass=False):
        super().__init__()
        c = lambda ch: int(round(ch * compression))  # compression 固定为 1.0

        self.conv1 = nn.Conv2d(3, c(96), kernel_size=3, stride=2, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, padding=1)

        def _block(name, in_ch, squeeze):
            """fire 模块 + 其后的 SE 层，返回输出通道数（= 8 * squeeze）。"""
            expand = c(4 * squeeze)
            fire = Fire(in_ch, c(squeeze), expand, use_bypass=use_bypass)
            se = SELayer(expand * 2, ratio=se_ratio)
            setattr(self, f"{name}_fire", fire)
            setattr(self, f"{name}_se", se)
            return expand * 2

        ch = _block("fire2", c(96), 16)   # -> 128
        ch = _block("fire3", ch, 16)      # -> 128
        self.maxpool2 = nn.MaxPool2d(3, stride=2, padding=1)
        ch = _block("fire4", ch, 32)      # -> 256
        ch = _block("fire5", ch, 32)      # -> 256
        self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)
        ch = _block("fire6", ch, 48)      # -> 384
        ch = _block("fire7", ch, 48)      # -> 384
        ch = _block("fire8", ch, 64)      # -> 512
        ch = _block("fire9", ch, 64)      # -> 512

        self.out_channels = ch            # 512

    def forward(self, x):
        x = self.relu1(self.conv1(x))     # 224 -> 112
        x = self.maxpool1(x)              # 112 -> 56
        x = self.fire2_se(self.fire2_fire(x))
        x = self.fire3_se(self.fire3_fire(x))
        x = self.maxpool2(x)              # 56 -> 28
        x = self.fire4_se(self.fire4_fire(x))
        x = self.fire5_se(self.fire5_fire(x))
        x = self.maxpool3(x)              # 28 -> 14
        x = self.fire6_se(self.fire6_fire(x))
        x = self.fire7_se(self.fire7_fire(x))
        x = self.fire8_se(self.fire8_fire(x))
        x = self.fire9_se(self.fire9_fire(x))
        return x                          # (B, 512, 14, 14)

    def load_imagenet_pretrained(self):
        """用 torchvision squeezenet1_0 的 ImageNet 权重初始化 CNN 分支。

        选 squeezenet1_0 而非 squeezenet1_1 的原因：本架构 conv1=96 通道、
        fire2 输入也是 96 通道，与 squeezenet1_0 完全同构（1_1 的 conv1 仅
        64 通道，会导致 conv1 无法迁移、fire2.squeeze 因输入通道不匹配被跳过）。

        迁移策略：
          - conv1：7x7 -> 中心裁剪为 3x3（卷积核中心区域承载主要响应）；
          - fire2..fire9：通道结构与 squeezenet1_0 一一对应（含此前被跳过
            的 fire2.squeeze），全部直接加载；
          - SE 层无官方预训练权重：最后一层 FC 零初始化，使初始通道权重
            sigmoid(0)=0.5，起点接近恒等缩放，比随机初始化训练更稳定。
        """
        try:
            from torchvision import models
            ref = models.squeezenet1_0(
                weights=models.SqueezeNet1_0_Weights.IMAGENET1K_V1)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 无法加载 squeezenet1_0 预训练权重：{e}；"
                  f"CNN 分支将随机初始化。")
            return

        # conv1：7x7 中心裁剪为 3x3（[96,3,7,7] -> [96,3,3,3]）
        with torch.no_grad():
            self.conv1.weight.copy_(ref.features[0].weight[:, :, 2:5, 2:5])

        # squeezenet1_0.features 中 fire2..fire9 的索引（实测）：
        #   [3]fire2 [4]fire3 [5]fire4 [7]fire5 [8]fire6 [9]fire7 [10]fire8 [12]fire9
        src_index = {
            "fire2": 3, "fire3": 4, "fire4": 5, "fire5": 7,
            "fire6": 8, "fire7": 9, "fire8": 10, "fire9": 12,
        }
        loaded = skipped = 0
        for name, idx in src_index.items():
            dst_fire = getattr(self, f"{name}_fire")
            src_fire = ref.features[idx]
            for sub in ("squeeze", "expand1x1", "expand3x3"):
                dst = getattr(dst_fire, sub)
                src = getattr(src_fire, sub)
                if dst.weight.shape == src.weight.shape:
                    dst.load_state_dict(src.state_dict())
                    loaded += 1
                else:
                    skipped += 1

        # SE 零初始化：最后一层 FC（Sigmoid 之前）权重/偏置置 0，
        # 初始通道权重 = sigmoid(0) = 0.5
        for name in src_index:
            se = getattr(self, f"{name}_se")
            last_fc = se.fc[-2]
            nn.init.zeros_(last_fc.weight)
            nn.init.zeros_(last_fc.bias)

        print(f"[pretrained] squeezenet1_0：conv1（7x7 中心裁剪为 3x3）+ "
              f"{loaded} 个 fire 卷积已加载（跳过 {skipped} 个），"
              f"8 个 SE 层已零初始化。")


class SqueezeNetSEMautoMobileViT(nn.Module):
    """复合模型：SqueezeNetSEMauto + MobileViT 分支。

    融合（严格按需求，无额外注意力）：
        concat(cnn_feat, vit_feat) -> 1x1 Conv(降维) -> BN+ReLU -> GAP -> FC
    """

    def __init__(self, num_classes=2, fusion_dim=512, dropout=0.5,
                 se_ratio=32, pretrained=True, vit_variant="mobilevit_xxs"):
        super().__init__()
        self.cnn = SqueezeNetSEMauto(se_ratio=se_ratio)

        try:
            import timm
        except ImportError as e:
            raise ImportError("需要 timm 库：pip install timm") from e

        self.vit = timm.create_model(vit_variant, pretrained=pretrained,
                                     num_classes=0)

        cnn_ch = self.cnn.out_channels
        vit_ch = self._detect_vit_channels(vit_variant)

        # 1x1 卷积降维（无注意力）
        self.fusion_conv = nn.Conv2d(cnn_ch + vit_ch, fusion_dim, kernel_size=1)
        self.fusion_bn = nn.BatchNorm2d(fusion_dim)
        self.fusion_act = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if (dropout and dropout > 0) \
            else nn.Identity()
        self.fc = nn.Linear(fusion_dim, num_classes)

        if pretrained:
            self.cnn.load_imagenet_pretrained()

    def _detect_vit_channels(self, vit_variant):
        """确定 MobileViT 特征图通道数：优先实际前向，失败则用已知值回退。"""
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224)
                feat = self.vit.forward_features(dummy)
                return feat.shape[1]
        except Exception:  # noqa: BLE001
            if vit_variant in _MOBILENETVIT_FEAT_CH:
                return _MOBILENETVIT_FEAT_CH[vit_variant]
            raise ValueError(
                f"无法确定 {vit_variant} 的特征通道数，且无回退值。")

    def forward(self, x):
        f_cnn = self.cnn(x)                  # (B, C_cnn, H, W)
        f_vit = self.vit.forward_features(x)  # (B, C_vit, H', W')

        # 若两分支空间尺寸不一致，将 vit 特征对齐到 cnn 分支尺寸（本架构下均为 14x14）
        if f_cnn.shape[2:] != f_vit.shape[2:]:
            f_vit = F.interpolate(f_vit, size=f_cnn.shape[2:],
                                  mode="bilinear", align_corners=False)

        f = torch.cat([f_cnn, f_vit], dim=1)  # 通道拼接
        f = self.fusion_act(self.fusion_bn(self.fusion_conv(f)))  # 1x1 降维
        f = self.gap(f).flatten(1)            # 全局平均池化
        f = self.dropout(f)
        return self.fc(f)                     # 全连接分类（logits）


def load_model_state(path, device="cpu"):
    """加载模型权重，兼容两种 checkpoint 格式。

    返回 (state_dict, args_dict)：
    - 统一格式 {"model": state_dict, "args": {...}}（train.py / 新版 train_cv.py）；
    - 裸 state_dict（旧版 train_cv.py 的历史 checkpoint）。

    统一用 weights_only=True，避免 torch.load 反序列化执行任意代码。
    """
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("args", {})
    return obj, {}


if __name__ == "__main__":
    # 快速自检：打印各分支输出形状与总参数量
    model = SqueezeNetSEMautoMobileViT(num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    print("输入:", tuple(x.shape))
    print("CNN 分支输出:", tuple(model.cnn(x).shape))
    print("ViT 分支输出:", tuple(model.vit.forward_features(x).shape))
    print("logits:", tuple(logits.shape))
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {n_params:,}  可训练: {n_trainable:,}")

"""Isolated MobileViT mid-stage bypass; legacy fusion entrypoint is unchanged."""
import torch
from torch import nn

from model import SqueezeNetSEMautoMobileViT


VARIANT = "fusion_mid_bypass_v1"


class MidBypassFusion(SqueezeNetSEMautoMobileViT):
    """Add a zero-initialized 64->512 shortcut before the existing fusion BN."""

    def __init__(self, num_classes=4, fusion_dim=512, dropout=0.5,
                 se_ratio=32, pretrained=False, vit_variant="mobilevit_xxs"):
        if (num_classes, fusion_dim, se_ratio, vit_variant) != (4, 512, 32, "mobilevit_xxs"):
            raise ValueError("037 bypass is frozen to the 028 four-class fusion architecture")
        if pretrained:
            raise ValueError("037 must initialize from the frozen 028 checkpoint")
        super().__init__(num_classes=num_classes, fusion_dim=fusion_dim,
                         dropout=dropout, se_ratio=se_ratio, pretrained=False,
                         vit_variant=vit_variant, ordinal=False,
                         model_variant="fusion", initialization_profile="legacy")
        # Keep the base constructor's RNG state identical to a paired fusion model.
        with torch.random.fork_rng(devices=[]):
            self.mid_proj = nn.Conv2d(64, 512, kernel_size=1, bias=False)
        nn.init.zeros_(self.mid_proj.weight)
        self.model_variant = VARIANT
        self.architecture_version = "fusion-mid-bypass-v1"
        self.initialization_config = {
            "source_variant": "fusion", "source_se_scale": 1.0,
            "stage": "vit.stages.3", "stage_channels": 64,
            "stage_size_at_384": [24, 24], "projection": "conv1x1_no_bias_zero",
            "insertion": "after_fusion_conv_before_fusion_bn",
            "new_parameters": 32768,
        }

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "mid_proj.weight" in state_dict:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        # One permitted migration: the 028 fusion checkpoint has every base key,
        # and only the newly introduced zero projection may be absent.
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        if result.missing_keys != ["mid_proj.weight"] or result.unexpected_keys:
            raise RuntimeError(f"028 transfer key mismatch: {result}")
        if not torch.count_nonzero(self.mid_proj.weight).item() == 0:
            raise RuntimeError("New bypass is not zero-initialized")
        return result

    def forward(self, x):
        captured = []
        hook = self.vit.stages[3].register_forward_hook(
            lambda _module, _args, output: captured.append(output))
        try:
            f_cnn = self.cnn(x)
            f_vit = self.vit.forward_features(x)
        finally:
            hook.remove()
        if len(captured) != 1 or captured[0].shape[1] != 64:
            raise ValueError("MobileViT mid-stage feature missing or wrong channel count")
        if f_cnn.shape[2:] != f_vit.shape[2:]:
            f_vit = torch.nn.functional.interpolate(
                f_vit, size=f_cnn.shape[2:], mode="bilinear", align_corners=False)
        fused = self.fusion_conv(torch.cat([f_cnn, f_vit], dim=1))
        mid = captured[0]
        if mid.shape[2:] != (24, 24) or fused.shape[2:] != (24, 24):
            raise ValueError("037 requires 384 input and aligned 24x24 fusion maps")
        fused = fused + self.mid_proj(mid)
        fused = self.fusion_act(self.fusion_bn(fused))
        pooled = self.gap(fused).flatten(1)
        return self.fc(self.dropout(pooled))

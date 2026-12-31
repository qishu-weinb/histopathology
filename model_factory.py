"""Explicit model routing; legacy constructor and initialization stay untouched."""
from model import SqueezeNetSEMautoMobileViT
from fusion_heads_model import HEAD_VARIANTS
from cross_attention_model import CROSS_VARIANTS

PAPER_VARIANTS = ('paper_avg', 'paper_aag')
INITIALIZATION_VARIANTS = ('fusion_fixed', 'fusion_se_identity')
MULTIVIEW_VARIANTS = ('fusion_se_global_local',)
PRETRAINED_AUDITED_VARIANTS = (*INITIALIZATION_VARIANTS, *MULTIVIEW_VARIANTS, *HEAD_VARIANTS, *CROSS_VARIANTS)
AUDITED_VARIANTS = (*PAPER_VARIANTS, *PRETRAINED_AUDITED_VARIANTS)
MODEL_VARIANTS = ('fusion', 'cnn', 'vit', 'gated', *AUDITED_VARIANTS)


def validate_paper_options(pretrained, fusion_dim, dropout, ordinal=False):
    if pretrained or fusion_dim != 256 or dropout != 0.3 or ordinal:
        raise ValueError('论文参考模型要求 --no-pretrained --fusion-dim 256 --dropout 0.3，'
                         '且不支持ordinal。不能沿用旧模型预训练权重。')


def build_model(num_classes=2, fusion_dim=512, dropout=0.5, se_ratio=32,
                pretrained=True, vit_variant='mobilevit_xxs', ordinal=False,
                model_variant='fusion'):
    if model_variant in CROSS_VARIANTS:
        if ordinal:
            raise ValueError('交叉注意力对照仅支持普通分类头。')
        from cross_attention_model import CrossAttentionFusion
        return CrossAttentionFusion(num_classes, fusion_dim, dropout, se_ratio,
                                    pretrained, vit_variant, model_variant)
    if model_variant in HEAD_VARIANTS:
        if ordinal:
            raise ValueError('融合末端对照仅支持普通分类头。')
        from fusion_heads_model import FusionHeadAblation
        return FusionHeadAblation(num_classes, fusion_dim, dropout, se_ratio,
                                  pretrained, vit_variant, model_variant)
    if model_variant in MULTIVIEW_VARIANTS:
        if ordinal:
            raise ValueError('整图加局部图块仅支持普通分类头。')
        from global_local_model import GlobalLocalFusion
        return GlobalLocalFusion(num_classes, fusion_dim, dropout, se_ratio, pretrained, vit_variant)
    if model_variant in PAPER_VARIANTS:
        validate_paper_options(pretrained, fusion_dim, dropout, ordinal)
        from paper_model import PaperInspiredFusion
        return PaperInspiredFusion(num_classes, model_variant, dropout)
    if model_variant in INITIALIZATION_VARIANTS:
        if ordinal:
            raise ValueError('初始化对照仅支持普通分类头。')
        profile = 'fixed' if model_variant == 'fusion_fixed' else 'se_identity'
        model = SqueezeNetSEMautoMobileViT(
            num_classes=num_classes, fusion_dim=fusion_dim, dropout=dropout,
            se_ratio=se_ratio, pretrained=pretrained, vit_variant=vit_variant,
            model_variant='fusion', initialization_profile=profile)
        model.model_variant = model_variant
        model.architecture_version = 'fusion-init-v1'
        model.initialization_config = {
            'num_classes': num_classes, 'fusion_dim': fusion_dim, 'dropout': dropout,
            'se_ratio': se_ratio, 'vit_variant': vit_variant,
            'initialization_profile': profile,
            'se_scale': 1.0 if profile == 'fixed' else 2.0,
            'conv1_bias_transfer': True, 'channel_detection': 'metadata_or_eval',
            'strict_pretrained': True}
        return model
    return SqueezeNetSEMautoMobileViT(
        num_classes=num_classes, fusion_dim=fusion_dim, dropout=dropout,
        se_ratio=se_ratio, pretrained=pretrained, vit_variant=vit_variant,
        ordinal=ordinal, model_variant=model_variant)


def model_metadata(model):
    metadata = {'model_variant': model.model_variant}
    if model.model_variant in PAPER_VARIANTS:
        metadata.update(architecture_version=model.architecture_version,
                        effective_config=model.effective_config(), initialization='random')
    elif model.model_variant in PRETRAINED_AUDITED_VARIANTS:
        metadata.update(architecture_version=model.architecture_version,
                        effective_config=model.initialization_config,
                        initialization='imagenet-corrected')
    return metadata


def validate_legacy_entrypoint(ckpt_args, entrypoint):
    if ckpt_args.get('model_variant') in PAPER_VARIANTS:
        raise ValueError(f'{entrypoint} 尚不支持论文参考模型；请使用 train.py 的整图评估入口。')
    if ckpt_args.get('model_variant') in PRETRAINED_AUDITED_VARIANTS:
        raise ValueError(f'{entrypoint} 尚不支持初始化对照模型；请使用 train.py 的整图评估入口。')

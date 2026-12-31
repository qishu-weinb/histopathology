# -*- coding: utf-8 -*-
"""把训练 checkpoint 导出为部署用模型：剥离优化器/断点状态，另存 fp32 与安全 fp16 权重。

用法：
    python export_model.py --ckpt .scratch/cv-5x3-20261214/distill_051a3_sp2e1_fclr/rep0_fold0/best.pt

输出（默认与 checkpoint 同目录、同名不同后缀）：
    <name>_fp32.pt   仅含模型纯权重、参数配置与预处理契约（2.17M fusion 约 8.4 MB）
    <name>_fp16.pt   仅浮点张量转半精度（保留 BatchNorm num_batches_tracked 等整型缓冲区为原整数类型，约 4.2 MB）
"""
import argparse
import os

import torch

from model import SqueezeNetSEMautoMobileViT, load_model_state
from model_factory import validate_legacy_entrypoint

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
STANDARD_052_ARCHS = ("mobilevit_xxs", "shufflenet_v2_x1_0", "mobilenet_v3_small", "convnext_tiny")


def _infer_num_classes(state_dict, ckpt_args):
    if "num_classes" in ckpt_args and ckpt_args["num_classes"] is not None:
        return int(ckpt_args["num_classes"])
    for key in ("fc.weight", "head.fc.weight", "classifier.3.weight", "classifier.2.weight"):
        if key in state_dict and state_dict[key].ndim == 2:
            return int(state_dict[key].shape[0])
    return 4


def _build_export_model(state_dict, ckpt_args, device):
    validate_legacy_entrypoint(ckpt_args, "export_model.py")
    num_classes = _infer_num_classes(state_dict, ckpt_args)
    arch = ckpt_args.get("arch")
    variant = ckpt_args.get("model_variant", "fusion")

    if arch in STANDARD_052_ARCHS or variant in STANDARD_052_ARCHS:
        from exp052_backbones_and_distill import build_arch_model
        target_arch = arch if arch in STANDARD_052_ARCHS else variant
        model = build_arch_model(
            target_arch, num_classes=num_classes, pretrained=False, forbid_c_drive=False
        ).to(device)
    else:
        model = SqueezeNetSEMautoMobileViT(
            num_classes=num_classes,
            fusion_dim=int(ckpt_args.get("fusion_dim", 512)),
            dropout=float(ckpt_args.get("dropout", 0.5)),
            se_ratio=int(ckpt_args.get("se_ratio", 32)),
            pretrained=False,
            vit_variant=str(ckpt_args.get("vit_variant", "mobilevit_xxs")),
            ordinal=bool(ckpt_args.get("ordinal", False)),
            model_variant=str(variant),
        ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, num_classes


def to_safe_fp16_state_dict(state_dict):
    """仅将浮点权重/缓冲区转为 float16，严格保留 num_batches_tracked 等整型张量的原始整数 dtype。"""
    out = {}
    for k, v in state_dict.items():
        t = v.detach().cpu().contiguous()
        out[k] = t.half() if t.is_floating_point() else t
    return out


def export_checkpoint(ckpt_path, out_prefix=None, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict, ckpt_args = load_model_state(ckpt_path, device="cpu")
    model, num_classes = _build_export_model(state_dict, ckpt_args, device)

    input_size = int(ckpt_args.get("input_size", 384))
    resize_mode = str(ckpt_args.get("resize_mode", "stretch"))
    class_labels = ckpt_args.get("class_labels") or (
        ["Benign", "InSitu", "Invasive", "Normal"] if num_classes == 4 else list(range(num_classes))
    )
    deploy_preprocess = {
        "input_size": input_size,
        "resize_mode": resize_mode,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "num_classes": num_classes,
        "class_labels": list(class_labels),
    }

    prefix = out_prefix or os.path.splitext(str(ckpt_path))[0]
    clean_fp32 = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    clean_fp16 = to_safe_fp16_state_dict(clean_fp32)

    fp32_path = f"{prefix}_fp32.pt"
    fp16_path = f"{prefix}_fp16.pt"
    torch.save({"model": clean_fp32, "args": ckpt_args, "deploy_preprocess": deploy_preprocess}, fp32_path)
    torch.save({"model": clean_fp16, "args": ckpt_args, "deploy_preprocess": deploy_preprocess}, fp16_path)

    with torch.no_grad():
        out = model(torch.randn(1, 3, input_size, input_size, device=device))
    if tuple(out.shape) != (1, num_classes):
        raise RuntimeError(f"导出自检形状异常：期望 (1, {num_classes})，实际 {tuple(out.shape)}")

    return {
        "fp32_path": fp32_path,
        "fp16_path": fp16_path,
        "output_shape": tuple(out.shape),
        "input_size": input_size,
        "deploy_preprocess": deploy_preprocess,
    }


def parse_args():
    p = argparse.ArgumentParser(description="导出部署用模型")
    p.add_argument("--ckpt", required=True, help="训练 checkpoint（best.pt 或 last.pt）")
    p.add_argument("--out-prefix", default=None,
                   help="输出前缀，默认取 checkpoint 路径去扩展名")
    return p.parse_args()


def main():
    args = parse_args()
    info = export_checkpoint(args.ckpt, out_prefix=args.out_prefix)
    fp32_path = info["fp32_path"]
    fp16_path = info["fp16_path"]
    print(f"fp32: {fp32_path} ({os.path.getsize(fp32_path) / 1024 / 1024:.1f} MB)")
    print(f"fp16: {fp16_path} ({os.path.getsize(fp16_path) / 1024 / 1024:.1f} MB)")
    print(f"自检通过：输出形状 {info['output_shape']}（输入 {info['input_size']}x{info['input_size']}）")


if __name__ == "__main__":
    main()

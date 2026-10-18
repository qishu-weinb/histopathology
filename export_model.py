# -*- coding: utf-8 -*-
"""把训练 checkpoint 导出为部署用模型：剥离优化器状态，另存 fp16。

用法：
    python export_model.py --ckpt checkpoints/best.pt

输出（默认与 checkpoint 同目录、同名不同后缀）：
    <name>_fp32.pt   仅含模型权重（8.3 MB）
    <name>_fp16.pt   半精度权重（约 4.2 MB，加载后转回 fp32 推理）
"""
import argparse
import os

import torch

from model import SqueezeNetSEMautoMobileViT, load_model_state


def parse_args():
    p = argparse.ArgumentParser(description="导出部署用模型")
    p.add_argument("--ckpt", required=True, help="训练 checkpoint（best.pt 或 last.pt）")
    p.add_argument("--out-prefix", default=None,
                   help="输出前缀，默认取 checkpoint 路径去扩展名")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict, ckpt_args = load_model_state(args.ckpt, device)

    model = SqueezeNetSEMautoMobileViT(
        num_classes=ckpt_args.get("num_classes", 2),
        fusion_dim=ckpt_args.get("fusion_dim", 512),
        dropout=ckpt_args.get("dropout", 0.5),
        se_ratio=ckpt_args.get("se_ratio", 32),
        pretrained=False,
        vit_variant=ckpt_args.get("vit_variant", "mobilevit_xxs"),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    input_size = ckpt_args.get("input_size", 128)
    prefix = args.out_prefix or os.path.splitext(args.ckpt)[0]

    # fp32 纯权重
    fp32_path = f"{prefix}_fp32.pt"
    torch.save({"model": model.state_dict(), "args": ckpt_args}, fp32_path)
    # fp16 纯权重（部署省一半空间；加载后 model.half() 或转回 fp32）
    fp16_path = f"{prefix}_fp16.pt"
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()},
                "args": ckpt_args}, fp16_path)
    print(f"fp32: {fp32_path} ({os.path.getsize(fp32_path)/1024/1024:.1f} MB)")
    print(f"fp16: {fp16_path} ({os.path.getsize(fp16_path)/1024/1024:.1f} MB)")

    # 快速自检：随机输入能出正确形状
    with torch.no_grad():
        out = model(torch.randn(1, 3, input_size, input_size, device=device))
    print(f"自检通过：输出形状 {tuple(out.shape)}（输入 {input_size}x{input_size}）")


if __name__ == "__main__":
    main()

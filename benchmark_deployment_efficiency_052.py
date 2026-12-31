# -*- coding: utf-8 -*-
"""实验 052-C：CPU 与 RTX 4060 GPU 硬件部署效率基准只读实测脚本。

统一测量并输出论文表 5（Efficiency Benchmark）全部指标：
1. 参数量 (Params, M) 与精确算子级浮点运算量 (GFLOPs, via PyTorch FlopCounterMode)；
2. 序列化 state_dict 权重体积 (FP32 MiB / FP16 MiB)；
3. 本机纯 CPU 单张推理延迟 (batch_size=1, FP32)：中位数 / 均值 / 标准差 / IQR / P95 (ms)；
4. RTX 4060 GPU 推理性能（精确 torch.cuda.synchronize() 计时）：
   - 单张推理延迟 (batch_size=1, FP32 & FP16 AMP, ms)；
   - 批量吞吐量 (batch_size=16, FP16 AMP, img/s)；
   - 推理峰值显存 (batch_size=1 & batch_size=16, MiB)；
5. 相对 1.1B Midnight-12k 老师模型的参数压缩倍数、体积缩小倍数与 CPU/GPU 实测加速比。
"""
import argparse
import csv
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from eval_051_bracs_val_and_15fold import open_unique_path
from exp052_backbones_and_distill import ARCH_SPECS, build_arch_model, ensure_g_drive_caches
from extract_spatial_teacher_features import check_not_c_drive
from extract_teacher_features import MODEL_SPECS, extract_cls_and_patch_mean, load_teacher_model


class MidnightLinearProbeWrapper(nn.Module):
    """封装冻结 Midnight-12k (224x224) + 3072->4 线性分类头以按完整端到端分类器口径测速。"""

    def __init__(self, backbone, num_regs=0, hidden_size=1536, num_classes=4):
        super().__init__()
        self.backbone = backbone
        self.num_regs = int(num_regs)
        self.head = nn.Linear(int(hidden_size) * 2, int(num_classes))

    def forward(self, x):
        outputs = self.backbone(pixel_values=x)
        last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        cls_v, mean_v = extract_cls_and_patch_mean(last_hidden.float(), num_register_tokens=self.num_regs)
        feat = torch.cat([cls_v, mean_v], dim=1).to(dtype=self.head.weight.dtype)
        return self.head(feat)


def measure_state_dict_sizes_mib(model):
    buf32 = io.BytesIO()
    st32 = {k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(st32, buf32)
    mb32 = len(buf32.getvalue()) / (1024 ** 2)

    buf16 = io.BytesIO()
    st16 = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(st16, buf16)
    mb16 = len(buf16.getvalue()) / (1024 ** 2)
    return round(float(mb32), 2), round(float(mb16), 2)


def measure_exact_gflops(model, input_hw, device="cpu", use_fp16=False):
    model.eval()
    h, w = int(input_hw[0]), int(input_hw[1])
    dtype = torch.float16 if (use_fp16 and str(device).startswith("cuda")) else torch.float32
    x = torch.randn(1, 3, h, w, device=device, dtype=dtype)
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        _ = model(x)
    total_flops = int(fc.get_total_flops())
    return total_flops, round(total_flops / 1e9, 4)


def _summarize_latencies_ms(times_sec):
    ms = np.asarray(times_sec, dtype=np.float64) * 1000.0
    q25, q50, q75, q95 = np.percentile(ms, [25.0, 50.0, 75.0, 95.0])
    return {
        "n_iters": int(len(ms)),
        "median_ms": round(float(q50), 3),
        "mean_ms": round(float(ms.mean()), 3),
        "std_ms": round(float(ms.std(ddof=1 if len(ms) > 1 else 0)), 3),
        "iqr_ms": round(float(q75 - q25), 3),
        "p95_ms": round(float(q95), 3),
    }


@torch.inference_mode()
def benchmark_cpu_latency(model, input_hw, n_warmup=15, n_iters=100, dtype=torch.float32):
    model_cpu = model.to("cpu", dtype=dtype).eval()
    x = torch.randn(1, 3, int(input_hw[0]), int(input_hw[1]), device="cpu", dtype=dtype)
    for _ in range(int(n_warmup)):
        _ = model_cpu(x)
    times = []
    for _ in range(int(n_iters)):
        t0 = time.perf_counter()
        _ = model_cpu(x)
        times.append(time.perf_counter() - t0)
    return _summarize_latencies_ms(times)


@torch.inference_mode()
def benchmark_gpu_efficiency(model, input_hw, n_warmup=30, n_iters=200, batch_throughput=16, native_fp16=False):
    if not torch.cuda.is_available():
        return None
    device = "cuda"
    h, w = int(input_hw[0]), int(input_hw[1])

    if native_fp16:
        model_gpu = model.to(device, dtype=torch.float16).eval()
    else:
        model_gpu = model.to(device, dtype=torch.float32).eval()

    # 1) 单张延迟 (batch_size=1, FP16 AMP / native FP16) + 峰值显存
    x1 = torch.randn(1, 3, h, w, device=device, dtype=torch.float16 if native_fp16 else torch.float32)
    for _ in range(int(n_warmup)):
        with torch.amp.autocast("cuda", enabled=not native_fp16):
            _ = model_gpu(x1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_bs1_fp16 = []
    for _ in range(int(n_iters)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=not native_fp16):
            _ = model_gpu(x1)
        torch.cuda.synchronize()
        t_bs1_fp16.append(time.perf_counter() - t0)
    vram_bs1_mib = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2)

    # 2) 单张 FP32 延迟（仅轻量/中型学生测量，1.1B 老师固定原生 FP16 部署口径）
    lat_fp32 = None
    if not native_fp16:
        for _ in range(max(5, int(n_warmup) // 2)):
            _ = model_gpu(x1)
        torch.cuda.synchronize()
        t_bs1_fp32 = []
        for _ in range(int(n_iters)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model_gpu(x1)
            torch.cuda.synchronize()
            t_bs1_fp32.append(time.perf_counter() - t0)
        lat_fp32 = _summarize_latencies_ms(t_bs1_fp32)

    # 3) 批量吞吐量 (batch_size=16, FP16) + 峰值显存
    bs = int(batch_throughput)
    xb = torch.randn(bs, 3, h, w, device=device, dtype=torch.float16 if native_fp16 else torch.float32)
    n_b_warm = max(5, int(n_warmup) // 2)
    n_b_iter = max(20, int(n_iters) // 4)
    for _ in range(n_b_warm):
        with torch.amp.autocast("cuda", enabled=not native_fp16):
            _ = model_gpu(xb)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(n_b_iter):
        with torch.amp.autocast("cuda", enabled=not native_fp16):
            _ = model_gpu(xb)
    torch.cuda.synchronize()
    elapsed_batch = time.perf_counter() - t0
    throughput_imgs_per_sec = round(float((bs * n_b_iter) / max(elapsed_batch, 1e-9)), 2)
    vram_bs16_mib = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2)

    return {
        "latency_bs1_fp16": _summarize_latencies_ms(t_bs1_fp16),
        "latency_bs1_fp32": lat_fp32,
        "throughput_bs16_fp16_img_per_sec": throughput_imgs_per_sec,
        "peak_vram_bs1_mib": vram_bs1_mib,
        "peak_vram_bs16_mib": vram_bs16_mib,
    }


def benchmark_single_entry(name, family, model, input_hw, n_warmup_cpu, n_iters_cpu,
                           n_warmup_gpu, n_iters_gpu, native_fp16_gpu=False, measure_gpu=True):
    n_params = sum(p.numel() for p in model.parameters())
    mb32, mb16 = measure_state_dict_sizes_mib(model)
    flop_dev = "cuda" if (native_fp16_gpu and torch.cuda.is_available()) else "cpu"
    if flop_dev == "cuda":
        model = model.to("cuda", dtype=torch.float16)
    total_flops, gflops = measure_exact_gflops(model, input_hw, device=flop_dev, use_fp16=native_fp16_gpu)

    cpu_lat = benchmark_cpu_latency(model, input_hw, n_warmup=n_warmup_cpu, n_iters=n_iters_cpu)
    gpu_info = None
    if measure_gpu and torch.cuda.is_available():
        gpu_info = benchmark_gpu_efficiency(
            model, input_hw, n_warmup=n_warmup_gpu, n_iters=n_iters_gpu, native_fp16=native_fp16_gpu
        )
        model.to("cpu")
        torch.cuda.empty_cache()

    return {
        "name": name,
        "family": family,
        "input_hw": [int(input_hw[0]), int(input_hw[1])],
        "params": int(n_params),
        "params_m": round(n_params / 1e6, 4),
        "total_flops": total_flops,
        "gflops": gflops,
        "size_fp32_mib": mb32,
        "size_fp16_mib": mb16,
        "cpu_bs1_fp32": cpu_lat,
        "gpu": gpu_info,
    }


def run_efficiency_benchmark(
    output_dir,
    archs=None,
    include_teacher=True,
    input_size=384,
    n_warmup_cpu=15,
    n_iters_cpu=100,
    n_warmup_gpu=30,
    n_iters_gpu=200,
    teacher_iters_cpu=10,
    teacher_iters_gpu=50,
    hf_home="G:/hf_cache",
    forbid_c_drive=True,
    measure_gpu=True,
):
    check_not_c_drive(output_dir, forbid_c_drive=forbid_c_drive)
    ensure_g_drive_caches(hf_home=hf_home, forbid_c_drive=forbid_c_drive)
    archs = list(archs) if archs is not None else [
        "mobilevit_xxs", "shufflenet_v2_x1_0", "mobilenet_v3_small", "fusion", "convnext_tiny"
    ]

    entries = []
    for arch in archs:
        print(f"[Benchmarking Student] {arch} ({input_size}x{input_size})...", flush=True)
        m = build_arch_model(arch, num_classes=4, pretrained=False, hf_home=hf_home, forbid_c_drive=forbid_c_drive)
        rec = benchmark_single_entry(
            name=arch,
            family=ARCH_SPECS[arch]["family"],
            model=m,
            input_hw=(input_size, input_size),
            n_warmup_cpu=n_warmup_cpu,
            n_iters_cpu=n_iters_cpu,
            n_warmup_gpu=n_warmup_gpu,
            n_iters_gpu=n_iters_gpu,
            native_fp16_gpu=False,
            measure_gpu=measure_gpu,
        )
        entries.append(rec)
        del m

    teacher_rec = None
    if include_teacher:
        os.environ["HF_HUB_OFFLINE"] = "1"
        tspec = MODEL_SPECS["midnight"]
        thw = (int(tspec["input_size"]), int(tspec["input_size"]))
        print(f"[Benchmarking Teacher] Midnight-12k ({thw[0]}x{thw[1]})...", flush=True)
        t_backbone, num_regs, hidden_size = load_teacher_model("midnight", device="cpu", hf_home=hf_home)
        t_wrap = MidnightLinearProbeWrapper(t_backbone, num_regs=num_regs, hidden_size=hidden_size, num_classes=4)
        teacher_rec = benchmark_single_entry(
            name="midnight_12k_teacher",
            family="ViT-g/14 Pathology Foundation Model (1.1B)",
            model=t_wrap,
            input_hw=thw,
            n_warmup_cpu=max(2, teacher_iters_cpu // 3),
            n_iters_cpu=teacher_iters_cpu,
            n_warmup_gpu=max(5, teacher_iters_gpu // 3),
            n_iters_gpu=teacher_iters_gpu,
            native_fp16_gpu=True,
            measure_gpu=measure_gpu,
        )
        entries.append(teacher_rec)
        del t_wrap, t_backbone
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if teacher_rec is not None:
        t_params = teacher_rec["params"]
        t_size = teacher_rec["size_fp16_mib"]
        t_cpu = teacher_rec["cpu_bs1_fp32"]["median_ms"]
        t_gpu = teacher_rec["gpu"]["latency_bs1_fp16"]["median_ms"] if teacher_rec["gpu"] else None
        for e in entries:
            e["vs_teacher"] = {
                "param_compression_x": round(t_params / max(1, e["params"]), 2),
                "size_vs_teacher_fp16_x": round(t_size / max(0.01, e["size_fp32_mib"]), 2),
                "cpu_speedup_x": round(t_cpu / max(1e-6, e["cpu_bs1_fp32"]["median_ms"]), 2),
                "gpu_fp16_speedup_x": (
                    round(t_gpu / max(1e-6, e["gpu"]["latency_bs1_fp16"]["median_ms"]), 2)
                    if (t_gpu and e["gpu"]) else None
                ),
            }

    hw_info = {
        "cpu": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    report = {
        "schema": "exp052-deployment-efficiency-v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": hw_info,
        "entries": entries,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = open_unique_path(out_dir / "efficiency_benchmark_052.json")
    out_csv = open_unique_path(out_dir / "efficiency_benchmark_052.csv")

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "input", "params_m", "gflops", "size_fp32_mib", "cpu_median_ms", "cpu_iqr_ms",
            "gpu_fp16_median_ms", "gpu_bs16_img_per_s", "gpu_vram_bs1_mib", "cpu_speedup_vs_teacher_x",
        ])
        for e in entries:
            g = e["gpu"]
            vt = e.get("vs_teacher") or {}
            w.writerow([
                e["name"], f"{e['input_hw'][0]}x{e['input_hw'][1]}",
                e["params_m"], e["gflops"], e["size_fp32_mib"],
                e["cpu_bs1_fp32"]["median_ms"], e["cpu_bs1_fp32"]["iqr_ms"],
                g["latency_bs1_fp16"]["median_ms"] if g else "",
                g["throughput_bs16_fp16_img_per_sec"] if g else "",
                g["peak_vram_bs1_mib"] if g else "",
                vt.get("cpu_speedup_x", ""),
            ])

    for e in entries:
        g = e["gpu"]
        g_str = (
            f"GPU_fp16={g['latency_bs1_fp16']['median_ms']:.2f}ms Tput={g['throughput_bs16_fp16_img_per_sec']:.1f}img/s VRAM={g['peak_vram_bs1_mib']:.0f}MiB"
            if g else "GPU=N/A"
        )
        print(
            f"{e['name']:22s} | {e['params_m']:8.3f}M | {e['gflops']:8.3f} GFLOPs | {e['size_fp32_mib']:7.2f} MiB | "
            f"CPU={e['cpu_bs1_fp32']['median_ms']:7.2f}ms (IQR {e['cpu_bs1_fp32']['iqr_ms']:.2f}) | {g_str}",
            flush=True,
        )
    print(f"Saved efficiency benchmark -> {out_json}", flush=True)
    return report, out_json


def main():
    parser = argparse.ArgumentParser(description="实验 052-C：CPU/GPU 硬件部署效率基准")
    parser.add_argument("--output-dir", default=".scratch/exp052-distill-and-backbones-20261221/efficiency")
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--n-warmup-cpu", type=int, default=15)
    parser.add_argument("--n-iters-cpu", type=int, default=100)
    parser.add_argument("--n-warmup-gpu", type=int, default=30)
    parser.add_argument("--n-iters-gpu", type=int, default=200)
    parser.add_argument("--teacher-iters-cpu", type=int, default=10)
    parser.add_argument("--teacher-iters-gpu", type=int, default=50)
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--hf-home", default="G:/hf_cache")
    args = parser.parse_args()

    run_efficiency_benchmark(
        output_dir=args.output_dir,
        include_teacher=not args.skip_teacher,
        input_size=args.input_size,
        n_warmup_cpu=args.n_warmup_cpu,
        n_iters_cpu=args.n_iters_cpu,
        n_warmup_gpu=args.n_warmup_gpu,
        n_iters_gpu=args.n_iters_gpu,
        teacher_iters_cpu=args.teacher_iters_cpu,
        teacher_iters_gpu=args.teacher_iters_gpu,
        hf_home=args.hf_home,
    )


if __name__ == "__main__":
    main()

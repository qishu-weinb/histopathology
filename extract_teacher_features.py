# -*- coding: utf-8 -*-
"""病理基础模型老师特征离线提取器（默认缓存目录在 G 盘，保护 C 盘空间）。

特点：
- 仅提取冻结 CV 清单中的 pool（320 张），严格不接触 test_sealed（80 张）。
- 复用 036 冻结的 4x3 个 512x512 局部图块网格，同时提取整图全局特征，
  每张图保存 patch_cls (12, D)、patch_mean (12, D)、whole_cls (D,)、whole_mean (D,)。
- 强制合同校验、原子写入、幂等断点续提、独立 attempt 日志。
- 默认支持商用宽松且免审批的模型：
    * hibou-b   : histai/hibou-b (Apache-2.0, ViT-B/14, ~86M)
    * midnight  : kaiko-ai/midnight (MIT, ViT-g/14, ~1.1B)
"""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from feature_probe_manifest import GRID, sha256

MODEL_SPECS = {
    "hibou-b": {
        "repo_id": "histai/hibou-b",
        "license": "Apache-2.0",
        "input_size": 224,
        "trust_remote_code": True,
        "dtype": "float16",
        "mean": (0.7068, 0.5755, 0.7220),
        "std": (0.1950, 0.2316, 0.1816),
    },
    "midnight": {
        "repo_id": "kaiko-ai/midnight",
        "license": "MIT",
        "input_size": 224,
        "trust_remote_code": False,
        "dtype": "float16",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    },
}


def canonical_sha256(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def extract_cls_and_patch_mean(last_hidden_state, num_register_tokens=0):
    """从 ViT/DINOv2 输出 (B, seq, D) 提取 CLS 向量与空间 patch 均值向量（跳过 register tokens）。"""
    if last_hidden_state.ndim != 3 or last_hidden_state.shape[1] < 2 + num_register_tokens:
        raise ValueError(f"异常的 hidden_state 形状：{tuple(last_hidden_state.shape)}")
    cls_vec = last_hidden_state[:, 0, :]
    patch_tokens = last_hidden_state[:, 1 + num_register_tokens:, :]
    mean_vec = patch_tokens.mean(dim=1)
    return cls_vec, mean_vec


def build_transform(spec):
    size = int(spec["input_size"])
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=spec["mean"], std=spec["std"]),
    ])


def load_teacher_model(model_key, device, hf_home):
    if model_key not in MODEL_SPECS:
        raise ValueError(f"不支持的模型：{model_key}，可选：{list(MODEL_SPECS)}")
    os.environ["HF_HOME"] = str(hf_home)
    hub_cache_dir = Path(hf_home) / "hub"
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache_dir)
    os.environ["TORCH_HOME"] = str(Path(hf_home) / "torch")
    hub_cache_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModel

    spec = MODEL_SPECS[model_key]
    torch_dtype = torch.float16 if (device.startswith("cuda") and spec["dtype"] == "float16") else torch.float32
    # 显式传入 cache_dir，避免 timm 等库先行导入 huggingface_hub 后固化默认 C 盘常量导致 os.environ 失效
    model = AutoModel.from_pretrained(
        spec["repo_id"],
        cache_dir=str(hub_cache_dir),
        trust_remote_code=spec["trust_remote_code"],
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device).eval()
    model.requires_grad_(False)
    num_regs = int(getattr(model.config, "num_register_tokens", 0) or 0)
    hidden_size = int(getattr(model.config, "hidden_size", 0) or 0)
    return model, num_regs, hidden_size


def make_contract(cv_manifest_path, cv_manifest, model_key, patch_batch):
    spec = MODEL_SPECS[model_key]
    return {
        "schema": "teacher-features-v1",
        "cv_manifest_path": str(cv_manifest_path),
        "cv_manifest_sha256": sha256(cv_manifest_path),
        "pool_sha256": cv_manifest["pool_sha256"],
        "pool_size": cv_manifest["pool_size"],
        "model_key": model_key,
        "repo_id": spec["repo_id"],
        "license": spec["license"],
        "input_size": spec["input_size"],
        "mean": list(spec["mean"]),
        "std": list(spec["std"]),
        "grid_xyxy": GRID,
        "patch_batch": int(patch_batch),
        "code_sha256": sha256(Path(__file__)),
    }


def check_cached_item(path, row, contract_sha):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("row") != row or payload.get("contract_sha256") != contract_sha:
            return None
        pc = payload["patch_cls"]
        pm = payload["patch_mean"]
        wc = payload["whole_cls"]
        wm = payload["whole_mean"]
        if pc.ndim != 2 or pc.shape[0] != 12 or pm.shape != pc.shape:
            return None
        if wc.ndim != 1 or wm.shape != wc.shape or wc.shape[0] != pc.shape[1]:
            return None
        for t in (pc, pm, wc, wm):
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                return None
        return payload
    except (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError):
        return None


def forward_teacher(model, batch, num_regs, device, use_fp16):
    batch = batch.to(device, dtype=torch.float16 if use_fp16 else torch.float32)
    with torch.inference_mode():
        outputs = model(pixel_values=batch)
    last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    cls_vec, mean_vec = extract_cls_and_patch_mean(last_hidden.float(), num_register_tokens=num_regs)
    return cls_vec.cpu(), mean_vec.cpu()


_HISTORICAL_COMPAT_CODE_SHA256 = {
    # 2026-12-14 原始版本（仅补 cache_dir 显式传参前，特征提取数学计算逐位一致）
    "439e1e2365c657f73fc8e22613d4c1c67ed616122eacf3710dce8828ea7716b6",
}


def _contracts_compatible(existing, current):
    if existing == current:
        return True
    if not isinstance(existing, dict) or set(existing.keys()) != set(current.keys()):
        return False
    for k, v in current.items():
        if k == "code_sha256":
            if existing.get(k) != v and existing.get(k) not in _HISTORICAL_COMPAT_CODE_SHA256:
                return False
        elif existing.get(k) != v:
            return False
    return True


def extract_pool(cv_manifest_path, model_key, cache_dir, hf_home, device, patch_batch=4, pilot=False):
    cv_manifest_path = Path(cv_manifest_path)
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    if cv_manifest.get("schema") != "bach-grouped-cv-v1":
        raise ValueError("不支持的 CV 清单 schema。")

    contract = make_contract(cv_manifest_path, cv_manifest, model_key, patch_batch)
    cache_dir = Path(cache_dir)
    contract_path = cache_dir / "contract.json"
    if contract_path.exists():
        existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if not _contracts_compatible(existing_contract, contract):
            raise ValueError(f"缓存目录合同不匹配，拒绝混用：{cache_dir}")
        contract = existing_contract
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    contract_sha = canonical_sha256(contract)

    attempt = 0
    while (cache_dir / f"extract_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = cache_dir / f"extract_attempt_{attempt:03d}.log"

    spec = MODEL_SPECS[model_key]
    transform = build_transform(spec)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    rows = cv_manifest["pool"][:1] if pilot else cv_manifest["pool"]
    use_fp16 = device.startswith("cuda") and spec["dtype"] == "float16"

    model = None
    num_regs = 0
    skipped = 0
    computed = 0

    with log_path.open("x", encoding="utf-8") as log:
        print(f"Start extract model={model_key} device={device} pilot={pilot} n={len(rows)}", file=log, flush=True)
        for row in rows:
            out_path = cache_dir / "pool" / f"{Path(row['file']).stem}.pt"
            if check_cached_item(out_path, row, contract_sha) is not None:
                skipped += 1
                continue
            if model is None:
                model, num_regs, hidden_size = load_teacher_model(model_key, device, hf_home)
                print(f"Loaded {spec['repo_id']} hidden_size={hidden_size} num_register_tokens={num_regs}",
                      file=log, flush=True)

            img_path = photos_root / row["file"]
            with Image.open(img_path) as im:
                if im.size != (2048, 1536):
                    raise ValueError(f"原图尺寸异常 {img_path}: {im.size}")
                rgb = im.convert("RGB")
                whole_t = transform(rgb).unsqueeze(0)
                patch_ts = [transform(rgb.crop(box)) for box in GRID]

            wc, wm = forward_teacher(model, whole_t, num_regs, device, use_fp16)
            pc_list, pm_list = [], []
            for offset in range(0, 12, patch_batch):
                batch = torch.stack(patch_ts[offset:offset + patch_batch])
                c_b, m_b = forward_teacher(model, batch, num_regs, device, use_fp16)
                pc_list.append(c_b)
                pm_list.append(m_b)

            patch_cls = torch.cat(pc_list, dim=0).float()
            patch_mean = torch.cat(pm_list, dim=0).float()
            whole_cls = wc.squeeze(0).float()
            whole_mean = wm.squeeze(0).float()

            atomic_torch_save({
                "row": row,
                "contract_sha256": contract_sha,
                "patch_cls": patch_cls,
                "patch_mean": patch_mean,
                "whole_cls": whole_cls,
                "whole_mean": whole_mean,
            }, out_path)
            computed += 1
            if computed % 40 == 0 or pilot:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0
                print(f"Computed {computed}/{len(rows)} (skipped {skipped}) peak_vram_mb={peak_mb:.1f}",
                      file=log, flush=True)
        print(f"Done computed={computed} skipped={skipped}", file=log, flush=True)
    return {"computed": computed, "skipped": skipped, "log_path": str(log_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--model", choices=list(MODEL_SPECS), default="hibou-b")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--hf-home", default="G:/hf_cache")
    parser.add_argument("--patch-batch", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    res = extract_pool(
        cv_manifest_path=args.cv_manifest,
        model_key=args.model,
        cache_dir=args.cache_dir,
        hf_home=args.hf_home,
        device=args.device,
        patch_batch=args.patch_batch,
        pilot=args.pilot,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""为阶段 B 无标签病理图池离线提取 Midnight-12k 整图特征（whole_cls_mean, 3072 维, fp16）。"""
import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from extract_teacher_features import (
    MODEL_SPECS,
    atomic_torch_save,
    build_transform,
    canonical_sha256,
    forward_teacher,
    load_teacher_model,
)
from feature_probe_manifest import sha256


class _PoolImageDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        p = self.records[idx]["path"]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, idx


def extract_split(model, num_regs, records, transform, device, batch_size=32, workers=2):
    ds = _PoolImageDataset(records, transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=workers > 0,
    )
    use_fp16 = device.startswith("cuda")
    out = None
    done = 0
    for batch_x, idxs in loader:
        c_b, m_b = forward_teacher(model, batch_x, num_regs, device, use_fp16)
        vec = torch.cat([c_b, m_b], dim=1).to(torch.float16)  # (B, 3072)
        if out is None:
            out = torch.empty((len(records), vec.shape[1]), dtype=torch.float16)
        out[idxs] = vec
        done += len(idxs)
        if done % 1000 < batch_size or done == len(records):
            print(f"  extracted {done}/{len(records)}", flush=True)
    if not torch.isfinite(out.float()).all():
        raise ValueError("提取的特征包含 NaN/Inf。")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", default=".scratch/distill-stage-b-20261215/unlabeled_pool_manifest.json")
    parser.add_argument("--output-dir", default=".scratch/distill-stage-b-20261215/teacher_feats_midnight")
    parser.add_argument("--hf-home", default="G:/hf_cache")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    mpath = Path(args.pool_manifest)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    contract = {
        "schema": "stage-b-teacher-feats-v1",
        "pool_manifest_sha256": sha256(mpath),
        "model_key": "midnight",
        "repo_id": MODEL_SPECS["midnight"]["repo_id"],
        "n_train": manifest["n_train"],
        "n_val": manifest["n_val"],
        "dtype": "float16",
    }
    contract_path = out_dir / "contract.json"
    tr_path = out_dir / "train_feats_fp16.pt"
    va_path = out_dir / "val_feats_fp16.pt"

    if contract_path.is_file() and tr_path.is_file() and va_path.is_file():
        if json.loads(contract_path.read_text(encoding="utf-8")) == contract:
            print("特征缓存已存在且合同一致，直接跳过。", flush=True)
            return

    model, num_regs, hidden_size = load_teacher_model("midnight", args.device, args.hf_home)
    print(f"Loaded kaiko-ai/midnight hidden_size={hidden_size} on {args.device}", flush=True)
    tf = build_transform(MODEL_SPECS["midnight"])

    print(f"Extracting train split ({len(manifest['train'])})...", flush=True)
    tr_feats = extract_split(model, num_regs, manifest["train"], tf, args.device, args.batch_size, args.workers)
    print(f"Extracting val split ({len(manifest['val'])})...", flush=True)
    va_feats = extract_split(model, num_regs, manifest["val"], tf, args.device, args.batch_size, args.workers)

    atomic_torch_save({"feats": tr_feats, "contract_sha256": canonical_sha256(contract)}, tr_path)
    atomic_torch_save({"feats": va_feats, "contract_sha256": canonical_sha256(contract)}, va_path)
    contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if args.device.startswith("cuda") else 0.0
    print(f"Done! train={tuple(tr_feats.shape)}, val={tuple(va_feats.shape)}, peak_vram_mb={peak_mb:.1f}", flush=True)


if __name__ == "__main__":
    main()

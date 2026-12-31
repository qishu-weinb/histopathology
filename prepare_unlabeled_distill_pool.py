# -*- coding: utf-8 -*-
"""阶段 B 无标签病理图池构建脚本（Part B 30 张 WSI 等效视野 + BRACS 官方 train 2257 张）。

特点：
- 严格不含任何 BACH Photos（320 张 CV 池与 80 张封存 test 均零接触），也不含 BRACS val/test。
- Part B 每张 WSI 在低分辨缩略图上过滤纯白背景（组织占比 >= 0.35），按等效显微视野
  （1720x1290 @ 0.5 um/px）均匀采样最多 max_per_wsi 张不重叠视野，保存为 384x384 JPEG。
- 按来源 WSI 划出约 5% 作为无标签验证集（用于监控预蒸馏的样本外特征余弦相似度），
  其余约 95% 作为无标签训练集，严格 WSI 零交集。
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import tiffslide
from PIL import Image

PHOTOS_W, PHOTOS_H, PHOTOS_MPP = 2048, 1536, 0.42
BRACS_TRAIN_FOLDERS = ("0_N", "1_PB", "5_DCIS", "6_IC")


def parse_float(val, default=0.5):
    if val is None or val == "":
        return float(default)
    return float(str(val).strip().replace(",", "."))


def is_tissue_patch(thumb_crop_rgb, min_tissue_ratio=0.35):
    """简单稳健的 H&E 组织判别：过滤纯白背景与黑边。"""
    arr = np.asarray(thumb_crop_rgb, dtype=np.float32) / 255.0
    # 亮度不过白且不过黑，或者有一定色彩饱和度（H&E 偏紫/粉）
    gray = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    tissue = ((gray < 0.88) & (gray > 0.08)) | (sat > 0.08)
    return float(tissue.mean()) >= min_tissue_ratio


def extract_partb_unlabeled(wsi_dir, out_img_dir, max_per_wsi=250, out_size=384, seed=0):
    wsi_dir = Path(wsi_dir)
    out_img_dir = Path(out_img_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records = []
    svs_files = sorted(wsi_dir.glob("*.svs"))
    for svs_path in svs_files:
        wsi_id = f"partb:{svs_path.stem}"
        with tiffslide.TiffSlide(str(svs_path)) as slide:
            w0, h0 = slide.dimensions
            mpp_x = parse_float(slide.properties.get("tiffslide.mpp-x"), 0.5)
            fov_w = int(round(PHOTOS_W * PHOTOS_MPP / mpp_x))
            fov_h = int(round(PHOTOS_H * PHOTOS_MPP / mpp_x))

            # 用低分辨缩略图快速筛选有组织的格子
            scale = 1.0 / 32.0
            tw, th = max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))
            thumb = slide.get_thumbnail((tw, th)).convert("RGB")
            actual_w, actual_h = thumb.size
            sx, sy = actual_w / float(w0), actual_h / float(h0)

            candidates = []
            for y in range(0, h0 - fov_h + 1, fov_h):
                for x in range(0, w0 - fov_w + 1, fov_w):
                    tx0, ty0 = int(x * sx), int(y * sy)
                    tx1, ty1 = max(tx0 + 1, int((x + fov_w) * sx)), max(ty0 + 1, int((y + fov_h) * sy))
                    crop_t = thumb.crop((tx0, ty0, tx1, ty1))
                    if is_tissue_patch(crop_t, min_tissue_ratio=0.35):
                        candidates.append((x, y))

            if len(candidates) > max_per_wsi:
                chosen_idx = rng.choice(len(candidates), size=max_per_wsi, replace=False)
                chosen = [candidates[i] for i in sorted(chosen_idx)]
            else:
                chosen = candidates

            slide_dir = out_img_dir / svs_path.stem
            slide_dir.mkdir(parents=True, exist_ok=True)
            for idx, (x, y) in enumerate(chosen):
                out_file = slide_dir / f"{svs_path.stem}_{idx:04d}.jpg"
                if not out_file.is_file():
                    reg = slide.read_region((x, y), 0, (fov_w, fov_h)).convert("RGB")
                    reg = reg.resize((out_size, out_size), Image.BILINEAR)
                    reg.save(out_file, format="JPEG", quality=95)
                records.append({
                    "path": str(out_file.resolve()),
                    "source": "bach_partb_wsi",
                    "group_id": wsi_id,
                    "x": int(x),
                    "y": int(y),
                })
        print(f"  {svs_path.name}: tissue_candidates={len(candidates)} -> kept={len(chosen)}", flush=True)
    return records


def collect_bracs_train(bracs_dir):
    bracs_train = Path(bracs_dir) / "train"
    records = []
    for folder in BRACS_TRAIN_FOLDERS:
        fdir = bracs_train / folder
        if not fdir.is_dir():
            raise FileNotFoundError(f"缺少 BRACS train 目录：{fdir}")
        for p in sorted(fdir.iterdir()):
            if not p.is_file():
                continue
            # BRACS 文件名如 BRACS_1234_N_1.png -> WSI ID = BRACS_1234
            parts = p.stem.split("_")
            wsi_id = f"bracs:{parts[0]}_{parts[1]}" if len(parts) >= 2 else f"bracs:{p.stem}"
            records.append({
                "path": str(p.resolve()),
                "source": "bracs_train",
                "group_id": wsi_id,
            })
    return records


def split_train_val_by_group(records, val_frac=0.05, seed=0):
    rng = np.random.default_rng(seed)
    by_src = {}
    for r in records:
        by_src.setdefault(r["source"], set()).add(r["group_id"])

    val_groups = set()
    for src, gset in sorted(by_src.items()):
        glist = sorted(gset)
        rng.shuffle(glist)
        n_val = max(1, int(round(len(glist) * val_frac)))
        val_groups.update(glist[:n_val])

    train_recs = [r for r in records if r["group_id"] not in val_groups]
    val_recs = [r for r in records if r["group_id"] in val_groups]
    tr_g = {r["group_id"] for r in train_recs}
    va_g = {r["group_id"] for r in val_recs}
    if tr_g & va_g:
        raise ValueError("无标签 train/val 存在 WSI 重叠。")
    return train_recs, val_recs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi-dir", default="ICIAR2018_BACH_Challenge/WSI")
    parser.add_argument("--bracs-dir", default="BRACS_pre2048")
    parser.add_argument("--output-dir", default=".scratch/distill-stage-b-20261215")
    parser.add_argument("--max-per-wsi", type=int, default=250)
    parser.add_argument("--out-size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Extracting Part B WSI unlabeled FOVs...", flush=True)
    partb_recs = extract_partb_unlabeled(
        args.wsi_dir, out_dir / "pool_images" / "partb",
        max_per_wsi=args.max_per_wsi, out_size=args.out_size, seed=args.seed,
    )
    print("Collecting BRACS official train images...", flush=True)
    bracs_recs = collect_bracs_train(args.bracs_dir)
    all_recs = partb_recs + bracs_recs
    train_recs, val_recs = split_train_val_by_group(all_recs, val_frac=0.05, seed=args.seed)

    manifest = {
        "schema": "stage-b-unlabeled-pool-v1",
        "seed": args.seed,
        "max_per_wsi": args.max_per_wsi,
        "out_size": args.out_size,
        "n_partb": len(partb_recs),
        "n_bracs_train": len(bracs_recs),
        "n_total": len(all_recs),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "notes": [
            "Strictly excludes all BACH Photos (both 320 CV pool and 80 sealed test) and BRACS val/test.",
            "Part B patient independence from BACH Photos is unverified (pixel-level direct crop not found).",
        ],
        "train": train_recs,
        "val": val_recs,
    }
    mpath = out_dir / "unlabeled_pool_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done! partb={len(partb_recs)}, bracs_train={len(bracs_recs)}, "
          f"total={len(all_recs)} (train={len(train_recs)}, val={len(val_recs)}) -> {mpath}", flush=True)


if __name__ == "__main__":
    main()

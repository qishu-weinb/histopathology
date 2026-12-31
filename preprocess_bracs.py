# -*- coding: utf-8 -*-
"""BRACS 离线预缩放：长边超过 cap 的图等比缩到 cap，输出到新目录，不覆盖原图。

理由与数据依据见 docs/bracs_preprocessing_20261024.md。
- 只缩放、不裁剪、不补边（宽高比保持原样，拉伸在训练/评估 transform 里做）；
- 长边 <= cap 的图直接复制（无损、省时）；
- 已存在的输出跳过，可重复运行（中断后续跑）。

用法：
    python preprocess_bracs.py
    python preprocess_bracs.py --src-root G:\light_net\BRACS --dst-root G:\light_net\BRACS_pre2048 --cap 2048
"""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # BRACS 有 4 张 >8947 万像素的图，PIL 默认上限会拒读


def process_one(src: str, dst: str, cap: int) -> str:
    s, d = Path(src), Path(dst)
    if d.exists():
        return "skip"
    d.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(s) as im:
        w, h = im.size
        if max(w, h) <= cap:
            shutil.copyfile(s, d)
            return "copy"
        im = im.convert("RGB")
        if w >= h:
            nw, nh = cap, max(1, round(h * cap / w))
        else:
            nh, nw = cap, max(1, round(w * cap / h))
        im = im.resize((nw, nh), Image.LANCZOS)
        im.save(d, format="PNG")
        return "resize"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=r"G:\light_net\BRACS")
    ap.add_argument("--dst-root", default=r"G:\light_net\BRACS_pre2048")
    ap.add_argument("--cap", type=int, default=2048,
                    help="长边上限；超过才等比缩放，不超过原样复制")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src_root, dst_root = Path(args.src_root), Path(args.dst_root)
    tasks = []
    for split_dir in sorted(src_root.iterdir()):
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir()):
                tasks.append((str(f), str(
                    dst_root / split_dir.name / cls_dir.name / f.name)))

    from collections import Counter
    stats = Counter()
    srcs = [t[0] for t in tasks]
    dsts = [t[1] for t in tasks]
    caps = [args.cap] * len(tasks)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for outcome in ex.map(process_one, srcs, dsts, caps):
            stats[outcome] += 1
            n = sum(stats.values())
            if n % 200 == 0:
                print(f"{n}/{len(tasks)} {dict(stats)}", flush=True)

    print(f"完成：共 {len(tasks)} 张，copy={stats['copy']} "
          f"resize={stats['resize']} skip={stats['skip']}", flush=True)


if __name__ == "__main__":
    main()

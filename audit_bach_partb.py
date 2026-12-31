# -*- coding: utf-8 -*-
"""BACH Part B WSI 只读核实脚本：
1. 读取 30 张 .svs 元数据（尺寸、层级、MPP）。
2. 统一解析 A01-A10 XML 标注多边形，统计类别数量与可裁剪等效视野/图块数。
3. 生成 A01-A10 标注叠加缩略图供目检。
4. 用 GPU 加速多方向归一化互相关（NCC）检查 400 张 Part A Photos 是否直接截自 Part B WSI。
"""
import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import tiffslide
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

PHOTOS_MPP = 0.42
PHOTOS_W, PHOTOS_H = 2048, 1536

LABEL_MAP = {
    "benign": "Benign",
    "benign1": "Benign",
    "carcinoma in situ": "InSitu",
    "carcinoma in situ1": "InSitu",
    "in situ carcinoma": "InSitu",
    "invasive carcinoma": "Invasive",
    "invasive carcinoma1": "Invasive",
    "carcinoma invasive": "Invasive",
}

CLASS_COLORS = {
    "Benign": (0, 200, 0),
    "InSitu": (255, 165, 0),
    "Invasive": (220, 20, 60),
}


def parse_float(val, default=0.0):
    if val is None or val == "":
        return float(default)
    return float(str(val).strip().replace(",", "."))


def normalize_xml_label(raw_text):
    key = " ".join((raw_text or "").strip().lower().split())
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    raise ValueError(f"未识别的 XML 标签：{raw_text!r}")


def parse_bach_xml(xml_path):
    """兼容 A01（Attribute）与 A02-A10（Region@Text）的 BACH XML 解析器。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    mpp = parse_float(root.attrib.get("MicronsPerPixel"), 0.0)
    regions = []
    for region in root.findall(".//Region"):
        raw_label = (region.attrib.get("Text") or "").strip()
        if not raw_label:
            attrs = region.findall(".//Attribute")
            vals = [(a.attrib.get("Value") or a.attrib.get("Name") or "").strip() for a in attrs]
            vals = [v for v in vals if v]
            raw_label = vals[0] if vals else ""
        cls_name = normalize_xml_label(raw_label)
        verts = []
        for v in region.findall(".//Vertex"):
            verts.append((float(v.attrib["X"]), float(v.attrib["Y"])))
        if len(verts) < 3:
            continue
        poly = Polygon(verts)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty or poly.area <= 0:
            continue
        regions.append({"class": cls_name, "raw_label": raw_label, "polygon": poly, "vertices": verts})
    return mpp, regions


def count_non_overlapping_crops(regions, crop_w, crop_h, min_coverage=0.7):
    """按给定窗口尺寸与最小多边形覆盖率统计每类可裁剪的不重叠图块数。"""
    counts = Counter()
    for reg in regions:
        poly = reg["polygon"]
        minx, miny, maxx, maxy = poly.bounds
        x = minx
        while x + crop_w <= maxx + crop_w * 0.3:
            y = miny
            while y + crop_h <= maxy + crop_h * 0.3:
                tile = box(x, y, x + crop_w, y + crop_h)
                cov = poly.intersection(tile).area / (crop_w * crop_h)
                if cov >= min_coverage:
                    counts[reg["class"]] += 1
                y += crop_h
            x += crop_w
    return dict(counts)


def save_overlay_thumbnail(slide, regions, out_path, max_dim=1200):
    w0, h0 = slide.dimensions
    scale = max_dim / float(max(w0, h0))
    tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    thumb = slide.get_thumbnail((tw, th)).convert("RGB")
    actual_w, actual_h = thumb.size
    sx, sy = actual_w / float(w0), actual_h / float(h0)
    draw = ImageDraw.Draw(thumb)
    for reg in regions:
        pts = [(x * sx, y * sy) for x, y in reg["vertices"]]
        if len(pts) >= 3:
            pts.append(pts[0])
            draw.line(pts, fill=CLASS_COLORS[reg["class"]], width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumb.save(out_path)


def run_template_matching(wsi_paths, photos_root, device, target_um_per_px=30.0):
    """用 GPU 归一化互相关（4 个 90° 旋转方向）检测 400 张 Photos 是否截自 30 张 WSI。"""
    # 物理尺寸：Photos 2048*0.42 = 860.16 um, 1536*0.42 = 645.12 um
    tpl_w = max(8, int(round(PHOTOS_W * PHOTOS_MPP / target_um_per_px)))
    tpl_h = max(8, int(round(PHOTOS_H * PHOTOS_MPP / target_um_per_px)))

    photo_files = sorted(photos_root.glob("*/*.tif"))
    templates_0 = []  # (N, 3, tpl_h, tpl_w)
    templates_90 = []  # (N, 3, tpl_w, tpl_h)
    photo_names = []
    for p in photo_files:
        photo_names.append(f"{p.parent.name}/{p.name}")
        with Image.open(p) as im:
            im_rgb = im.convert("RGB").resize((tpl_w, tpl_h), Image.BILINEAR)
            arr = np.asarray(im_rgb, dtype=np.float32) / 255.0  # (H, W, 3)
        t0 = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
        t180 = torch.flip(t0, dims=[1, 2])
        t90 = torch.rot90(t0, k=1, dims=[1, 2])
        t270 = torch.rot90(t0, k=3, dims=[1, 2])
        templates_0.append(t0)
        templates_0.append(t180)
        templates_90.append(t90)
        templates_90.append(t270)

    def _norm_bank(t_list):
        bank = torch.stack(t_list).to(device)  # (2N, 3, H, W)
        mean = bank.mean(dim=(1, 2, 3), keepdim=True)
        centered = bank - mean
        norm = torch.sqrt((centered ** 2).sum(dim=(1, 2, 3), keepdim=True)).clamp_min(1e-6)
        return centered / norm

    bank_0 = _norm_bank(templates_0)   # 偶数=0°, 奇数=180°
    bank_90 = _norm_bank(templates_90) # 偶数=90°, 奇数=270°
    n_photos = len(photo_names)
    best_scores = np.full(n_photos, -1.0, dtype=np.float32)
    best_matches = [None] * n_photos

    def _match_bank(img_t, bank, rot_labels, slide_name):
        # img_t: (1, 3, H, W)
        _, _, kh, kw = bank.shape
        if img_t.shape[2] < kh or img_t.shape[3] < kw:
            return
        ones = torch.ones((1, 3, kh, kw), device=device, dtype=torch.float32)
        n_pix = float(3 * kh * kw)
        sum_x = F.conv2d(img_t, ones)  # (1, 1, oh, ow)
        sum_x2 = F.conv2d(img_t * img_t, ones)
        var_x = (sum_x2 - (sum_x * sum_x) / n_pix).clamp_min(1e-6)
        std_x = torch.sqrt(var_x)  # (1, 1, oh, ow)
        # 过滤纯白背景（方差极小的区域）
        valid_mask = var_x > (0.01 * n_pix)

        with torch.inference_mode():
            # 分批避免显存峰值
            for start in range(0, bank.shape[0], 100):
                sub = bank[start:start + 100]
                dot = F.conv2d(img_t, sub)  # (1, B, oh, ow)
                ncc = dot / std_x
                ncc = torch.where(valid_mask, ncc, torch.full_like(ncc, -1.0))
                max_vals, max_pos = ncc.view(sub.shape[0], -1).max(dim=1)
                ow = ncc.shape[3]
                max_vals_cpu = max_vals.cpu().numpy()
                max_pos_cpu = max_pos.cpu().numpy()
                for j, score in enumerate(max_vals_cpu):
                    idx = start + j
                    p_idx = idx // 2
                    rot = rot_labels[idx % 2]
                    if score > best_scores[p_idx]:
                        best_scores[p_idx] = float(score)
                        pos = int(max_pos_cpu[j])
                        best_matches[p_idx] = {
                            "photo": photo_names[p_idx],
                            "wsi": slide_name,
                            "ncc": round(float(score), 4),
                            "rot_deg": rot,
                            "thumb_y": pos // ow,
                            "thumb_x": pos % ow,
                        }

    for svs_path in wsi_paths:
        with tiffslide.TiffSlide(str(svs_path)) as slide:
            w0, h0 = slide.dimensions
            mpp_x = parse_float(slide.properties.get("tiffslide.mpp-x"), 0.466667)
            mpp_y = parse_float(slide.properties.get("tiffslide.mpp-y"), 0.466667)
            tw = max(16, int(round(w0 * mpp_x / target_um_per_px)))
            th = max(16, int(round(h0 * mpp_y / target_um_per_px)))
            thumb = slide.get_thumbnail((tw, th)).convert("RGB").resize((tw, th), Image.BILINEAR)
            arr = np.asarray(thumb, dtype=np.float32) / 255.0
            img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            _match_bank(img_t, bank_0, [0, 180], svs_path.name)
            _match_bank(img_t, bank_90, [90, 270], svs_path.name)

    sorted_matches = sorted(best_matches, key=lambda m: -m["ncc"])
    return {
        "target_um_per_px": target_um_per_px,
        "template_px": [tpl_w, tpl_h],
        "n_photos": n_photos,
        "n_wsis": len(wsi_paths),
        "max_ncc": float(best_scores.max()),
        "p95_ncc": float(np.percentile(best_scores, 95)),
        "median_ncc": float(np.median(best_scores)),
        "count_ncc_ge_0_85": int((best_scores >= 0.85).sum()),
        "count_ncc_ge_0_75": int((best_scores >= 0.75).sum()),
        "top20_matches": sorted_matches[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi-dir", default="ICIAR2018_BACH_Challenge/WSI")
    parser.add_argument("--photos-dir", default="ICIAR2018_BACH_Challenge/Photos")
    parser.add_argument("--output-dir", default=".scratch/partb-audit-20261214")
    args = parser.parse_args()

    wsi_dir = Path(args.wsi_dir)
    photos_dir = Path(args.photos_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    svs_files = sorted(wsi_dir.glob("*.svs"))
    wsi_meta = []
    xml_summary = []
    total_fov_crops = Counter()
    total_patch512_crops = Counter()
    total_polygons = Counter()

    for svs in svs_files:
        with tiffslide.TiffSlide(str(svs)) as slide:
            mpp_x = parse_float(slide.properties.get("tiffslide.mpp-x"), 0.0)
            mpp_y = parse_float(slide.properties.get("tiffslide.mpp-y"), 0.0)
            info = {
                "file": svs.name,
                "dimensions": list(slide.dimensions),
                "level_count": slide.level_count,
                "mpp_x": mpp_x,
                "mpp_y": mpp_y,
                "has_xml": svs.with_suffix(".xml").is_file(),
            }
            wsi_meta.append(info)
            xml_path = svs.with_suffix(".xml")
            if xml_path.is_file():
                xml_mpp, regions = parse_bach_xml(xml_path)
                eff_mpp = mpp_x if mpp_x > 0 else (xml_mpp if xml_mpp > 0 else 0.466667)
                fov_w = PHOTOS_W * PHOTOS_MPP / eff_mpp
                fov_h = PHOTOS_H * PHOTOS_MPP / eff_mpp
                p512 = 512.0 * PHOTOS_MPP / eff_mpp
                fov_c = count_non_overlapping_crops(regions, fov_w, fov_h, min_coverage=0.7)
                p512_c = count_non_overlapping_crops(regions, p512, p512, min_coverage=0.7)
                poly_c = dict(Counter(r["class"] for r in regions))
                total_fov_crops.update(fov_c)
                total_patch512_crops.update(p512_c)
                total_polygons.update(poly_c)
                xml_summary.append({
                    "file": svs.name,
                    "xml_mpp": xml_mpp,
                    "slide_mpp_x": mpp_x,
                    "polygons": poly_c,
                    "fov_crops_cov70": fov_c,
                    "patch512_crops_cov70": p512_c,
                })
                save_overlay_thumbnail(slide, regions, out_dir / "thumbnails" / f"{svs.stem}_overlay.png")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    match_report = run_template_matching(svs_files, photos_dir, device=device, target_um_per_px=30.0)

    report = {
        "n_svs": len(svs_files),
        "n_annotated": len(xml_summary),
        "wsi_meta": wsi_meta,
        "xml_summary": xml_summary,
        "total_polygons": dict(total_polygons),
        "total_fov_crops_cov70": dict(total_fov_crops),
        "total_patch512_crops_cov70": dict(total_patch512_crops),
        "template_matching": match_report,
    }
    report_path = out_dir / "partb_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mpps = sorted({round(m["mpp_x"], 6) for m in wsi_meta})
    print(f"WSI 数量: {len(svs_files)} (有标注 {len(xml_summary)}), MPP_x 集合: {mpps}")
    print(f"多边形汇总: {dict(total_polygons)}")
    print(f"等效显微视野(约1843x1382, cov>=0.7)可裁数: {dict(total_fov_crops)}")
    print(f"512等效局部图块(cov>=0.7)可裁数: {dict(total_patch512_crops)}")
    print(f"模板匹配(400 Photos x 30 WSI, 4旋转): max_ncc={match_report['max_ncc']:.4f}, "
          f"p95={match_report['p95_ncc']:.4f}, median={match_report['median_ncc']:.4f}, "
          f">=0.85: {match_report['count_ncc_ge_0_85']}, >=0.75: {match_report['count_ncc_ge_0_75']}")
    print("Top 5 候选匹配:")
    for item in match_report["top20_matches"][:5]:
        print(" ", item)


if __name__ == "__main__":
    main()

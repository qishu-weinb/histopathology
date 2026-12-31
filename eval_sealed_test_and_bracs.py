# -*- coding: utf-8 -*-
"""出口 A：047 五折集成 vs R 五折集成 vs Midnight-12k 五折集成在封存 BACH test(80) 与 BRACS test(326) 的最终评估。

严格口径与隔离检查：
- 核对 cv_manifest['test_sealed']（80 张）与冻结 split.json['test'] 一致，且与 320 张 CV 池文件/患者组零重叠。
- 核对 BRACS_pre2048/test（326 张）与 BRACS_pre2048/train（047 B-1 无标签池所用）WSI 零重叠。
- 严格校验每折 best.pt 的结构参数（fusion, 4 类, class_labels 顺序, 384 stretch），strict=True 加载。
- 只读推理（无任何训练、无阈值调优、无 TTA），输出：
    1) 5 折概率平均集成指标 + 5 折单模均值/区间；
    2) 047 集成 vs R 集成的精确 McNemar 检验与配对宏 F1 bootstrap；
    3) 并列对比 2026-11-23 已存的 R_s0 与 038_s0 单 seed 预测结果；
    4) Midnight-12k 老师（仅在 320 CV 池 5 折拟合）在相同 80 / 326 / 406 上的参考上界。
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import train
from cv_grouped_splits import compute_oof_metrics, mcnemar_exact, paired_macro_f1_bootstrap
from experiment_io import file_sha256
from extract_teacher_features import MODEL_SPECS, build_transform, forward_teacher, load_teacher_model
from image_preprocessing import resize_transform
from model import load_model_state
from model_factory import build_model
from train_cv_distill_a import load_midnight_whole_features

BACH_CLASS_LABELS = ["Benign", "InSitu", "Invasive", "Normal"]

HIST_CSV = {
    "R_s0": {
        "bach": ".scratch/bracs-heldout-eval/predictions_R_s0_bach_test_20261123_121102.csv",
        "bracs": ".scratch/bracs-heldout-eval/predictions_R_s0_test_20261123_113159.csv",
    },
    "038_s0": {
        "bach": ".scratch/bracs-heldout-eval/predictions_038_s0_bach_test_20261123_121138.csv",
        "bracs": ".scratch/bracs-heldout-eval/predictions_038_s0_test_20261123_113427.csv",
    },
}


class ImagePathDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p = self.items[idx]["path"]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(self.items[idx]["label"])


def verify_bach_test_isolation(cv_manifest, ref_split_path):
    ref = json.loads(Path(ref_split_path).read_text(encoding="utf-8"))
    ref_test = sorted(ref["test"], key=lambda r: (int(r["label"]), r["file"]))
    sealed = sorted(cv_manifest["test_sealed"], key=lambda r: (int(r["label"]), r["file"]))
    if len(sealed) != 80 or sealed != ref_test:
        raise ValueError("cv_manifest['test_sealed'] 与冻结 split.json['test'] 不一致。")
    pool_files = {r["file"].replace("\\", "/") for r in cv_manifest["pool"]}
    test_files = {r["file"].replace("\\", "/") for r in sealed}
    if pool_files & test_files:
        raise ValueError("BACH 320 CV 池与 80 测试集存在文件重叠。")
    pool_groups = {r["group_id"] for r in cv_manifest["pool"]}
    test_groups = {r["group_id"] for r in sealed}
    if pool_groups & test_groups:
        raise ValueError("BACH 320 CV 池与 80 测试集存在患者/分组重叠。")

    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    items = []
    for r in sealed:
        rel = r["file"].replace("\\", "/")
        p = photos_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"缺少 BACH test 图片：{p}")
        items.append({
            "source": "bach",
            "filename": Path(rel).name,
            "wsi_id": r["source_id"],
            "folder_class": Path(rel).parts[0],
            "label": int(r["label"]),
            "path": str(p),
        })
    return items


def enumerate_bracs_test_and_check_overlap(bracs_dir):
    bracs_dir = Path(bracs_dir)
    train_root = bracs_dir / "train"
    test_root = bracs_dir / "test"

    def _scan(root):
        folders = sorted(e for e in os.listdir(root) if os.path.isdir(root / e))
        if folders != sorted(train.BRACS_CLASS_TO_BACH):
            raise ValueError(f"{root} 目录结构异常：{folders}")
        rows = []
        for folder in folders:
            label = train.BRACS_CLASS_TO_BACH[folder]
            for fn in sorted(os.listdir(root / folder)):
                m = train.BRACS_FILENAME.fullmatch(fn)
                if not m or m[2] != train.BRACS_SUBTYPE[folder]:
                    raise ValueError(f"BRACS 文件名异常：{folder}/{fn}")
                rows.append({
                    "source": "bracs",
                    "filename": fn,
                    "wsi_id": m[1],
                    "folder_class": folder,
                    "label": int(label),
                    "path": str(root / folder / fn),
                })
        return rows

    train_items = _scan(train_root)
    test_items = _scan(test_root)
    train_wsis = {r["wsi_id"] for r in train_items}
    test_wsis = {r["wsi_id"] for r in test_items}
    overlap = train_wsis & test_wsis
    if overlap:
        raise ValueError(f"BRACS train 与 test 存在 WSI 重叠：{sorted(overlap)[:5]}")
    if len(test_items) != 326:
        raise ValueError(f"预期 BRACS test 326 张，实际 {len(test_items)}")
    return test_items


def load_validated_fusion_model(ckpt_path, device):
    state, stored = load_model_state(str(ckpt_path), "cpu")
    if not isinstance(stored, dict) or not stored:
        raise ValueError(f"缺少 checkpoint args：{ckpt_path}")
    if stored.get("model_variant") != "fusion":
        raise ValueError(f"非 fusion 权重：{stored.get('model_variant')}")
    if int(stored.get("num_classes", -1)) != 4:
        raise ValueError(f"num_classes 应为 4：{stored.get('num_classes')}")
    if list(stored.get("class_labels") or []) != BACH_CLASS_LABELS:
        raise ValueError(f"class_labels 顺序不符：{stored.get('class_labels')}")
    if stored.get("resize_mode") != "stretch" or int(stored.get("input_size", -1)) != 384:
        raise ValueError(f"预处理口径不符：{stored.get('resize_mode')} / {stored.get('input_size')}")

    model = build_model(
        num_classes=4,
        fusion_dim=stored["fusion_dim"],
        dropout=stored["dropout"],
        se_ratio=stored["se_ratio"],
        pretrained=False,
        vit_variant=stored["vit_variant"],
        ordinal=False,
        model_variant="fusion",
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def predict_model_probs(model, items, transform, device, batch_size=16, workers=0):
    ds = ImagePathDataset(items, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    outs = []
    for x, _ in loader:
        logits = model(x.to(device))
        outs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate_5fold_ensemble(ckpt_paths, items, device, batch_size=16):
    tf = transforms.Compose([
        resize_transform(384, "stretch"),
        transforms.ToTensor(),
        transforms.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD),
    ])
    y = np.array([it["label"] for it in items], dtype=np.int64)
    fold_probs = []
    fold_metrics = []
    for idx, p in enumerate(ckpt_paths):
        model = load_validated_fusion_model(p, device)
        probs = predict_model_probs(model, items, tf, device, batch_size=batch_size)
        fold_probs.append(probs)
        m = compute_oof_metrics(y, probs)
        fold_metrics.append({"fold": idx, "sha256_12": file_sha256(p)[:12], **m})
    ens_probs = np.mean(np.stack(fold_probs, axis=0), axis=0)
    ens_metrics = compute_oof_metrics(y, ens_probs)
    return ens_probs, ens_metrics, fold_metrics, fold_probs


def evaluate_midnight_5fold_ensemble(cv_manifest, teacher_cache, items, device, hf_home="G:/hf_cache",
                                     c_val=0.001, batch_size=32):
    all_feats, _ = load_midnight_whole_features(cv_manifest, teacher_cache)
    y_pool = np.array([int(r["label"]) for r in cv_manifest["pool"]], dtype=np.int64)

    model, num_regs, _ = load_teacher_model("midnight", device, hf_home)
    tf = build_transform(MODEL_SPECS["midnight"])
    ds = ImagePathDataset(items, tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    use_fp16 = device.startswith("cuda")
    test_feats = []
    for x, _ in loader:
        c_b, m_b = forward_teacher(model, x, num_regs, device, use_fp16)
        test_feats.append(torch.cat([c_b, m_b], dim=1).numpy())
    X_test = np.concatenate(test_feats, axis=0).astype(np.float32)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    y_test = np.array([it["label"] for it in items], dtype=np.int64)
    fold_probs = []
    fold_metrics = []
    for fold in cv_manifest["repeats"][0]["folds"]:
        tr = fold["train_indices"]
        sc = StandardScaler()
        X_tr = sc.fit_transform(all_feats[tr])
        X_te = sc.transform(X_test)
        clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", random_state=int(fold["fold"]))
        clf.fit(X_tr, y_pool[tr])
        probs = clf.predict_proba(X_te)
        fold_probs.append(probs)
        fold_metrics.append({"fold": fold["fold"], **compute_oof_metrics(y_test, probs)})
    ens_probs = np.mean(np.stack(fold_probs, axis=0), axis=0)
    return ens_probs, compute_oof_metrics(y_test, ens_probs), fold_metrics


def load_historical_csv_aligned(csv_path, items):
    by_key = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["folder_class"], row["filename"])
            by_key[key] = (
                int(row["true_label"]),
                np.array([float(row[f"prob_{c}"]) for c in range(4)], dtype=np.float64),
            )
    probs = []
    for it in items:
        key = (it["folder_class"], it["filename"])
        lbl, p = by_key[key]
        if lbl != it["label"]:
            raise ValueError(f"历史预测标签不符：{key}")
        probs.append(p)
    return np.stack(probs, axis=0)


def write_predictions_csv(out_path, items, probs):
    preds = probs.argmax(axis=1)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "wsi_id", "folder_class", "true_label", "pred_label",
                    "prob_0", "prob_1", "prob_2", "prob_3", "source"])
        for it, pred, p in zip(items, preds, probs):
            w.writerow([
                it["filename"], it["wsi_id"], it["folder_class"], it["label"], int(pred),
                f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}", f"{p[3]:.6f}", it["source"],
            ])


def summarize_fold_stats(fold_metrics):
    accs = [m["acc"] for m in fold_metrics]
    f1s = [m["macro_f1"] for m in fold_metrics]
    aucs = [m["macro_auc"] for m in fold_metrics]
    return {
        "acc_mean": round(float(np.mean(accs)), 6), "acc_std": round(float(np.std(accs)), 6),
        "f1_mean": round(float(np.mean(f1s)), 6), "f1_std": round(float(np.std(f1s)), 6),
        "auc_mean": round(float(np.mean(aucs)), 6), "auc_std": round(float(np.std(aucs)), 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--ref-split", default="checkpoints_bach_ref032_20261029/seed0/split.json")
    parser.add_argument("--bracs-dir", default="BRACS_pre2048")
    parser.add_argument("--r-dir", default=".scratch/cv-5x3-20261214/baseline_r")
    parser.add_argument("--m047-dir", default=".scratch/cv-5x3-20261214/distill_stage_b_047")
    parser.add_argument("--teacher-cache", default=".scratch/teacher-features-midnight-20261214")
    parser.add_argument("--output-dir", default=".scratch/cv-5x3-20261214/final_eval_exit_a")
    parser.add_argument("--hf-home", default="G:/hf_cache")
    parser.add_argument("--skip-teacher", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv_manifest = json.loads(Path(args.cv_manifest).read_text(encoding="utf-8"))
    bach_items = verify_bach_test_isolation(cv_manifest, args.ref_split)
    bracs_items = enumerate_bracs_test_and_check_overlap(args.bracs_dir)
    all_items = bach_items + bracs_items
    n_bach = len(bach_items)
    y_all = np.array([it["label"] for it in all_items], dtype=np.int64)
    y_bach, y_bracs = y_all[:n_bach], y_all[n_bach:]

    r_ckpts = [Path(args.r_dir) / f"rep0_fold{i}" / "best.pt" for i in range(5)]
    m047_ckpts = [Path(args.m047_dir) / f"rep0_fold{i}" / "best.pt" for i in range(5)]

    r_probs_all, _, r_fold_all, r_fold_probs = evaluate_5fold_ensemble(r_ckpts, all_items, device)
    m047_probs_all, _, m047_fold_all, m047_fold_probs = evaluate_5fold_ensemble(m047_ckpts, all_items, device)

    results = {"models": {}, "paired_tests": {}}

    def _pack_model(name, probs_all, fold_probs_list=None):
        p_bach, p_bracs = probs_all[:n_bach], probs_all[n_bach:]
        entry = {
            "bach_test_80": compute_oof_metrics(y_bach, p_bach),
            "bracs_test_326": compute_oof_metrics(y_bracs, p_bracs),
            "mix_406": compute_oof_metrics(y_all, probs_all),
        }
        if fold_probs_list is not None:
            b_folds = [compute_oof_metrics(y_bach, fp[:n_bach]) for fp in fold_probs_list]
            r_folds = [compute_oof_metrics(y_bracs, fp[n_bach:]) for fp in fold_probs_list]
            m_folds = [compute_oof_metrics(y_all, fp) for fp in fold_probs_list]
            entry["single_fold_stats"] = {
                "bach_test_80": summarize_fold_stats(b_folds),
                "bracs_test_326": summarize_fold_stats(r_folds),
                "mix_406": summarize_fold_stats(m_folds),
            }
        results["models"][name] = entry

    _pack_model("R_5fold_ensemble", r_probs_all, r_fold_probs)
    _pack_model("047_5fold_ensemble", m047_probs_all, m047_fold_probs)

    mid_probs_all = None
    if not args.skip_teacher:
        mid_probs_all, _, _ = evaluate_midnight_5fold_ensemble(
            cv_manifest, args.teacher_cache, all_items, device, hf_home=args.hf_home
        )
        _pack_model("Midnight12k_5fold_LP_ensemble", mid_probs_all)

    for hname, paths in HIST_CSV.items():
        if Path(paths["bach"]).is_file() and Path(paths["bracs"]).is_file():
            hp_bach = load_historical_csv_aligned(paths["bach"], bach_items)
            hp_bracs = load_historical_csv_aligned(paths["bracs"], bracs_items)
            _pack_model(hname, np.concatenate([hp_bach, hp_bracs], axis=0))

    # 配对检验：047 5折集成 vs R 5折集成
    for split_name, sl in [("bach_test_80", slice(0, n_bach)), ("bracs_test_326", slice(n_bach, None)), ("mix_406", slice(None, None))]:
        yt = y_all[sl]
        pa = r_probs_all[sl].argmax(axis=1)
        pb = m047_probs_all[sl].argmax(axis=1)
        results["paired_tests"][f"047_vs_R_{split_name}"] = {
            "mcnemar": mcnemar_exact(yt, pa, pb),
            "bootstrap_f1": paired_macro_f1_bootstrap(yt, pa, pb, n_boot=5000, seed=0),
        }
        if mid_probs_all is not None:
            pm = mid_probs_all[sl].argmax(axis=1)
            results["paired_tests"][f"Midnight_vs_047_{split_name}"] = {
                "mcnemar": mcnemar_exact(yt, pb, pm),
                "bootstrap_f1": paired_macro_f1_bootstrap(yt, pb, pm, n_boot=5000, seed=0),
            }

    results["caveats"] = [
        "BACH test 80 张在 032 及更早批次已被开发评估过；047 与 R 5 折模型均从未在该 80 张上训练或选模，但未知患者独立性未验证。",
        "BRACS test 326 张曾被 026/027/028 反复报告，且 028 初始化使用 BRACS val 选模、047 B-1 无标签预蒸馏使用了 BRACS train（与 BRACS test WSI 零交集）；BRACS 侧为跨库诊断性评估。",
        "Midnight-12k 5 折线性探针仅在 BACH 320 张 CV 池上拟合，未见过任何 BRACS 标签，其 BRACS test 结果为零样本跨库迁移参考。",
    ]

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions_csv(out_dir / f"predictions_R_5fold_{ts}.csv", all_items, r_probs_all)
    write_predictions_csv(out_dir / f"predictions_047_5fold_{ts}.csv", all_items, m047_probs_all)
    if mid_probs_all is not None:
        write_predictions_csv(out_dir / f"predictions_Midnight_5fold_{ts}.csv", all_items, mid_probs_all)
    out_json = out_dir / f"summary_exit_a_{ts}.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved results -> {out_json}")
    for mname, info in results["models"].items():
        b, br, mx = info["bach_test_80"], info["bracs_test_326"], info["mix_406"]
        print(f"{mname:30s} | BACH80: F1={b['macro_f1']:.4f} AUC={b['macro_auc']:.4f} ACC={b['acc']:.4f} c2nm={b['cancer_to_nonmalignant']:2d} "
              f"| BRACS326: F1={br['macro_f1']:.4f} AUC={br['macro_auc']:.4f} ACC={br['acc']:.4f} ben_rec={br['per_class_recall'][0]:.3f} "
              f"| Mix406: F1={mx['macro_f1']:.4f} ACC={mx['acc']:.4f}")
    for k, pt in results["paired_tests"].items():
        print(f"  {k}: McNemar net={pt['mcnemar']['net_b_minus_a']:+d} p={pt['mcnemar']['p_value']:.4g}, "
              f"dF1={pt['bootstrap_f1']['point_diff']:+.4f} CI={pt['bootstrap_f1']['ci_95']}")


if __name__ == "__main__":
    main()

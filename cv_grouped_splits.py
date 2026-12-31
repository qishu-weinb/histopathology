# -*- coding: utf-8 -*-
"""BACH 320 张（原 train+val）分组交叉验证划分与配对统计检验。

设计原则：
- 严格封存原 split.json 中的 80 张 test，只保留于 test_sealed 用于身份与零泄漏核对。
- 沿用患者级分组：已知患者（patient_id 非空）整体不可拆；未知来源图片按单图组处理，
  并在清单中显式标明 unknown_patient_independence_verified=False。
- 采用"大患者组优先贪心均衡 + 未知单图水桶填平"的分组 K 折算法，避免 sklearn
  StratifiedGroupKFold 将多个大良性患者塞入同一折导致极端不均衡的问题。
- 提供 OOF 指标汇总、精确 McNemar 检验与配对宏 F1 bootstrap 置信区间。
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score

CLASSES = {"Benign": 0, "InSitu": 1, "Invasive": 2, "Normal": 3}
NUM_CLASSES = 4


def canonical_sha256(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_balanced_grouped_kfold(pool_rows, n_splits=5, seed=0):
    """在 320 张样本池上生成严格组互斥且四类尽量均衡的 K 折划分。

    返回长度为 n_splits 的列表，每项为 {"fold": f, "train_indices": [...], "val_indices": [...]}。
    """
    if n_splits < 2:
        raise ValueError("n_splits 必须 >= 2。")
    n = len(pool_rows)
    if n < n_splits * NUM_CLASSES:
        raise ValueError("样本数过少，无法构建分组 K 折。")

    files = [r["file"] for r in pool_rows]
    if len(set(files)) != n:
        raise ValueError("样本池存在重复文件。")

    labels = np.array([int(r["label"]) for r in pool_rows], dtype=np.int64)
    if np.any((labels < 0) | (labels >= NUM_CLASSES)):
        raise ValueError("存在非法类别标签。")

    group_ids = [r["group_id"] for r in pool_rows]
    known_groups = {}
    unknown_by_class = {c: [] for c in range(NUM_CLASSES)}
    for idx, row in enumerate(pool_rows):
        gid = row["group_id"]
        if row["patient_id"] is not None:
            known_groups.setdefault(gid, []).append(idx)
        else:
            if not str(gid).startswith("unknown:"):
                raise ValueError(f"未知患者缺少 unknown: 前缀：{row['file']}")
            unknown_by_class[int(row["label"])].append(idx)

    # 校验已知组与未知组无交集
    unknown_gids = {group_ids[i] for idxs in unknown_by_class.values() for i in idxs}
    if set(known_groups) & unknown_gids:
        raise ValueError("已知患者组与未知单图组存在交集。")

    total_per_class = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    target_per_fold = total_per_class / float(n_splits)

    rng = np.random.default_rng(seed)
    group_names = sorted(known_groups)
    rng.shuffle(group_names)
    # 按组大小降序安放，同大小顺序由 rng 决定以区分不同 repeat
    group_names.sort(key=lambda g: -len(known_groups[g]))

    fold_val_indices = [[] for _ in range(n_splits)]
    fold_cls_counts = np.zeros((n_splits, NUM_CLASSES), dtype=np.int64)

    for gname in group_names:
        idxs = known_groups[gname]
        g_counts = np.bincount(labels[idxs], minlength=NUM_CLASSES)
        best_cost = None
        best_folds = []
        for f in range(n_splits):
            before = fold_cls_counts[f]
            after = before + g_counts
            # 既看逐类偏差，也看该折总张数偏差，防止大组扎堆
            cls_delta = float(((after - target_per_fold) ** 2 - (before - target_per_fold) ** 2).sum())
            tot_target = n / float(n_splits)
            tot_delta = float((after.sum() - tot_target) ** 2 - (before.sum() - tot_target) ** 2)
            cost = cls_delta + 0.25 * tot_delta
            if best_cost is None or cost < best_cost - 1e-12:
                best_cost = cost
                best_folds = [f]
            elif abs(cost - best_cost) <= 1e-12:
                best_folds.append(f)
        chosen = int(rng.choice(best_folds))
        fold_val_indices[chosen].extend(idxs)
        fold_cls_counts[chosen] += g_counts

    # 用未知单图组按类逐张填平每折缺口
    for c in range(NUM_CLASSES):
        idxs = list(unknown_by_class[c])
        rng.shuffle(idxs)
        for idx in idxs:
            # 选择当前 c 类数量最少的折；并列时选总张数最少的折；再并列随机选
            min_c = int(fold_cls_counts[:, c].min())
            cands = [f for f in range(n_splits) if fold_cls_counts[f, c] == min_c]
            min_tot = min(int(fold_cls_counts[f].sum()) for f in cands)
            cands = [f for f in cands if int(fold_cls_counts[f].sum()) == min_tot]
            chosen = int(rng.choice(cands))
            fold_val_indices[chosen].append(idx)
            fold_cls_counts[chosen, c] += 1

    # 严格核验：覆盖全量、互不重叠、组零泄漏、每折四类均非空
    all_val = [i for idxs in fold_val_indices for i in idxs]
    if len(all_val) != n or set(all_val) != set(range(n)):
        raise ValueError("K 折验证集未精确覆盖全部样本。")

    all_set = set(range(n))
    folds = []
    for f in range(n_splits):
        val_idx = sorted(fold_val_indices[f])
        train_idx = sorted(all_set - set(val_idx))
        val_groups = {group_ids[i] for i in val_idx}
        train_groups = {group_ids[i] for i in train_idx}
        if val_groups & train_groups:
            raise ValueError(f"第 {f} 折存在组跨 train/val 泄漏。")
        va_counts = np.bincount(labels[val_idx], minlength=NUM_CLASSES)
        if np.any(va_counts < 1):
            raise ValueError(f"第 {f} 折存在空类别：{va_counts.tolist()}")
        folds.append({
            "fold": f,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "val_class_counts": va_counts.tolist(),
            "train_class_counts": np.bincount(labels[train_idx], minlength=NUM_CLASSES).tolist(),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
        })
    return folds


def build_cv_manifest(reference_split_path, n_splits=5, repeat_seeds=(0, 1, 2)):
    """从冻结的 reference split.json 构建 320 张分组 5x3 CV 清单，封存 80 张 test。"""
    ref_path = Path(reference_split_path)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    if ref.get("class_to_idx") != CLASSES:
        raise ValueError("reference split 类别顺序不符。")

    pool = list(ref["train"]) + list(ref["val"])
    test_sealed = list(ref["test"])
    if len(pool) != 320 or len(test_sealed) != 80:
        raise ValueError(f"预期 pool=320, test=80，实际 {len(pool)} / {len(test_sealed)}。")

    pool_files = {r["file"] for r in pool}
    test_files = {r["file"] for r in test_sealed}
    if len(pool_files) != len(pool) or (pool_files & test_files):
        raise ValueError("CV 池与封存测试集存在文件重复。")

    pool_groups = {r["group_id"] for r in pool}
    test_groups = {r["group_id"] for r in test_sealed}
    if pool_groups & test_groups:
        raise ValueError("CV 池与封存测试集存在患者/来源组重叠。")

    # 固定排序确保与输入顺序无关
    pool.sort(key=lambda r: (int(r["label"]), r["file"]))
    test_sealed.sort(key=lambda r: (int(r["label"]), r["file"]))

    repeats = []
    for rep_idx, seed in enumerate(repeat_seeds):
        folds = build_balanced_grouped_kfold(pool, n_splits=n_splits, seed=int(seed))
        repeats.append({
            "repeat": rep_idx,
            "seed": int(seed),
            "folds": folds,
        })

    manifest = {
        "schema": "bach-grouped-cv-v1",
        "data_dir": ref["data_dir"],
        "class_to_idx": CLASSES,
        "reference_split_path": str(ref_path),
        "reference_split_sha256": file_sha256(ref_path),
        "patient_map_sha256": ref.get("patient_map_sha256"),
        "grouping": ref.get("grouping", "known_patient_global; unknown_image_singletons_assumed"),
        "unknown_patient_policy": ref.get("unknown_patient_policy", "singleton"),
        "unknown_patient_independence_verified": False,
        "split_algorithm": "greedy_known_groups_balance_plus_singleton_fill_v1",
        "n_splits": int(n_splits),
        "repeat_seeds": [int(s) for s in repeat_seeds],
        "pool_size": len(pool),
        "test_sealed_size": len(test_sealed),
        "pool_sha256": canonical_sha256(pool),
        "test_sealed_sha256": canonical_sha256(test_sealed),
        "pool": pool,
        "test_sealed": test_sealed,
        "repeats": repeats,
    }
    return manifest


def compute_oof_metrics(y_true, probs, preds=None):
    """计算全量 OOF 指标（准确率、宏 F1、宏 OvR AUC、逐类召回、混淆矩阵、癌误判）。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] != len(y_true) or probs.shape[1] != NUM_CLASSES:
        raise ValueError(f"probs 形状应为 ({len(y_true)}, {NUM_CLASSES})，实际 {probs.shape}")
    if preds is None:
        preds = np.argmax(probs, axis=1)
    else:
        preds = np.asarray(preds, dtype=np.int64)

    acc = float((preds == y_true).mean())
    macro_f1 = float(f1_score(y_true, preds, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
    per_class_recall = recall_score(y_true, preds, average=None, labels=[0, 1, 2, 3], zero_division=0).tolist()
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3])
    # 癌类 = 1(InSitu), 2(Invasive); 良性 = 0(Benign); 非恶性 = 0(Benign), 3(Normal)
    cancer_to_benign = int(cm[1, 0] + cm[2, 0])
    cancer_to_nonmalignant = int(cm[1, 0] + cm[1, 3] + cm[2, 0] + cm[2, 3])
    return {
        "n": int(len(y_true)),
        "acc": acc,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "per_class_recall": [float(x) for x in per_class_recall],
        "confusion_matrix": cm.tolist(),
        "cancer_to_benign": cancer_to_benign,
        "cancer_to_nonmalignant": cancer_to_nonmalignant,
    }


def mcnemar_exact(y_true, pred_a, pred_b):
    """精确双侧 McNemar 检验（比较候选 B 相对基线 A）。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("输入长度不一致。")
    ok_a = (pred_a == y_true)
    ok_b = (pred_b == y_true)
    n_a_only = int(np.sum(ok_a & (~ok_b)))
    n_b_only = int(np.sum((~ok_a) & ok_b))
    discordant = n_a_only + n_b_only
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(n_a_only, n_b_only)
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) / (2 ** discordant)
        p_val = float(min(1.0, 2.0 * tail))
    return {
        "n": int(len(y_true)),
        "n_both_correct": int(np.sum(ok_a & ok_b)),
        "n_both_wrong": int(np.sum((~ok_a) & (~ok_b))),
        "n_a_only_correct": n_a_only,
        "n_b_only_correct": n_b_only,
        "net_b_minus_a": n_b_only - n_a_only,
        "p_value": p_val,
    }


def paired_macro_f1_bootstrap(y_true, pred_a, pred_b, n_boot=5000, seed=0):
    """配对 bootstrap 估计候选 B 相对基线 A 的宏 F1 差值与 95% 置信区间。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    n = len(y_true)
    if not (n == len(pred_a) == len(pred_b)) or n == 0:
        raise ValueError("输入长度不一致或为空。")

    point_a = float(f1_score(y_true, pred_a, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    point_b = float(f1_score(y_true, pred_b, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    point_diff = point_b - point_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        fa = f1_score(yt, pred_a[idx], average="macro", labels=[0, 1, 2, 3], zero_division=0)
        fb = f1_score(yt, pred_b[idx], average="macro", labels=[0, 1, 2, 3], zero_division=0)
        diffs[i] = fb - fa

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_one_sided = float(np.mean(diffs <= 0.0))
    return {
        "f1_a": point_a,
        "f1_b": point_b,
        "point_diff": float(point_diff),
        "boot_mean": float(diffs.mean()),
        "ci_95": [float(ci_low), float(ci_high)],
        "p_one_sided_b_gt_a": p_one_sided,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def main():
    parser = argparse.ArgumentParser(description="生成 BACH 320 张分组 5x3 CV 冻结清单。")
    parser.add_argument("--reference-split", default="checkpoints_bach_ref032_20261029/seed0/split.json")
    parser.add_argument("--output", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--repeat-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    manifest = build_cv_manifest(args.reference_split, n_splits=args.n_splits, repeat_seeds=args.repeat_seeds)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"已有清单内容不同，拒绝覆盖：{out_path}")
        print(f"清单已存在且完全一致：{out_path}")
    else:
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已写入冻结清单：{out_path}")

    for rep in manifest["repeats"]:
        print(f"repeat {rep['repeat']} (seed={rep['seed']}):")
        for f in rep["folds"]:
            print(f"  fold {f['fold']}: n_tr={f['n_train']} n_va={f['n_val']} va_cls={f['val_class_counts']}")


if __name__ == "__main__":
    main()

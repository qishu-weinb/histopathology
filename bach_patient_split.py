"""BACH 原图分组：已知患者整体分配，未知图片显式采用逐张独立的假设。"""

import hashlib
import json
from pathlib import Path

import numpy as np


def build_patient_split(filenames, targets, class_to_idx, mapping_path,
                        val_ratio, test_ratio, seed, unknown_policy):
    """只使用文件名、标签、患者映射划分，不读取图像或模型成绩。"""
    if unknown_policy != "singleton":
        raise ValueError("患者未知图片须显式指定 --unknown-patient-policy singleton。")
    raw = Path(mapping_path).read_bytes()
    metadata = json.loads(raw)
    rows = metadata["images"]
    mapping = {r["file"]: r for r in rows}
    if len(mapping) != len(rows) or set(mapping) != set(filenames):
        raise ValueError("患者表必须无重复且完整对应全部原图文件名。")

    targets = np.asarray(targets, dtype=np.int64)
    num_classes = len(class_to_idx)
    patients, group_ids = [], []
    known_groups = {}
    for i, filename in enumerate(filenames):
        row = mapping[filename]
        if class_to_idx.get(row["class"]) != int(targets[i]):
            raise ValueError(f"患者表类别与原图标签不符：{filename}")
        patient = row["patient_id"]
        if patient is not None:
            if not isinstance(patient, str) or not patient.isdigit():
                raise ValueError(f"患者 ID 应为数字字符串或 null：{filename}")
            patient = str(int(patient))
            group = f"patient:{patient}"
            known_groups.setdefault(group, []).append(i)
        else:
            group = f"unknown:{Path(filename).stem}"
        patients.append(patient)
        group_ids.append(group)

    counts = np.bincount(targets, minlength=num_classes)
    val_quota = np.maximum(1, (counts * val_ratio).astype(int))
    test_quota = (np.maximum(1, (counts * test_ratio).astype(int))
                  if test_ratio else np.zeros(num_classes, dtype=int))
    quotas = np.vstack([counts - val_quota - test_quota, val_quota, test_quota])
    if np.any(quotas[0] <= 0):
        raise ValueError("划分比例取整后没有足够训练图片。")

    # 优先安放大患者组；按已知图片的各类数量接近 60/20/20 的程度选集合。
    # 硬约束：任何患者组不可拆开，且不能超过目标集合的逐类容量。
    rng = np.random.default_rng(seed)
    group_names = sorted(known_groups)
    rng.shuffle(group_names)
    group_names.sort(key=lambda group: -len(known_groups[group]))
    known_indices = [i for indices in known_groups.values() for i in indices]
    known_counts = np.bincount(targets[known_indices], minlength=num_classes)
    proportions = quotas / counts[None, :]
    desired_known = proportions * known_counts[None, :]
    assigned_known = np.zeros_like(quotas)
    split_indices = [[], [], []]
    for group in group_names:
        indices = known_groups[group]
        group_counts = np.bincount(targets[indices], minlength=num_classes)
        candidates = []
        for split in range(3):
            after = assigned_known[split] + group_counts
            if np.any(after > quotas[split]):
                continue
            scale = np.maximum(desired_known[split], 1)
            before_error = ((assigned_known[split] - desired_known[split]) ** 2 / scale).sum()
            after_error = ((after - desired_known[split]) ** 2 / scale).sum()
            candidates.append((float(after_error - before_error), split))
        if not candidates:
            raise ValueError(f"患者组 {group} 无法整体放入目标比例；请调整比例，不能拆患者组。")
        minimum = min(score for score, _ in candidates)
        tied = [split for score, split in candidates if abs(score - minimum) < 1e-12]
        selected = int(rng.choice(tied))
        split_indices[selected].extend(indices)
        assigned_known[selected] += group_counts

    # 未知图片与已知患者分开，未知图片彼此独立是额外假设，不是已验证事实。
    for label in range(num_classes):
        unknown = np.array([i for i, patient in enumerate(patients)
                            if patient is None and targets[i] == label], dtype=int)
        rng.shuffle(unknown)
        remaining = quotas[:, label] - assigned_known[:, label]
        if (remaining < 0).any() or int(remaining.sum()) != len(unknown):
            raise ValueError("未知图片无法补齐目标类别数量。")
        offset = 0
        for split, needed in enumerate(remaining):
            split_indices[split].extend(unknown[offset:offset + needed].tolist())
            offset += int(needed)

    for indices in split_indices:
        indices.sort()
    flat = [i for indices in split_indices for i in indices]
    if len(flat) != len(filenames) or set(flat) != set(range(len(filenames))):
        raise ValueError("分组结果存在原图重复或遗漏。")
    group_sets = [{group_ids[i] for i in indices} for indices in split_indices]
    if any(group_sets[a] & group_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("检测到患者/未知图片分组跨集合。")
    names = ["train", "val", "test"]
    group_counts = {}
    for split, indices in enumerate(split_indices):
        observed = np.bincount(targets[indices], minlength=num_classes)
        if not np.array_equal(observed, quotas[split]):
            raise ValueError("实际类别数量与固定目标不一致。")
        known_ids = {patients[i] for i in indices if patients[i] is not None}
        group_counts[names[split]] = {
            "known_patients": len(known_ids),
            "known_images": sum(patients[i] is not None for i in indices),
            "unknown_images": sum(patients[i] is None for i in indices),
            "total_groups": len(group_sets[split]),
        }
    info = {
        "grouping": "known_patient_global; unknown_image_singletons_assumed",
        "split_algorithm": "greedy_known_groups_then_stratified_singletons_v1",
        "patient_map_sha256": hashlib.sha256(raw).hexdigest(),
        "patient_map_source": metadata["source"],
        "unknown_patient_policy": unknown_policy,
        "assumptions": ["Unknown images originate from patients different from known patients (official statement).",
                        "Each unknown image is treated as a separate group; mutual patient independence is unverified."],
        "known_patient_count": len(known_groups),
        "known_image_count": len(known_indices),
        "unknown_image_count": len(filenames) - len(known_indices),
        "group_counts": group_counts,
        "cross_split_known_patient_count": 0,
    }
    return split_indices, patients, group_ids, info

# -*- coding: utf-8 -*-
"""038 混合训练独立入口：BACH 整图 240 张/epoch 全量 + BRACS train 池每类无放回抽 60。

设计（沿用 037 的"入口脚本 + 补丁 train 内部函数"模式，train.py 源码不改）：
- 补丁 train.get_dataloaders：BACH 侧完整复用 train.get_bach_whole_dataloaders
  （冻结清单、患者分组、split-reference 校验与 R 逐字节一致），BRACS 侧枚举官方
  train 划分 2257 张（0_N/1_PB/5_DCIS/6_IC → BACH 索引 3/0/1/2），逐文件 SHA256
  入池清单；官方 val/test 的 WSI 只用于互斥校验，绝不进训练池。
- 补丁 train.train_one_epoch：每轮开始前调用 sampler.set_epoch(epoch)。
- 补丁 train.validate_init_from：初始化源必须是 BRACS 028 fusion best.pt。

每 epoch 抽样是 (训练 seed, epoch 号) 的纯函数，与全局随机流无关：
  类别流  np.random.default_rng([seed, epoch, label])，label 为 BACH 索引 0..3，
          rng.choice(池大小, 60, replace=False)
  顺序流  np.random.default_rng([seed, epoch, 4]) 对 480 个索引整体洗牌
因此断点恢复后第 e 轮的抽样与连续运行完全一致（不依赖任何计数器）。

训练增强用 R(bach-whole) 的 transform（90 度倍数旋转+翻转+ColorJitter），对两种
来源同规则施加——038 只允许"训练数据池"一个变化，增强管线必须与 R 逐位一致；
BRACS 图因此看到的几何增强与 028 不同，计入数据侧变化（见 plan limitations）。

合同语义：混合清单（BACH 冻结清单 + BRACS 池逐文件 SHA + 抽样规则）写入
args.bach_split，合同 split_sha256 即其规范化哈希；三 seed 清单相同（抽样实现由
seed 派生，不进清单），合同除 seed 外逐字段一致。
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

import experiment_contract as ec
import train
from experiment_io import file_sha256, write_new_json
from image_preprocessing import resize_transform

SOURCE_028_SHA256 = "87dee56d8a04194223e385c2693d0cfccd407f46c0c3795960d8a18e2776a8f7"
REFERENCE_SPLIT = "checkpoints_bach_ref032_20261029/seed0/split.json"
PLAN_PATH = Path(__file__).resolve().parent / ".scratch/feature-probe-038/plan.json"

# 冻结的 BRACS train 池规模（类别目录 → 张数）；与计划一致，实际不符即拒绝。
POOL_EXPECTED = {"0_N": 357, "1_PB": 714, "5_DCIS": 665, "6_IC": 521}
BACH_PER_EPOCH = 240          # BACH train 全量（60/类）
EPOCH_SIZE = 480              # 240 BACH + 240 BRACS
SHUFFLE_STREAM = 4            # 顺序流的第三分量（0..3 已被类别流占用）
CODE_FILES = ("train_bracs_mix.py", "train.py", "model.py", "model_factory.py",
              "experiment_contract.py", "image_preprocessing.py",
              "bach_patient_split.py", "experiment_io.py", "split_identity.py")


def canonical_sha256(obj):
    """与 experiment_contract._canonical_sha256 完全同式的规范化哈希。"""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# BRACS 池
# ---------------------------------------------------------------------------
def _enumerate_split_wsi(split_root):
    """枚举一个官方划分（val/test）的 WSI 集合；只读文件名，不做哈希。"""
    wsi = set()
    folders = sorted(e for e in os.listdir(split_root)
                     if os.path.isdir(os.path.join(split_root, e)))
    if folders != sorted(train.BRACS_CLASS_TO_BACH):
        raise ValueError(f"{split_root} 的类别目录应恰为 "
                         f"{sorted(train.BRACS_CLASS_TO_BACH)}，实际为 {folders}")
    for folder in folders:
        for fn in sorted(os.listdir(os.path.join(split_root, folder))):
            match = train.BRACS_FILENAME.fullmatch(fn)
            if not match:
                raise ValueError(f"文件名不符合 BRACS 命名：{folder}/{fn}")
            if match[2] != train.BRACS_SUBTYPE[folder]:
                raise ValueError(f"文件名亚型与类别目录不一致：{folder}/{fn}")
            wsi.add(match[1])
    return wsi


def build_bracs_pool(bracs_dir, expected=None):
    """枚举 BRACS 官方 train 划分作为唯一训练池。

    返回 (items, records, pool_sha256, val_wsi, test_wsi)：
    - items：[(绝对路径, BACH 标签, WSI)]，按类别目录、文件名排序；
    - records：清单记录（相对路径/标签/WSI/逐文件 SHA256），进混合清单与合同；
    - val_wsi/test_wsi：官方保留划分的 WSI 集合，用于互斥校验并写入清单。
    expected：类别目录→张数的冻结期望；默认 038 冻结池规模，测试可另传。
    """
    expected = POOL_EXPECTED if expected is None else expected
    train_root = os.path.join(bracs_dir, "train")
    if not os.path.isdir(train_root):
        raise ValueError(f"BRACS 数据目录缺少 train 划分：{train_root}")
    folders = sorted(e for e in os.listdir(train_root)
                     if os.path.isdir(os.path.join(train_root, e)))
    if folders != sorted(train.BRACS_CLASS_TO_BACH):
        raise ValueError(f"{train_root} 的类别目录应恰为 "
                         f"{sorted(train.BRACS_CLASS_TO_BACH)}，实际为 {folders}")
    items, records = [], []
    for folder in folders:
        label = train.BRACS_CLASS_TO_BACH[folder]
        folder_root = os.path.join(train_root, folder)
        for fn in sorted(os.listdir(folder_root)):
            match = train.BRACS_FILENAME.fullmatch(fn)
            if not match:
                raise ValueError(f"文件名不符合 BRACS 命名：{folder}/{fn}")
            if match[2] != train.BRACS_SUBTYPE[folder]:
                raise ValueError(f"文件名亚型与类别目录不一致：{folder}/{fn}")
            path = os.path.join(folder_root, fn)
            items.append((path, label, match[1]))
            records.append({"file": f"train/{folder}/{fn}", "label": int(label),
                            "source_id": match[1], "sha256": file_sha256(path)})
        n = sum(1 for r in records if r["file"].startswith(f"train/{folder}/"))
        if n != expected[folder]:
            raise ValueError(f"BRACS 池 {folder} 实际 {n} 张，冻结期望 "
                             f"{expected[folder]} 张；池身份不符，拒绝继续。")
    val_wsi = _enumerate_split_wsi(os.path.join(bracs_dir, "val"))
    test_wsi = _enumerate_split_wsi(os.path.join(bracs_dir, "test"))
    pool_wsi = {r["source_id"] for r in records}
    for name, held in (("val", val_wsi), ("test", test_wsi)):
        overlap = sorted(pool_wsi & held)
        if overlap:
            raise ValueError(f"BRACS train 池与官方 {name} 有 {len(overlap)} 个共同 WSI"
                             f"（数据泄漏）：例如 {overlap[:5]}")
    return items, records, canonical_sha256(records), sorted(val_wsi), sorted(test_wsi)


# ---------------------------------------------------------------------------
# 混合清单（必须与 seed 无关：三 seed 合同除 seed 外一致）
# ---------------------------------------------------------------------------
def build_mixed_manifest(bach_manifest, bracs_dir, pool_records, pool_sha256,
                         val_wsi, test_wsi, bracs_per_class):
    return {
        "layout": "bach-whole+bracs-mix",
        "experiment": "038",
        "bach": bach_manifest,
        "bach_split_sha256": canonical_sha256(bach_manifest),
        "bracs_data_dir": os.path.abspath(bracs_dir),
        "bracs_pool": pool_records,
        "bracs_pool_sha256": pool_sha256,
        "bracs_val_wsi_excluded": val_wsi,
        "bracs_test_wsi_excluded": test_wsi,
        "mixing_rule": {
            "bach_per_epoch": BACH_PER_EPOCH,
            "bracs_per_class_per_epoch": int(bracs_per_class),
            "epoch_size": EPOCH_SIZE,
            "bach_share": 0.5,
            "sampling": "每 epoch 独立、类内无放回；跨 epoch 允许重复",
            "sampling_stream": ("np.random.default_rng([seed, epoch, label]); "
                                "rng.choice(pool_size, bracs_per_class, replace=False); "
                                "label 为 BACH 索引 0..3"),
            "shuffle_stream": ("np.random.default_rng([seed, epoch, 4]) "
                               "对 480 个索引整体洗牌"),
            "label_mapping": {"0_N": 3, "1_PB": 0, "5_DCIS": 1, "6_IC": 2},
            "pool_sizes": {"Normal": 357, "Benign(PB)": 714,
                           "InSitu(DCIS)": 665, "Invasive(IC)": 521},
            "pool_exclusions": "BRACS 官方 val(176)/test(326) 的 WSI 全部排除",
            "transform": "R(bach-whole) 训练增强同规则施加于两种来源",
            "pb_mapping_assumption": "1_PB→BACH Benign 沿用 028 口径，未获病理确认",
        },
        "grouping": ("bach: 患者映射+未知 singleton 假设（同冻结清单）; "
                     "bracs: WSI; 跨数据集重叠审计见 "
                     "docs/bracs_bach_overlap_audit_20261110.md"),
    }


# ---------------------------------------------------------------------------
# 每 epoch 抽样器
# ---------------------------------------------------------------------------
class MixedEpochSampler(torch.utils.data.Sampler):
    """038 混合训练的确定性每 epoch 抽样器（主进程内运行）。

    数据集静态排列：前 n_bach 个是 BACH train 全量，其后是 BRACS 池（按标签
    0,1,2,3 分段）。每轮产出：全部 BACH 索引 + 每类抽 bracs_per_class 个 BRACS
    索引，再用独立顺序流洗牌。抽样是 (seed, epoch) 的纯函数，断点恢复不变。
    audit 非 None 时（prepare 已写入 bracs_sampling.json），逐轮核对实现。
    """

    def __init__(self, n_bach, bracs_indices_by_label, seed, bracs_per_class,
                 audit=None):
        self.n_bach = int(n_bach)
        self.bracs_indices_by_label = {int(k): list(v)
                                       for k, v in bracs_indices_by_label.items()}
        self.seed = int(seed)
        self.bracs_per_class = int(bracs_per_class)
        self.audit = audit
        self.epoch = None

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def sample(self, epoch):
        indices = list(range(self.n_bach))
        for label in range(4):
            pool = self.bracs_indices_by_label[label]
            rng = np.random.default_rng([self.seed, int(epoch), label])
            pick = rng.choice(len(pool), size=self.bracs_per_class, replace=False)
            indices.extend(pool[int(i)] for i in pick)
        order = np.random.default_rng([self.seed, int(epoch), SHUFFLE_STREAM])
        order.shuffle(indices)
        return indices

    def __iter__(self):
        if self.epoch is None:
            raise RuntimeError("MixedEpochSampler 需要先 set_epoch；038 训练循环"
                               "补丁必须在每轮开始前调用它。")
        indices = self.sample(self.epoch)
        if self.audit is not None:
            expected = self.audit["epochs"].get(str(self.epoch))
            if expected is None:
                raise RuntimeError(f"bracs_sampling.json 缺少 epoch {self.epoch} 的记录。")
            if [int(i) for i in expected] != indices:
                raise RuntimeError(
                    f"epoch {self.epoch} 的抽样实现与 prepare 冻结的 "
                    "bracs_sampling.json 不一致；随机流公式或数据被改动，拒绝继续。")
        return iter(indices)

    def __len__(self):
        return self.n_bach + 4 * self.bracs_per_class


def make_train_one_epoch(original):
    """在 train.train_one_epoch 前插入抽样器的 epoch 同步。"""
    def wrapper(model, loader, criterion, optimizer, device, epoch, args,
                logger, scaler=None, ema=None, lp_head_stage=False):
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, MixedEpochSampler):
            sampler.set_epoch(epoch)
        return original(model, loader, criterion, optimizer, device, epoch, args,
                        logger, scaler, ema, lp_head_stage)
    return wrapper


# ---------------------------------------------------------------------------
# 数据加载（替换 train.get_dataloaders）
# ---------------------------------------------------------------------------
def build_transforms(args):
    """与 train.get_dataloaders 的 bach-whole 分支逐位一致的变换对。"""
    normalize = transforms.Normalize(mean=train.IMAGENET_MEAN, std=train.IMAGENET_STD)
    train_transform = transforms.Compose([
        resize_transform(args.input_size, getattr(args, "resize_mode", "stretch")),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        # bach-whole 分支把任意角度旋转替换为 90 度倍数旋转（避免截掉组织边角）
        transforms.RandomChoice([
            transforms.RandomRotation((angle, angle)) for angle in (0, 90, 180, 270)
        ]),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    if getattr(args, "stain_aug_prob", 0.0) > 0:
        raise ValueError("038 冻结配方不允许染色增强。")
    eval_transform = transforms.Compose([
        resize_transform(args.input_size, getattr(args, "resize_mode", "stretch")),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, eval_transform


def build_mixed_loaders(args):
    """混合数据入口：BACH 侧复用 train 原函数，BRACS 侧自建池与抽样器。"""
    train_transform, eval_transform = build_transforms(args)
    # BACH 侧：冻结清单校验、患者分组、split.json 写入全部由原函数完成。
    _bach_train_loader, val_loader, test_loader = train.get_bach_whole_dataloaders(
        args, train_transform, eval_transform)
    bach_manifest = args.bach_split  # 原函数写入；与 --split-reference 已逐字段相等

    bach_train_records = bach_manifest["train"]
    if len(bach_train_records) != BACH_PER_EPOCH:
        raise ValueError(f"BACH train 应恰为 {BACH_PER_EPOCH} 张，"
                         f"实际 {len(bach_train_records)}。")
    bach_labels = np.asarray([r["label"] for r in bach_train_records], dtype=np.int64)
    if np.bincount(bach_labels, minlength=4).tolist() != [60, 60, 60, 60]:
        raise ValueError("BACH train 清单类别分布不是 60/60/60/60。")
    photos_root = os.path.join(args.data_dir, "Photos")
    bach_items = [(os.path.join(photos_root, r["file"].replace("\\", os.sep)),
                   int(r["label"]), r["source_id"])
                  for r in bach_train_records]

    pool_items, pool_records, pool_sha, val_wsi, test_wsi = build_bracs_pool(
        args.bracs_dir)

    mixed = build_mixed_manifest(bach_manifest, args.bracs_dir, pool_records,
                                 pool_sha, val_wsi, test_wsi, args.bracs_per_class)
    # 混合清单独立成文件；与已存在内容不一致即拒绝（保留历史、禁止静默改动）。
    mixed_path = os.path.join(args.ckpt_dir, "mixed_manifest.json")
    if os.path.exists(mixed_path):
        with open(mixed_path, encoding="utf-8") as f:
            if json.load(f) != mixed:
                raise ValueError("数据或混采配置与已有 mixed_manifest.json 不一致；"
                                 "请使用新的实验目录。")
    else:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        written = write_new_json(mixed_path, mixed)
        if os.path.abspath(written) != os.path.abspath(mixed_path):
            raise ValueError("其他进程已创建混合清单；请核对实验目录后重试。")
    # 合同 split_sha256 由混合清单决定：任何池/规则改动都会破坏冻结合同。
    args.bach_split = mixed
    args.mixed_manifest_file = os.path.abspath(mixed_path)

    items = bach_items + pool_items
    dataset = train.ManifestImageDataset(items, train_transform)
    n_bach = len(bach_items)
    bracs_indices_by_label = {}
    for i, (_path, label, _wsi) in enumerate(pool_items):
        bracs_indices_by_label.setdefault(int(label), []).append(n_bach + i)
    for label in range(4):
        if len(bracs_indices_by_label.get(label, [])) < args.bracs_per_class:
            raise ValueError(f"BACH 标签 {label} 的 BRACS 池不足 "
                             f"{args.bracs_per_class} 张。")

    audit = None
    audit_path = os.path.join(args.ckpt_dir, "bracs_sampling.json")
    if os.path.exists(audit_path):
        with open(audit_path, encoding="utf-8") as f:
            audit = json.load(f)
        if (audit.get("seed") != args.seed
                or audit.get("bracs_per_class") != args.bracs_per_class):
            raise ValueError("bracs_sampling.json 的 seed/每类抽样数与本次运行不符。")
    elif not args.prepare_only:
        raise ValueError("038 正式训练要求先 --prepare-only 生成 bracs_sampling.json。")
    sampler = MixedEpochSampler(n_bach, bracs_indices_by_label, args.seed,
                                args.bracs_per_class, audit=audit)

    if args.prepare_only:
        # 冻结三 seed 的逐轮抽样实现，供正式训练逐轮核对。
        per_class_files = {}
        epochs_audit = {}
        for epoch in range(args.epochs):
            picked = sampler.sample(epoch)
            epochs_audit[str(epoch)] = [int(i) for i in picked]
            for label in range(4):
                per_class_files.setdefault(str(label), []).append(
                    [items[i][0].replace("\\", "/") for i in picked
                     if i >= n_bach and items[i][1] == label])
        audit_doc = {
            "seed": int(args.seed),
            "bracs_per_class": int(args.bracs_per_class),
            "rule": mixed["mixing_rule"],
            "dataset_order": {"bach": list(range(n_bach)),
                              "bracs": list(range(n_bach, len(items)))},
            "epochs": epochs_audit,
            "epochs_bracs_files_by_label": per_class_files,
        }
        written = write_new_json(audit_path, audit_doc)
        if os.path.abspath(written) != os.path.abspath(audit_path):
            raise ValueError("其他进程已创建抽样审计文件；请核对实验目录后重试。")
        sampler = MixedEpochSampler(n_bach, bracs_indices_by_label, args.seed,
                                    args.bracs_per_class, audit=audit_doc)

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=True, persistent_workers=args.workers > 0)
    # sampler 提供每轮索引（含洗牌），故不能再开 shuffle。
    train_loader = DataLoader(dataset, sampler=sampler, **loader_kw)
    print(f"[038 混合] epoch={EPOCH_SIZE}（BACH {BACH_PER_EPOCH} 全量 + BRACS "
          f"每类抽 {args.bracs_per_class}）；BRACS 池 {len(pool_items)} 张"
          f"（池 SHA256 {pool_sha[:12]}…），官方 val/test WSI 已互斥校验；"
          f"混合清单 {mixed_path}", flush=True)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# 038 冻结选项校验
# ---------------------------------------------------------------------------
def validate_options(args):
    expected = {
        "data_layout": "bach-whole", "num_classes": 4,
        "input_size": 384, "resize_mode": "stretch",
        "fusion_dim": 512, "dropout": 0.5, "se_ratio": 32,
        "vit_variant": "mobilevit_xxs", "pretrained": False,
        "model_variant": "fusion",
        "epochs": 50, "batch_size": 16, "lr": 2e-5, "min_lr": 2e-6,
        "weight_decay": 1e-4, "warmup_epochs": 0, "vit_lr_scale": 1.0,
        "label_smoothing": 0.0, "mixup": 0.0, "cutmix": 0.0,
        "ema_decay": 0.0, "class_weights": "none", "workers": 2,
        "validation_only": True, "tta": False, "amp": True,
        "val_ratio": 0.2, "test_ratio": 0.2, "split_seed": 0,
        "unknown_patient_policy": "singleton", "source_weight_alpha": 0.0,
        "lp_head_epochs": 0, "stain_aug_prob": 0.0,
        "bracs_per_class": 60,
    }
    for key, value in expected.items():
        if getattr(args, key, None) != value:
            raise ValueError(f"038 冻结选项 {key}: 期望 {value!r}，实际 "
                             f"{getattr(args, key, None)!r}")
    if args.seed not in (0, 1, 2) or not args.patient_map or not args.split_reference:
        raise ValueError("038 要求 seed0/1/2、患者映射与冻结划分参照。")
    if args.split_reference != REFERENCE_SPLIT:
        raise ValueError(f"038 冻结划分参照必须是 {REFERENCE_SPLIT}。")
    if not args.init_from or not Path(args.init_from).is_file():
        raise ValueError("038 需要 028 源 checkpoint（--init-from）。")
    if file_sha256(args.init_from) != SOURCE_028_SHA256:
        raise ValueError("038 源 checkpoint 与冻结的 BRACS 028 best.pt 不一致。")
    if not os.path.isdir(os.path.join(args.bracs_dir, "train")):
        raise ValueError(f"BRACS 数据目录无效：{args.bracs_dir}")
    if not args.prepare_only:
        if not args.recipe_contract:
            raise ValueError("038 正式训练要求先 prepare 并传入冻结合同。")
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        frozen = plan["freeze_2026_11_11"]
        root = Path(__file__).resolve().parent
        current = {name: file_sha256(root / name) for name in CODE_FILES}
        if current != frozen["code_sha256"]:
            diff = sorted(set(current) | set(frozen["code_sha256"]))
            raise ValueError(f"038 源代码与冻结计划不一致：{diff}")
        if file_sha256(args.recipe_contract) != \
                frozen["recipe_contract_sha256_by_seed"][str(args.seed)]:
            raise ValueError("038 配方合同与冻结计划不一致。")
        if file_sha256(args.split_reference) != frozen["reference_split_sha256"]:
            raise ValueError("038 划分参照与冻结计划不一致。")


def run(args):
    validate_options(args)
    original_validate_init = train.validate_init_from

    def validate_028(runtime_args, payload, source):
        source_args = payload.get("args", {})
        if source_args.get("data_layout") != "bracs" or \
                source_args.get("model_variant") != "fusion":
            raise ValueError("038 初始化源必须是 BRACS 028 fusion checkpoint。")
        return original_validate_init(runtime_args, payload, source)

    with patch.object(train, "get_dataloaders", build_mixed_loaders), \
         patch.object(train, "train_one_epoch",
                      make_train_one_epoch(train.train_one_epoch)), \
         patch.object(train, "validate_init_from", validate_028):
        train.run_training(args)

    if args.prepare_only:
        # 合同由实际运行参数生成（与 037 相同口径）。
        args.selection_weight_source = "raw"
        args.selection_policy = train.selection_policy(args.data_layout)
        args.init_from_sha256 = file_sha256(args.init_from)
        contract = ec.training_contract(vars(args))
        path = Path(args.ckpt_dir) / "recipe_contract.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != contract:
                raise ValueError("已存在的 038 配方合同与本次生成不一致。")
        elif Path(write_new_json(path, contract)).resolve() != path.resolve():
            raise ValueError("其他进程已创建 038 配方合同。")
        print(f"038 prepared contract: {path}", flush=True)


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--bracs-dir", default="BRACS_pre2048",
                       help="BRACS 官方三划分数据根目录（只用其 train 池）")
    extra.add_argument("--bracs-per-class", type=int, default=60,
                       help="每 epoch 每类无放回抽样张数（038 冻结为 60）")
    parsed, remaining = extra.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args = train.parse_args()
    args.bracs_dir = parsed.bracs_dir
    args.bracs_per_class = parsed.bracs_per_class
    run(args)


if __name__ == "__main__":
    main()

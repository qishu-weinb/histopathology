# -*- coding: utf-8 -*-
"""实验 051：流形锚定防遗忘微调（阶段 B-2 升级）与分组 5x3 CV 训练入口。

支持两种防遗忘微调机制（均保持部署端 best.pt 与原生 2.17M fusion 模型 100% 严格同构，零推理增参）：
1. 051-A (`--mode l2sp`)：纯单域 BACH 微调 + L2-SP 预蒸馏起点权重锚定
   - 将主干网络（cnn + vit + fusion_conv + fusion_bn）的正则化目标从 0 改为锚定预蒸馏起点权重 theta_pre：
     L = L_CE + (lambda_sp / 2) * ||theta_backbone - theta_pre||_2^2
   - 当 lambda_sp > 0 时自动将主干在 AdamW 中的向零 weight_decay 置为 0.0，避免向零衰减与起点锚定冲突；
     分类头 fc 保持标准 weight_decay 自由学习（支持与主干同 lr 的纯单因素对照，或独立 --fc-lr 释放旧头步长）。
2. 051-B (`--mode dual_head`)：跨中心联合微调 —— 共享 2.17M 主干 + 双域解耦线性分类头
   - 训练期共享 2.17M 主干，配备原生 `model.fc`（Head_BACH）与临时辅助头 `bracs_head`（Head_BRACS）；
   - 每轮采样当前折全部 BACH 训练图 + BRACS 官方 train 划分四类无放回均衡抽样（纯函数确定性抽样，
     断点续训序列与连续运行逐样本一致），混合洗牌同批前向后按域分流计算交叉熵（可选叠加 L2-SP）；
   - 选模严格仅依据当前折 BACH val 的 raw 宏平均 OvR AUC（绝不使用 BRACS val 选模）；
   - 导出 `best.pt` 仅含原生 2.17M `fusion` 权重（含 Head_BACH），`Head_BRACS` 独立存为 `best_bracs_head.pt`。

红线防护：
- 红线 1：硬编码禁止访问 `cv_manifest['test_sealed']`（80 张）与 `BRACS/test`（326 张）；
- 红线 2：产物全部落 G 盘 `.scratch/`，显存友好的 AMP 训练；
- 红线 3：每折独立 `train_attempt_XXX.log` 零覆盖，`last.pt` 合同校验断点续训（锚点始终锁定原始 `--init-from`）。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import train
from cv_grouped_splits import compute_oof_metrics
from experiment_io import file_sha256, write_new_json
from image_preprocessing import resize_transform
from model_factory import build_model
from run_cv_baseline_r import summarize_repeat_oof

PRETRAIN_050U_PATH = ".scratch/exp050-spatial-pretrain-20261219/050u_unif/pretrain_best.pt"
PRETRAIN_050U_SHA256 = "047b107a852e29eb4f8fea908474b44b81ae08dcd39861532c92c8dc18761b36"

BACH_CLASS_LABELS = ["Benign", "InSitu", "Invasive", "Normal"]
BACH_NAMES_CN = ["良性", "原位癌", "浸润癌", "正常"]
BACH_PRED_HEADER = [
    "index", "pid", "true", "true_name", "pred", "pred_name",
    "p_良性", "p_原位癌", "p_浸润癌", "p_正常",
]


def canonical_sha256(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_bach_whole_transforms(input_size=384):
    """与 train.py `bach-whole`（R / 047 / 050-U 微调管线）逐层逐参数一致。"""
    normalize = transforms.Normalize(mean=train.IMAGENET_MEAN, std=train.IMAGENET_STD)
    train_tf = transforms.Compose([
        resize_transform(input_size, "stretch"),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([
            transforms.RandomRotation((angle, angle)) for angle in (0, 90, 180, 270)
        ]),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        resize_transform(input_size, "stretch"),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf


def assert_redline1_fold_isolation(cv_manifest, train_rows, val_rows):
    """红线 1 校验：训练折与验证折互斥，且均与封存的 80 张 test_sealed 文件及患者组零交集。"""
    tr_files = {r["file"].replace("\\", "/") for r in train_rows}
    va_files = {r["file"].replace("\\", "/") for r in val_rows}
    if tr_files & va_files:
        raise ValueError("train 与 val 存在文件重叠。")
    tr_groups = {r["group_id"] for r in train_rows}
    va_groups = {r["group_id"] for r in val_rows}
    if tr_groups & va_groups:
        raise ValueError("train 与 val 存在患者/来源组重叠。")

    sealed = cv_manifest.get("test_sealed") or []
    sealed_files = {r["file"].replace("\\", "/") for r in sealed}
    sealed_groups = {r["group_id"] for r in sealed}
    if (tr_files | va_files) & sealed_files:
        raise RuntimeError("红线 1 违规：CV 训练/验证集触碰了封存 test_sealed 文件！")
    if (tr_groups | va_groups) & sealed_groups:
        raise RuntimeError("红线 1 违规：CV 训练/验证集与封存 test_sealed 共享患者组！")


def enumerate_bracs_train_pool(bracs_dir, allowed_split="train"):
    """枚举 BRACS 官方 train 划分，并校验与官方 val 划分 WSI 零交集；严禁访问 test。"""
    if str(allowed_split).lower() != "train":
        raise RuntimeError(f"红线 1 违规：训练期仅允许读取 BRACS train 划分，拒绝 split={allowed_split!r}！")
    bracs_dir = Path(bracs_dir)
    if bracs_dir.name.lower() == "test":
        raise RuntimeError(f"红线 1 违规：禁止将封存的 test 目录传入训练入口：{bracs_dir}")

    train_root = bracs_dir / "train"
    val_root = bracs_dir / "val"
    if not train_root.is_dir():
        raise ValueError(f"BRACS train 目录不存在：{train_root}")
    if not val_root.is_dir():
        raise ValueError(f"BRACS val 目录不存在（需用于 WSI 互斥核验）：{val_root}")

    expected_folders = sorted(train.BRACS_CLASS_TO_BACH.keys())

    def _scan_split(root):
        folders = sorted(e for e in os.listdir(root) if (root / e).is_dir())
        if folders != expected_folders:
            raise ValueError(f"{root} 类别目录应为 {expected_folders}，实际为 {folders}")
        rows = []
        for folder in folders:
            label = int(train.BRACS_CLASS_TO_BACH[folder])
            folder_path = root / folder
            for fn in sorted(os.listdir(folder_path)):
                m = train.BRACS_FILENAME.fullmatch(fn)
                if not m:
                    raise ValueError(f"文件名不符合 BRACS 规范：{folder}/{fn}")
                if m[2] != train.BRACS_SUBTYPE[folder]:
                    raise ValueError(f"文件名亚型与目录不一致：{folder}/{fn}")
                rows.append({
                    "filename": fn,
                    "rel_file": f"train/{folder}/{fn}",
                    "wsi_id": m[1],
                    "folder_class": folder,
                    "label": label,
                    "path": str(folder_path / fn),
                })
        if not rows:
            raise ValueError(f"{root} 中无有效图像。")
        return rows

    train_items = _scan_split(train_root)
    val_items = _scan_split(val_root)
    train_wsis = {r["wsi_id"] for r in train_items}
    val_wsis = {r["wsi_id"] for r in val_items}
    overlap = sorted(train_wsis & val_wsis)
    if overlap:
        raise ValueError(f"BRACS train 与 val 存在 {len(overlap)} 个重叠 WSI（数据泄漏）：{overlap[:5]}")

    by_label = {0: [], 1: [], 2: [], 3: []}
    for idx, item in enumerate(train_items):
        by_label[item["label"]].append(idx)
    return train_items, by_label, sorted(train_wsis), sorted(val_wsis)


def sample_dual_domain_epoch_plan(n_bach, bracs_by_label, bracs_per_class,
                                  seed, repeat_idx, fold_idx, epoch):
    """纯函数确定性双域采样：(seed, repeat, fold, epoch) 唯一决定当轮混合样本序列。

    返回列表 [(domain, local_idx), ...]，其中 domain=0 为 BACH 训练折索引，domain=1 为 BRACS train 池索引。
    断点续训恢复到第 epoch 轮时，无需依赖任何随机数发生器历史状态即可逐样本重现同一抽样。
    """
    plan = [(0, i) for i in range(int(n_bach))]
    for label in (0, 1, 2, 3):
        pool_indices = bracs_by_label[label]
        if len(pool_indices) == 0:
            raise ValueError(f"BRACS train 缺少类别 {label} 的样本。")
        rng_cls = np.random.default_rng([int(seed), int(repeat_idx), int(fold_idx), int(epoch), int(label)])
        replace = len(pool_indices) < int(bracs_per_class)
        chosen = rng_cls.choice(len(pool_indices), size=int(bracs_per_class), replace=replace)
        for c in chosen.tolist():
            plan.append((1, int(pool_indices[c])))

    rng_shuf = np.random.default_rng([int(seed), int(repeat_idx), int(fold_idx), int(epoch), 99])
    perm = rng_shuf.permutation(len(plan)).tolist()
    return [plan[i] for i in perm]


class BachFoldDataset(Dataset):
    def __init__(self, photos_root, rows, transform):
        self.photos_root = Path(photos_root)
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        p = self.photos_root / row["file"]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(row["label"])


class DualDomainEpochDataset(Dataset):
    """按当轮确定性 plan 混合产出 (image_tensor, label, domain_id)。"""

    def __init__(self, photos_root, bach_rows, bracs_items, transform, plan=None):
        self.photos_root = Path(photos_root)
        self.bach_rows = bach_rows
        self.bracs_items = bracs_items
        self.transform = transform
        self.plan = list(plan) if plan is not None else [(0, i) for i in range(len(bach_rows))]

    def set_plan(self, plan):
        self.plan = list(plan)

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, idx):
        domain, local_idx = self.plan[idx]
        if domain == 0:
            row = self.bach_rows[local_idx]
            img_path = self.photos_root / row["file"]
            label = int(row["label"])
        else:
            item = self.bracs_items[local_idx]
            img_path = Path(item["path"])
            label = int(item["label"])
        with Image.open(img_path) as im:
            x = self.transform(im.convert("RGB"))
        return x, label, int(domain)


def extract_gap_features(model, x):
    """提取原生 fusion 模型在 GAP 后的 512 维特征（未过 dropout 与 fc）。"""
    if model.model_variant != "fusion":
        raise ValueError(f"仅支持 fusion 变体，当前：{model.model_variant}")
    f_cnn = model.cnn(x)
    f_vit = model.vit.forward_features(x)
    if f_cnn.shape[2:] != f_vit.shape[2:]:
        f_vit = F.interpolate(f_vit, size=f_cnn.shape[2:], mode="bilinear", align_corners=False)
    f = torch.cat([f_cnn, f_vit], dim=1)
    f = model.fusion_act(model.fusion_bn(model.fusion_conv(f)))
    return model.gap(f).flatten(1)


def snapshot_backbone_anchor(model, device):
    """快照并冻结主干（非 fc.）全部可训练浮点参数作为 L2-SP 起点 theta_pre（fp32）。"""
    anchor = {}
    for name, p in model.named_parameters():
        if name.startswith("fc."):
            continue
        if p.is_floating_point():
            anchor[name] = p.detach().float().clone().to(device)
            anchor[name].requires_grad_(False)
    if not anchor:
        raise ValueError("未能提取任何主干锚定参数。")
    return anchor


def compute_backbone_drift_sq(model, anchor_params):
    """计算当前主干参数相对起点 theta_pre 的精确 L2 平方位移 sum(||theta - theta_pre||^2)。"""
    sq_sum = None
    for name, p in model.named_parameters():
        if name in anchor_params:
            diff = p.float() - anchor_params[name]
            term = (diff * diff).sum()
            sq_sum = term if sq_sum is None else (sq_sum + term)
    if sq_sum is None:
        return next(model.parameters()).sum() * 0.0
    return sq_sum


def compute_l2sp_loss(model, anchor_params, lambda_sp):
    """计算 L2-SP 惩罚项 (lambda_sp / 2) * ||theta_backbone - theta_pre||_2^2（fp32 精确累加）。"""
    sq_sum = compute_backbone_drift_sq(model, anchor_params)
    drift_val = float(sq_sum.detach().item())
    if float(lambda_sp) <= 0.0:
        return sq_sum * 0.0, drift_val
    return 0.5 * float(lambda_sp) * sq_sum, drift_val


def compute_malignant_aux_bce(logits, labels):
    """零推理增参恶性二分类辅助损失：BCE(y_mal, q)，其中 q = P(InSitu) + P(Invasive)。

    严格在 fp32 对数域用 logsumexp 计算精确二分类对数几率 logit_mal = log(q / (1 - q))，
    数学上逐位等价于二元交叉熵且在 AMP / 极端 logits 下绝无 log(0) 或 NaN 溢出。
    """
    z = logits.float()
    logit_mal = torch.logsumexp(z[:, [1, 2]], dim=1) - torch.logsumexp(z[:, [0, 3]], dim=1)
    y_mal = ((labels == 1) | (labels == 2)).to(dtype=z.dtype)
    return F.binary_cross_entropy_with_logits(logit_mal, y_mal)


def load_init_fusion_model(init_path, device):
    """从预蒸馏或迁移起点加载 4 类 fusion 模型，返回 (model, model_meta, init_sha256)。"""
    init_sha = file_sha256(init_path)
    payload = torch.load(str(init_path), map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    stored = (payload.get("args") or {}) if isinstance(payload, dict) else {}

    model_meta = {
        "model_variant": str(stored.get("model_variant", "fusion")),
        "fusion_dim": int(stored.get("fusion_dim", 512)),
        "dropout": float(stored.get("dropout", 0.5)),
        "se_ratio": int(stored.get("se_ratio", 32)),
        "vit_variant": str(stored.get("vit_variant", "mobilevit_xxs")),
    }
    if model_meta["model_variant"] != "fusion":
        raise ValueError(f"起点权重必须为 fusion 模型，实际：{model_meta['model_variant']}")

    model = build_model(
        num_classes=4,
        fusion_dim=model_meta["fusion_dim"],
        dropout=model_meta["dropout"],
        se_ratio=model_meta["se_ratio"],
        pretrained=False,
        vit_variant=model_meta["vit_variant"],
        ordinal=False,
        model_variant="fusion",
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model, model_meta, init_sha


def build_optimizer_and_scheduler(model, bracs_head, epochs, lr, min_lr, fc_lr, fc_min_lr,
                                  weight_decay, lambda_sp, backbone_wd_override=None):
    """构建解耦参数组 AdamW 与余弦退火日程（与 train.py warmup=0 时的余弦公式逐轮一致）。"""
    backbone_params = []
    fc_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fc."):
            fc_params.append(p)
        else:
            backbone_params.append(p)

    if backbone_wd_override is not None:
        bb_wd = float(backbone_wd_override)
    else:
        bb_wd = 0.0 if float(lambda_sp) > 0.0 else float(weight_decay)

    groups = [
        {"name": "backbone", "params": backbone_params, "lr": float(lr), "weight_decay": bb_wd},
        {"name": "fc", "params": fc_params, "lr": float(fc_lr), "weight_decay": float(weight_decay)},
    ]
    lambdas = [
        _make_cosine_lambda(epochs, float(lr), float(min_lr)),
        _make_cosine_lambda(epochs, float(fc_lr), float(fc_min_lr)),
    ]
    if bracs_head is not None:
        groups.append({
            "name": "bracs_head",
            "params": [p for p in bracs_head.parameters() if p.requires_grad],
            "lr": float(fc_lr),
            "weight_decay": float(weight_decay),
        })
        lambdas.append(_make_cosine_lambda(epochs, float(fc_lr), float(fc_min_lr)))

    optimizer = AdamW(groups)
    scheduler = LambdaLR(optimizer, lr_lambda=lambdas)
    return optimizer, scheduler, bb_wd


def _make_cosine_lambda(epochs, base_lr, min_lr):
    floor = float(min_lr) / max(float(base_lr), 1e-12)
    denom = max(1, int(epochs))

    def _fn(ep):
        prog = min(max(float(ep) / denom, 0.0), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _fn


@torch.inference_mode()
def evaluate_bach_fold(model, loader, device):
    model.eval()
    probs_list, y_list = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        probs_list.append(probs)
        y_list.append(y.numpy())
    probs_all = np.concatenate(probs_list, axis=0)
    y_all = np.concatenate(y_list, axis=0).astype(np.int64)
    preds_all = probs_all.argmax(axis=1).astype(np.int64)
    metrics = compute_oof_metrics(y_all, probs_all, preds_all)
    return metrics, probs_all, preds_all, y_all


def write_fold_predictions_csv(pred_csv_path, val_rows, probs, preds, y_true):
    with Path(pred_csv_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(BACH_PRED_HEADER)
        for i, row in enumerate(val_rows):
            pid = Path(row["file"]).stem
            t = int(y_true[i])
            p = int(preds[i])
            pr = probs[i]
            writer.writerow([
                i, pid, t, BACH_NAMES_CN[t], p, BACH_NAMES_CN[p],
                f"{pr[0]:.6f}", f"{pr[1]:.6f}", f"{pr[2]:.6f}", f"{pr[3]:.6f}",
            ])


def build_fold_contract(mode, repeat_idx, fold_idx, init_sha256, input_size, epochs,
                        batch_size, lr, min_lr, fc_lr, fc_min_lr, weight_decay,
                        backbone_wd, lambda_sp, seed, bracs_cfg=None, mal_bce_alpha=0.0):
    contract = {
        "schema": "exp051-anti-forgetting-fold-v1",
        "mode": str(mode),
        "repeat": int(repeat_idx),
        "fold": int(fold_idx),
        "init_sha256": str(init_sha256),
        "input_size": int(input_size),
        "resize_mode": "stretch",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "min_lr": float(min_lr),
        "fc_lr": float(fc_lr),
        "fc_min_lr": float(fc_min_lr),
        "weight_decay": float(weight_decay),
        "backbone_wd": float(backbone_wd),
        "lambda_sp": float(lambda_sp),
        "seed": int(seed),
        "selection_metric": "val_raw_macro_auc_bach_only",
        "bracs_cfg": bracs_cfg,
    }
    if float(mal_bce_alpha) > 0.0:
        contract["mal_bce_alpha"] = float(mal_bce_alpha)
    return contract


def save_clean_best_checkpoint(best_path, model, model_meta, input_size, epoch, best_auc,
                               init_sha256, fold_contract):
    """保存 100% 纯净 Python/Tensor 类型、严格兼容 load_model_state(weights_only=True) 的 best.pt。"""
    clean_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    stored_args = {
        "model_variant": str(model_meta["model_variant"]),
        "num_classes": 4,
        "class_labels": list(BACH_CLASS_LABELS),
        "fusion_dim": int(model_meta["fusion_dim"]),
        "dropout": float(model_meta["dropout"]),
        "se_ratio": int(model_meta["se_ratio"]),
        "vit_variant": str(model_meta["vit_variant"]),
        "input_size": int(input_size),
        "resize_mode": "stretch",
        "ordinal": False,
        "data_layout": "bach-whole",
        "init_from_sha256": str(init_sha256),
        "exp051_contract": fold_contract,
    }
    payload = {
        "epoch": int(epoch),
        "best_metric": float(best_auc),
        "selection_policy": train.selection_policy("bach-whole"),
        "model": clean_state,
        "args": stored_args,
    }
    tmp_path = Path(str(best_path) + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, best_path)


def train_single_fold(cv_manifest, repeat_idx, fold_idx, fold_dir, init_from,
                      mode="l2sp", lambda_sp=0.0, epochs=50, batch_size=16,
                      lr=2e-5, min_lr=2e-6, fc_lr=None, fc_min_lr=None,
                      weight_decay=1e-4, backbone_wd_override=None,
                      bracs_data=None, bracs_per_class=64, bracs_loss_weight=1.0,
                      bracs_head_init="from_init", mal_bce_alpha=0.0,
                      input_size=384, seed=0, workers=2, device="cuda"):
    if mode not in ("l2sp", "dual_head"):
        raise ValueError(f"不支持的 mode：{mode}")
    fc_lr = float(lr if fc_lr is None else fc_lr)
    fc_min_lr = float(min_lr if fc_min_lr is None else fc_min_lr)

    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(seed))

    rep = cv_manifest["repeats"][repeat_idx]
    fold = rep["folds"][fold_idx]
    pool = cv_manifest["pool"]
    train_rows = [pool[i] for i in fold["train_indices"]]
    val_rows = [pool[i] for i in fold["val_indices"]]
    assert_redline1_fold_isolation(cv_manifest, train_rows, val_rows)

    # 写出或核对冻结折 split.json（与 run_cv_baseline_r 同结构）
    split_manifest = {
        "schema": "bach-grouped-cv-fold-v1",
        "data_dir": os.path.abspath(cv_manifest["data_dir"]),
        "repeat": int(repeat_idx),
        "repeat_seed": int(rep["seed"]),
        "fold": int(fold_idx),
        "input_size": int(input_size),
        "grouping": cv_manifest["grouping"],
        "class_to_idx": {c: i for i, c in enumerate(BACH_CLASS_LABELS)},
        "train": train_rows,
        "val": val_rows,
    }
    split_path = fold_dir / "split.json"
    if split_path.is_file():
        if json.loads(split_path.read_text(encoding="utf-8")) != split_manifest:
            raise ValueError(f"已有 {split_path} 与当前 CV 折不符，拒绝覆盖。")
    else:
        write_new_json(split_path, split_manifest)

    # 1) 始终先从原始 --init-from 加载模型并冻结生成 theta_pre 锚点（保证续训时锚点绝不漂移）
    model, model_meta, init_sha = load_init_fusion_model(init_from, device)
    anchor_params = snapshot_backbone_anchor(model, device)

    bracs_head = None
    bracs_cfg = None
    if mode == "dual_head":
        if bracs_data is None:
            raise ValueError("dual_head 模式需要提供 bracs_data。")
        bracs_items, bracs_by_label, bracs_train_wsis, bracs_val_wsis = bracs_data
        bracs_head = nn.Linear(model_meta["fusion_dim"], 4).to(device)
        if bracs_head_init == "from_init":
            with torch.no_grad():
                bracs_head.weight.copy_(model.fc.weight.detach())
                bracs_head.bias.copy_(model.fc.bias.detach())
        elif bracs_head_init == "xavier":
            nn.init.xavier_uniform_(bracs_head.weight)
            nn.init.zeros_(bracs_head.bias)
        else:
            raise ValueError(f"未知的 bracs_head_init：{bracs_head_init}")
        bracs_cfg = {
            "n_bracs_train_pool": len(bracs_items),
            "n_bracs_train_wsis": len(bracs_train_wsis),
            "n_bracs_val_wsis_excluded": len(bracs_val_wsis),
            "bracs_per_class": int(bracs_per_class),
            "bracs_loss_weight": float(bracs_loss_weight),
            "bracs_head_init": str(bracs_head_init),
        }

    optimizer, scheduler, bb_wd = build_optimizer_and_scheduler(
        model=model,
        bracs_head=bracs_head,
        epochs=epochs,
        lr=lr,
        min_lr=min_lr,
        fc_lr=fc_lr,
        fc_min_lr=fc_min_lr,
        weight_decay=weight_decay,
        lambda_sp=lambda_sp,
        backbone_wd_override=backbone_wd_override,
    )
    fold_contract = build_fold_contract(
        mode=mode,
        repeat_idx=repeat_idx,
        fold_idx=fold_idx,
        init_sha256=init_sha,
        input_size=input_size,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        min_lr=min_lr,
        fc_lr=fc_lr,
        fc_min_lr=fc_min_lr,
        weight_decay=weight_decay,
        backbone_wd=bb_wd,
        lambda_sp=lambda_sp,
        seed=seed,
        bracs_cfg=bracs_cfg,
        mal_bce_alpha=mal_bce_alpha,
    )

    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_ckpt = fold_dir / "last.pt"
    best_ckpt = fold_dir / "best.pt"
    best_bracs_ckpt = fold_dir / "best_bracs_head.pt"
    pred_csv = fold_dir / "val_predictions.csv"
    val_summary_json = fold_dir / "validation_summary.json"

    start_epoch = 0
    best_auc = float("-inf")
    best_epoch = -1
    prev_elapsed = 0.0

    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        stored_contract = ck.get("exp051_contract")
        if stored_contract != fold_contract:
            raise ValueError(
                f"断点 {last_ckpt} 的配方合同与当前参数不一致，拒绝静默篡改续训：\n"
                f"stored={stored_contract}\ncurrent={fold_contract}"
            )
        saved_ep = int(ck["epoch"])
        if saved_ep >= int(epochs) - 1 and best_ckpt.is_file() and pred_csv.is_file() and val_summary_json.is_file():
            print(f"[Skip] repeat={repeat_idx} fold={fold_idx} 已完成全部 {epochs} 轮，幂等跳过。", flush=True)
            return json.loads(val_summary_json.read_text(encoding="utf-8"))

        model.load_state_dict(ck["model"], strict=True)
        if bracs_head is not None:
            if "bracs_head" not in ck or ck["bracs_head"] is None:
                raise ValueError(f"断点 {last_ckpt} 缺少 bracs_head 状态。")
            bracs_head.load_state_dict(ck["bracs_head"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_amp and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = saved_ep + 1
        best_auc = float(ck["best_auc"])
        best_epoch = int(ck["best_epoch"])
        prev_elapsed = float(ck.get("elapsed_sec", 0.0))

    train_tf, eval_tf = build_bach_whole_transforms(input_size=input_size)
    photos_root = Path(cv_manifest["data_dir"]) / "Photos"
    val_ds = BachFoldDataset(photos_root, val_rows, eval_tf)
    loader_kw = dict(
        num_workers=int(workers),
        pin_memory=use_amp,
        persistent_workers=(int(workers) > 0 and mode == "l2sp"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=int(workers), pin_memory=use_amp, persistent_workers=(int(workers) > 0),
    )

    if mode == "l2sp":
        train_ds = BachFoldDataset(photos_root, train_rows, train_tf)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    else:
        bracs_items, bracs_by_label, _, _ = bracs_data
        dual_ds = DualDomainEpochDataset(photos_root, train_rows, bracs_items, train_tf)
        train_loader = None

    attempt = 0
    while (fold_dir / f"train_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log_path = fold_dir / f"train_attempt_{attempt:03d}.log"
    metrics_csv = fold_dir / "metrics.csv"
    write_header = not metrics_csv.is_file()

    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    with log_path.open("x", encoding="utf-8") as log, metrics_csv.open("a", newline="", encoding="utf-8") as mfh:
        mwriter = csv.writer(mfh)
        if write_header:
            mwriter.writerow([
                "epoch", "lr_bb", "lr_fc", "train_total", "train_ce_bach", "train_ce_bracs",
                "train_l2sp", "backbone_drift_sq", "val_acc", "val_macro_f1", "val_macro_auc",
                "val_benign_rec", "c2b", "c2nm",
            ])
        header_msg = (
            f"[Exp051] mode={mode} repeat={repeat_idx} fold={fold_idx} start_ep={start_epoch}/{epochs} "
            f"lambda_sp={lambda_sp} bb_wd={bb_wd} lr={lr}->{min_lr} fc_lr={fc_lr}->{fc_min_lr} "
            f"init_sha={init_sha[:12]} device={device}"
        )
        print(header_msg, file=log, flush=True)
        print(header_msg, flush=True)

        for ep in range(start_epoch, int(epochs)):
            model.train()
            if bracs_head is not None:
                bracs_head.train()

            if mode == "dual_head":
                plan = sample_dual_domain_epoch_plan(
                    n_bach=len(train_rows),
                    bracs_by_label=bracs_by_label,
                    bracs_per_class=bracs_per_class,
                    seed=seed,
                    repeat_idx=repeat_idx,
                    fold_idx=fold_idx,
                    epoch=ep,
                )
                dual_ds.set_plan(plan)
                # plan 已由纯函数整体确定性洗牌，DataLoader 用 shuffle=False 保证逐样本顺序完全可复现
                epoch_loader = DataLoader(
                    dual_ds, batch_size=batch_size, shuffle=False,
                    num_workers=int(workers), pin_memory=use_amp,
                )
            else:
                epoch_loader = train_loader

            sum_tot = 0.0
            sum_ce_bach = 0.0
            sum_ce_bracs = 0.0
            sum_sp = 0.0
            last_drift_sq = 0.0
            n_steps = 0

            for batch in epoch_loader:
                optimizer.zero_grad(set_to_none=True)
                if mode == "l2sp":
                    x, y = batch
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(x)
                        loss_ce_bach = F.cross_entropy(logits, y)
                    loss_sp, last_drift_sq = compute_l2sp_loss(model, anchor_params, lambda_sp)
                    loss = loss_ce_bach.float() + loss_sp
                    if float(mal_bce_alpha) > 0.0:
                        loss = loss + float(mal_bce_alpha) * compute_malignant_aux_bce(logits, y)
                    ce_bracs_val = 0.0
                    ce_bach_val = float(loss_ce_bach.detach().item())
                else:
                    x, y, dom = batch
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    dom = dom.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        gap_feat = extract_gap_features(model, x)
                        feat_drop = model.dropout(gap_feat)
                        mask_bach = (dom == 0)
                        mask_bracs = (dom == 1)
                        loss_ce_bach = (
                            F.cross_entropy(model.fc(feat_drop[mask_bach]), y[mask_bach])
                            if mask_bach.any() else feat_drop.sum() * 0.0
                        )
                        loss_ce_bracs = (
                            F.cross_entropy(bracs_head(feat_drop[mask_bracs]), y[mask_bracs])
                            if mask_bracs.any() else feat_drop.sum() * 0.0
                        )
                    loss_sp, last_drift_sq = compute_l2sp_loss(model, anchor_params, lambda_sp)
                    loss = (
                        loss_ce_bach.float()
                        + float(bracs_loss_weight) * loss_ce_bracs.float()
                        + loss_sp
                    )
                    ce_bach_val = float(loss_ce_bach.detach().item()) if bool(mask_bach.any()) else 0.0
                    ce_bracs_val = float(loss_ce_bracs.detach().item()) if bool(mask_bracs.any()) else 0.0

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                sum_tot += float(loss.detach().item())
                sum_ce_bach += ce_bach_val
                sum_ce_bracs += ce_bracs_val
                sum_sp += float(loss_sp.detach().item())
                n_steps += 1

            lr_bb_now = float(optimizer.param_groups[0]["lr"])
            lr_fc_now = float(optimizer.param_groups[1]["lr"])
            scheduler.step()

            denom = max(1, n_steps)
            val_m, _, _, _ = evaluate_bach_fold(model, val_loader, device)
            is_best = float(val_m["macro_auc"]) > best_auc
            if is_best:
                best_auc = float(val_m["macro_auc"])
                best_epoch = int(ep)
                save_clean_best_checkpoint(
                    best_path=best_ckpt,
                    model=model,
                    model_meta=model_meta,
                    input_size=input_size,
                    epoch=ep,
                    best_auc=best_auc,
                    init_sha256=init_sha,
                    fold_contract=fold_contract,
                )
                if bracs_head is not None:
                    aux_payload = {
                        "epoch": int(ep),
                        "best_metric": float(best_auc),
                        "bracs_head": {k: v.detach().cpu().contiguous() for k, v in bracs_head.state_dict().items()},
                        "fusion_dim": int(model_meta["fusion_dim"]),
                        "num_classes": 4,
                    }
                    tmp_aux = Path(str(best_bracs_ckpt) + ".tmp")
                    torch.save(aux_payload, tmp_aux)
                    os.replace(tmp_aux, best_bracs_ckpt)

            elapsed_now = prev_elapsed + (time.perf_counter() - t0)
            last_payload = {
                "epoch": int(ep),
                "best_auc": float(best_auc),
                "best_epoch": int(best_epoch),
                "elapsed_sec": float(elapsed_now),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "bracs_head": (
                    {k: v.detach().cpu() for k, v in bracs_head.state_dict().items()}
                    if bracs_head is not None else None
                ),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "exp051_contract": fold_contract,
            }
            tmp_last = Path(str(last_ckpt) + ".tmp")
            torch.save(last_payload, tmp_last)
            os.replace(tmp_last, last_ckpt)

            mwriter.writerow([
                ep, f"{lr_bb_now:.8f}", f"{lr_fc_now:.8f}",
                f"{sum_tot / denom:.6f}", f"{sum_ce_bach / denom:.6f}", f"{sum_ce_bracs / denom:.6f}",
                f"{sum_sp / denom:.6f}", f"{last_drift_sq:.6f}",
                f"{val_m['acc']:.6f}", f"{val_m['macro_f1']:.6f}", f"{val_m['macro_auc']:.6f}",
                f"{val_m['per_class_recall'][0]:.6f}",
                val_m["cancer_to_benign"], val_m["cancer_to_nonmalignant"],
            ])
            mfh.flush()

            if ep == 0 or (ep + 1) % 10 == 0 or ep == int(epochs) - 1 or is_best:
                msg = (
                    f"ep={ep:02d} lr=({lr_bb_now:.2e},{lr_fc_now:.2e}) "
                    f"ce_b={sum_ce_bach / denom:.4f} ce_r={sum_ce_bracs / denom:.4f} "
                    f"sp={sum_sp / denom:.4f} drift2={last_drift_sq:.4f} | "
                    f"val_F1={val_m['macro_f1']:.4f} AUC={val_m['macro_auc']:.4f} "
                    f"ben={val_m['per_class_recall'][0]:.3f} c2nm={val_m['cancer_to_nonmalignant']}"
                    + (" *BEST*" if is_best else "")
                )
                print(msg, file=log, flush=True)
                print(f"  [r{repeat_idx}f{fold_idx}] {msg}", flush=True)

    # 重新加载 best.pt 生成最终折外预测 CSV 与验证摘要（并量化最优权重的最终主干位移）
    best_obj = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_obj["model"], strict=True)
    model.to(device).eval()
    best_drift_sq = float(compute_backbone_drift_sq(model, anchor_params).detach().item())
    final_m, probs, preds, y_true = evaluate_bach_fold(model, val_loader, device)
    write_fold_predictions_csv(pred_csv, val_rows, probs, preds, y_true)

    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_amp else 0.0
    summary = {
        "schema": "exp051-fold-validation-summary-v1",
        "mode": mode,
        "repeat": int(repeat_idx),
        "fold": int(fold_idx),
        "best_epoch": int(best_obj["epoch"]),
        "best_macro_auc": float(best_obj["best_metric"]),
        "best_ckpt_sha256": file_sha256(best_ckpt),
        "init_from_sha256": init_sha,
        "backbone_drift_sq_at_best": round(best_drift_sq, 6),
        "peak_cuda_mib": round(peak_mib, 2),
        "elapsed_sec": round(prev_elapsed + (time.perf_counter() - t0), 2),
        "contract": fold_contract,
        "val_metrics": final_m,
    }
    val_summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="实验 051：流形锚定防遗忘微调（L2-SP / 双域解耦分类头）")
    parser.add_argument("--cv-manifest", default=".scratch/cv-5x3-20261214/cv_manifest.json")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--init-from", default=PRETRAIN_050U_PATH)
    parser.add_argument("--allow-custom-init", action="store_true",
                        help="允许使用非 050-U 默认 SHA256 的起点权重（如对照实验或单元测试）")
    parser.add_argument("--mode", choices=["l2sp", "dual_head"], default="l2sp")
    parser.add_argument("--lambda-sp", type=float, default=0.0)
    parser.add_argument("--backbone-wd", type=float, default=None,
                        help="显式指定主干 AdamW weight_decay；默认当 lambda_sp>0 时自动置 0.0")
    parser.add_argument("--repeats", type=int, nargs="+", default=[0])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--fc-lr", type=float, default=None,
                        help="分类头起始学习率（默认与 --lr 相同以保持单因素对照）")
    parser.add_argument("--fc-min-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bracs-dir", default="BRACS_pre2048")
    parser.add_argument("--bracs-per-class", type=int, default=64)
    parser.add_argument("--bracs-loss-weight", type=float, default=1.0)
    parser.add_argument("--bracs-head-init", choices=["from_init", "xavier"], default="from_init")
    parser.add_argument("--mal-bce-alpha", type=float, default=0.0,
                        help="零增参恶性二分类辅助损失权重 alpha * BCE(y_mal, P(InSitu)+P(Invasive))，默认 0.0 关闭")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    cv_manifest = json.loads(Path(args.cv_manifest).read_text(encoding="utf-8"))
    if args.summarize_only:
        for rep_idx in args.repeats:
            m = summarize_repeat_oof(cv_manifest, rep_idx, args.output_root)
            print(f"=== Repeat {rep_idx} OOF ===", json.dumps(m, ensure_ascii=False, indent=2))
        return

    if not Path(args.init_from).is_file():
        raise FileNotFoundError(f"缺少初始化权重：{args.init_from}")
    actual_sha = file_sha256(args.init_from)
    if not args.allow_custom_init and actual_sha != PRETRAIN_050U_SHA256:
        raise ValueError(
            f"初始化权重 SHA256 ({actual_sha}) 与锁定的 050-U 最佳权重 ({PRETRAIN_050U_SHA256}) 不符；"
            "若确需使用其他权重请显式传入 --allow-custom-init。"
        )

    bracs_data = None
    if args.mode == "dual_head":
        bracs_data = enumerate_bracs_train_pool(args.bracs_dir, allowed_split="train")
        print(
            f"[BRACS train pool] n_images={len(bracs_data[0])}, "
            f"n_train_wsis={len(bracs_data[2])}, n_val_wsis_excluded={len(bracs_data[3])} (0 WSI overlap)",
            flush=True,
        )

    for rep_idx in args.repeats:
        for f_idx in args.folds:
            fold_dir = Path(args.output_root) / f"rep{rep_idx}_fold{f_idx}"
            train_single_fold(
                cv_manifest=cv_manifest,
                repeat_idx=rep_idx,
                fold_idx=f_idx,
                fold_dir=fold_dir,
                init_from=args.init_from,
                mode=args.mode,
                lambda_sp=args.lambda_sp,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                min_lr=args.min_lr,
                fc_lr=args.fc_lr,
                fc_min_lr=args.fc_min_lr,
                weight_decay=args.weight_decay,
                backbone_wd_override=args.backbone_wd,
                bracs_data=bracs_data,
                bracs_per_class=args.bracs_per_class,
                bracs_loss_weight=args.bracs_loss_weight,
                bracs_head_init=args.bracs_head_init,
                mal_bce_alpha=args.mal_bce_alpha,
                input_size=args.input_size,
                seed=args.seed,
                workers=args.workers,
                device=args.device,
            )
        if sorted(args.folds) == [0, 1, 2, 3, 4]:
            m = summarize_repeat_oof(cv_manifest, rep_idx, args.output_root)
            print(
                f"=== [Repeat {rep_idx} OOF Summary] ACC={m['acc']:.4f} "
                f"F1={m['macro_f1']:.4f} AUC={m['macro_auc']:.4f} "
                f"rec={[round(x, 4) for x in m['per_class_recall']]} "
                f"c2b={m['cancer_to_benign']} c2nm={m['cancer_to_nonmalignant']} ===",
                flush=True,
            )


if __name__ == "__main__":
    main()

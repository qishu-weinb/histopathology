# -*- coding: utf-8 -*-
"""BACH 数据集 5 折交叉验证 + 集成评估。

- 将 --data-dir/train 按类别分层分成 --folds 折；
- 每折：4 折训练、1 折验证（按验证集 AUC 选最优），保存 fold 的 best 模型；
- 汇总 5 折验证指标（均值 ± 标准差）；
- 最后用 5 个模型在 --data-dir/val 上做概率平均集成评估。

复用 train.py 的训练/评估组件。
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from experiment_io import write_new_json
from model import SqueezeNetSEMautoMobileViT, load_model_state
from model_factory import validate_legacy_entrypoint
from train import (IMAGENET_MEAN, IMAGENET_STD, BACH_ORDINAL_RANKS, Logger,
                   ModelEMA, TETLoss, class_names, compute_metrics, evaluate,
                   extract_source_id, format_metrics, parse_class_weights,
                   resolve_attempt_log_path, train_one_epoch,
                   validate_source_grouping)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def patient_group_kfold(train_ds, k, seed, scheme="bach"):
    """按来源（切片/患者）id 分组的 k 折划分，避免同一来源 patch 跨折泄漏。

    返回每折的验证样本索引列表。假设每个来源属于单一类别，按来源类别分层分组；
    该假设由 validate_source_grouping 显式校验。
    """
    samples = train_ds.samples  # [(path, label), ...]
    pids = np.array([extract_source_id(p, scheme) for p, _ in samples])
    labels = np.array([lbl for _, lbl in samples])
    validate_source_grouping(pids, labels)

    # 每个来源 -> 类别（来源单一类别，取该来源第一个 patch 的类别）
    unique_pids, first_idx = np.unique(pids, return_index=True)
    pid_to_label = dict(zip(unique_pids, labels[first_idx]))

    # 按来源类别分层，把来源分成 k 组（每组来源数尽量均衡）
    n_classes = int(labels.max()) + 1
    rng = np.random.default_rng(seed)
    patient_folds = [[] for _ in range(k)]
    for c in range(n_classes):
        pids_c = [pid for pid in unique_pids if pid_to_label[pid] == c]
        rng.shuffle(pids_c)
        for f, part in enumerate(np.array_split(pids_c, k)):
            patient_folds[f].extend(part)

    # 每折验证样本索引 = 属于该折来源的 patch
    folds_val = []
    for f in range(k):
        fold_pids = set(patient_folds[f])
        val_idx = [i for i, pid in enumerate(pids) if pid in fold_pids]
        folds_val.append(val_idx)

    n_patients_per_fold = [len(patient_folds[f]) for f in range(k)]
    return folds_val, n_patients_per_fold


def build_model(args, device):
    return SqueezeNetSEMautoMobileViT(
        num_classes=args.num_classes,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        se_ratio=args.se_ratio,
        pretrained=True,
        vit_variant=args.vit_variant,
        ordinal=args.ordinal,
    ).to(device)


@torch.no_grad()
def predict_probs(model, loader, device):
    """返回 (labels, probs)，probs 形状 [N, C]。"""
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def save_ensemble_predictions(labels, probs, cn, path):
    preds = probs.argmax(axis=1)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        prob_cols = [f"p_{cn.get(c, c)}" for c in range(probs.shape[1])]
        w.writerow(["index", "true", "true_name", "pred", "pred_name"] + prob_cols)
        for idx, (lab, pred, prob) in enumerate(zip(labels, preds, probs)):
            w.writerow([idx, int(lab), cn.get(int(lab), lab),
                        int(pred), cn.get(int(pred), pred)] +
                       [f"{x:.6f}" for x in prob])


# ---------------------------------------------------------------------------
# 单折训练
# ---------------------------------------------------------------------------
def run_fold(fold, train_ds, val_idx, args, device, logger, eval_transform):
    """训练一个 fold，返回 (验证集最优 metrics dict, best 文件名)。"""
    n = len(train_ds)
    val_set = set(val_idx)
    train_idx = [i for i in range(n) if i not in val_set]

    train_subset = Subset(train_ds, train_idx)
    # 验证必须用固定预处理：共享 train_ds 的随机增强会让同一张验证图片
    # 每次读取结果不同，选模 AUC 不可复现。ImageFolder 枚举顺序确定，索引可复用。
    val_ds = datasets.ImageFolder(
        os.path.join(args.data_dir, "train"), transform=eval_transform)
    if [p for p, _ in val_ds.samples] != [p for p, _ in train_ds.samples]:
        raise ValueError("验证集重建的样本顺序与训练集不一致，拒绝用错位索引划分。")
    val_subset = Subset(val_ds, val_idx)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers,
                            pin_memory=True)

    model = build_model(args, device)

    # 分层学习率：ViT 预训练主干用小学习率（与 train.py 一致）
    vit_ids = {id(p) for p in model.vit.parameters()}
    optimizer = AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in vit_ids],
          "lr": args.lr},
         {"params": model.vit.parameters(),
          "lr": args.lr * args.vit_lr_scale}],
        lr=args.lr, weight_decay=args.weight_decay)

    # 线性 warmup + 余弦退火（与 train.py 一致）
    def lr_lambda(ep):
        if ep < args.warmup_epochs:
            return (ep + 1) / max(1, args.warmup_epochs)
        prog = (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda",
                                  enabled=args.amp and device.startswith("cuda"))
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None

    # 损失：有序(模型输出 log-P，CE 即 NLL) / TET / CE
    if args.ordinal:
        criterion = nn.CrossEntropyLoss()
    elif args.loss == "tet":
        criterion = TETLoss(t=args.tet_t, lambda_entropy=args.tet_lambda)
    else:
        # 类别权重（BACH 均衡时 auto 得到接近 1 的权重，无害）
        train_subset.targets = np.asarray(
            train_ds.targets, dtype=np.int64)[np.asarray(train_idx, dtype=np.int64)]
        class_weights = parse_class_weights(args, train_loader, device, logger)
        criterion = nn.CrossEntropyLoss(weight=class_weights,
                                        label_smoothing=args.label_smoothing)

    fold_dir = os.path.join(args.ckpt_dir, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)
    # 拒绝覆盖保护：中断残留的旧 best 永不重写；历史 CV 产物只有 best.pt
    # 时不能伪造缺失的优化器状态做折内续训，只能整折重跑并另起新文件。
    best_name = "best.pt"
    index = 2
    while os.path.exists(os.path.join(fold_dir, best_name)):
        best_name = f"best_{index:02d}.pt"
        index += 1

    best_auc = -1.0
    best_metrics = None
    for epoch in range(args.epochs):
        train_loss, train_acc, elapsed = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args,
            logger, scaler, ema)

        # 评估与选模型用 EMA 权重（与 train.py 一致）
        backup = None
        if ema is not None:
            backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema.shadow)
        val_m, _, _ = evaluate(model, val_loader, criterion, device)
        logger.log(
            f"[fold {fold} ep {epoch}/{args.epochs}] "
            f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
            f"val_acc {val_m['acc']:.4f} val_auc {val_m['auc']:.4f} "
            f"val_f1 {val_m['macro_f1']:.4f} | {elapsed:.1f}s")
        scheduler.step()

        if val_m["auc"] > best_auc:
            best_auc = val_m["auc"]
            best_metrics = val_m
            # 统一 checkpoint 格式为 {"model": ..., "args": ...}（与 train.py 一致）
            # 写入唯一化的 best_name：中断残留的旧 best 永不覆盖。
            torch.save({"model": model.state_dict(), "args": vars(args)},
                       os.path.join(fold_dir, best_name))

        if backup is not None:
            model.load_state_dict(backup)

    return best_metrics, best_name


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="BACH 5 折交叉验证")
    p.add_argument("--data-dir", default="BACH/BACH")
    p.add_argument("--pid-scheme", default="bach",
                   choices=["bach", "dataset_split"],
                   help="来源 id 提取规则：bach=第 1 段，dataset_split=第 3 段；用错会校验报错")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fusion-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--se-ratio", type=int, default=32)
    p.add_argument("--vit-variant", default="mobilevit_xxs")
    p.add_argument("--ckpt-dir", default="checkpoints_bach_cv")
    p.add_argument("--log-file", default="train_bach_cv.log")
    p.add_argument("--pred-file", default="predictions_bach_cv.csv")
    p.add_argument("--log-every", type=int, default=500)
    # 与 train.py 对齐的训练 recipe
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--class-weights", default="auto")
    p.add_argument("--loss", default="ce", choices=["ce", "tet"],
                   help="损失函数：ce=交叉熵(+label smoothing)，tet=TET Loss")
    p.add_argument("--ordinal", action="store_true",
                   help="有序回归头（单分数+有序阈值），此时用交叉熵作为 NLL")
    p.add_argument("--tet-t", type=float, default=0.5, help="TET 温度")
    p.add_argument("--tet-lambda", type=float, default=0.1, help="TET 熵权重")
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--vit-lr-scale", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--mixup", type=float, default=0.2,
                   help="Mixup 触发概率；0 关闭")
    p.add_argument("--cutmix", type=float, default=0.2,
                   help="CutMix 触发概率；0 关闭")
    return p.parse_args()


def fold_marker_path(args, fold):
    return os.path.join(args.ckpt_dir, f"fold{fold}", "fold_metrics.json")


# 折完成记录必须绑定的完整配方：只查 seed/folds 等少数参数时，改变学习率
# 仍可能引用旧折结果，拼出对不上任何一次运行的假汇总。
CV_RECIPE_KEYS = (
    "seed", "folds", "epochs", "pid_scheme", "input_size", "num_classes",
    "batch_size", "lr", "min_lr", "weight_decay", "warmup_epochs",
    "vit_lr_scale", "label_smoothing", "class_weights", "loss", "tet_t",
    "tet_lambda", "ordinal", "ema_decay", "amp", "mixup", "cutmix",
    "fusion_dim", "dropout", "se_ratio", "vit_variant",
)


def fold_recipe_snapshot(args):
    return {k: getattr(args, k) for k in CV_RECIPE_KEYS}


def fold_split_identity(args, train_ds, val_idx):
    """折划分身份：验证样本 (相对路径, 类别, 来源 id) 清单的规范化哈希。

    只哈希图片总数与索引不够——同数量换图片时索引不变但数据已换；
    必须绑定每个验证样本的实际文件、标签与来源（切片/患者）id。"""
    train_root = os.path.join(args.data_dir, "train")
    records = []
    for i in sorted(int(v) for v in val_idx):
        path, label = train_ds.samples[i]
        records.append([os.path.relpath(path, train_root).replace("\\", "/"),
                        int(label), extract_source_id(path, args.pid_scheme)])
    payload = json.dumps({"n_samples": len(train_ds), "val": records},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_fold_marker(args, fold, split_identity=None):
    """完成记录用于中断后只跳过已完成的折。

    配方任一字段与记录不一致直接拒绝——那是另一组交叉验证的产物，混用会把
    不同划分的折拼成假的汇总；折划分身份（数据内容）与 best_file 存在性同样
    校验。旧版记录未绑定配方/划分时同样拒绝，防止凭目录名误引用。"""
    path = fold_marker_path(args, fold)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    recorded = data.get("recipe")
    if not isinstance(recorded, dict):
        raise ValueError(
            f"fold {fold} 的完成记录未绑定完整配方（旧版记录）；无法确认与当前"
            "运行同组，请换新 --ckpt-dir 整组重跑。")
    current = fold_recipe_snapshot(args)
    mismatch = {k: (recorded.get(k), v) for k, v in current.items()
                if recorded.get(k) != v}
    if mismatch:
        detail = "；".join(f"{k}：记录={e}，当前={a}" for k, (e, a) in mismatch.items())
        raise ValueError(
            f"fold {fold} 的完成记录与当前配方不一致（{detail}）；"
            "这是另一组交叉验证的产物，禁止混用，请换新 --ckpt-dir。")
    if split_identity is not None and \
            data.get("val_index_sha256") != split_identity:
        raise ValueError(
            f"fold {fold} 的完成记录折划分身份与当前不一致"
            f"（记录={data.get('val_index_sha256')}，当前={split_identity}）；"
            "数据内容或划分已变化，禁止混用，请换新 --ckpt-dir。")
    best_file = data.get("best_file")
    if not best_file or not os.path.isfile(
            os.path.join(args.ckpt_dir, f"fold{fold}", best_file)):
        raise ValueError(
            f"fold {fold} 的完成记录指向 best 文件 {best_file!r}，但文件缺失；"
            "产物与记录不一致，禁止把该折计入汇总。")
    return data


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    requested_log = args.log_file
    args.log_file = resolve_attempt_log_path(requested_log)
    logger = Logger(args.log_file)
    if args.log_file != requested_log:
        logger.log(f"[日志隔离] 历史日志已存在（{requested_log}），本次启动"
                   f"独立写入 {args.log_file}；旧日志原样保留。")

    # ---- 数据 ----
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = datasets.ImageFolder(
        os.path.join(args.data_dir, "train"), transform=train_transform)
    cn = class_names(train_ds)
    logger.log(f"数据集：{len(train_ds)} 张训练图，{args.num_classes} 类：{cn}")
    logger.log(f"患者级 5 折交叉验证（按患者 id 分组，避免同患者 patch 跨折泄漏），"
               f"每折 {args.epochs} epochs")

    # ---- hold-out 目录与同源重叠检查（与 train.py 同口径：告警升级为拒绝） ----
    held_root = os.path.join(args.data_dir, "val")
    if not os.path.isdir(held_root):
        held_root = os.path.join(args.data_dir, "test")
    if os.path.isdir(held_root):
        train_keys = set(zip(
            [lbl for _, lbl in train_ds.samples],
            [extract_source_id(p, args.pid_scheme) for p, _ in train_ds.samples]))
        held_tmp = datasets.ImageFolder(held_root)
        held_keys = {(lbl, extract_source_id(p, args.pid_scheme))
                     for p, lbl in held_tmp.samples}
        n_overlap = len(train_keys & held_keys)
        if n_overlap:
            raise ValueError(
                f"train 与 {held_root} 有 {n_overlap} 个同类相同来源 id，"
                "存在数据泄漏，hold-out 集成指标不可信；拒绝继续。"
                "请按来源 id 重切 hold-out。")

    # ---- 患者级 5 折训练 ----
    folds_val, n_patients = patient_group_kfold(train_ds, args.folds, args.seed,
                                                args.pid_scheme)
    logger.log(f"按患者 id 分成 {args.folds} 折，每折验证患者数：{n_patients}")
    fold_metrics = []
    fold_identities = [fold_split_identity(args, train_ds, folds_val[f])
                       for f in range(args.folds)]
    for f in range(args.folds):
        marker = read_fold_marker(args, f, fold_identities[f])
        if marker is not None:
            logger.log(f"===== Fold {f}/{args.folds} 已完成，跳过"
                       "（原产物保留；每次启动日志独立成文件） =====")
            fold_metrics.append(marker["metrics"])
            continue
        if os.path.exists(os.path.join(args.ckpt_dir, f"fold{f}", "best.pt")):
            raise ValueError(
                f"fold {f} 存在上次中断的 best.pt 但无完成记录；CV 不支持折内"
                "续训，同目录静默重训会产生与日志对不上的折结果。"
                "请换新 --ckpt-dir 整组重跑，或先移走中断产物。")
        logger.log(f"===== Fold {f}/{args.folds} 开始 =====")
        m, best_name = run_fold(
            f, train_ds, folds_val[f], args, device, logger, eval_transform)
        minimal = {k: float(m[k]) for k in ("acc", "auc", "macro_f1")}
        write_new_json(fold_marker_path(args, f), {
            "fold": f, "recipe": fold_recipe_snapshot(args),
            "best_file": best_name,
            "val_index_sha256": fold_identities[f],
            "metrics": minimal})
        fold_metrics.append(minimal)
        logger.log(f"Fold {f} 最优验证集: acc={m['acc']:.4f} "
                   f"auc={m['auc']:.4f} macro_f1={m['macro_f1']:.4f}")

    # ---- 5 折汇总 ----
    accs = np.array([m["acc"] for m in fold_metrics])
    aucs = np.array([m["auc"] for m in fold_metrics])
    f1s = np.array([m["macro_f1"] for m in fold_metrics])
    logger.log("===== 5 折交叉验证汇总（验证集）=====")
    logger.log(f"accuracy : {accs.mean():.4f} ± {accs.std():.4f}")
    logger.log(f"macro-AUC: {aucs.mean():.4f} ± {aucs.std():.4f}")
    logger.log(f"macro-F1 : {f1s.mean():.4f} ± {f1s.std():.4f}")
    logger.log(f"各折 acc : {[round(float(a), 4) for a in accs]}")
    logger.log(f"各折 auc : {[round(float(a), 4) for a in aucs]}")

    # ---- 集成评估 hold-out ----
    if os.path.isdir(held_root):
        held_ds = datasets.ImageFolder(held_root, transform=eval_transform)
        held_loader = DataLoader(held_ds, batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers,
                                 pin_memory=True)
        logger.log(f"===== 5 模型集成在 hold-out({held_root}, {len(held_ds)} 张) 上评估 =====")
        labels, probs_sum = None, None
        for f in range(args.folds):
            # 按完成记录加载该折实际的 best 文件名（中断重跑会写 best_02.pt 等，
            # 历史产物保留；固定读 best.pt 会静默集成到中断前的旧模型）。
            marker = read_fold_marker(args, f, fold_identities[f])
            if marker is None:
                raise FileNotFoundError(
                    f"fold {f} 缺少完成记录，无法确定参与集成的 best 文件。")
            best_name = marker.get("best_file")
            if not best_name:
                raise ValueError(
                    f"fold {f} 的完成记录缺少 best_file，"
                    "无法确定参与集成的模型文件，禁止猜测旧路径。")
            ckpt = os.path.join(args.ckpt_dir, f"fold{f}", best_name)
            state, checkpoint_args = load_model_state(ckpt, device)
            validate_legacy_entrypoint(checkpoint_args, 'train_cv.py')
            model = build_model(args, device)
            model.load_state_dict(state)
            lab, p = predict_probs(model, held_loader, device)
            labels = lab
            probs_sum = p if probs_sum is None else probs_sum + p
            logger.log(f"  fold {f} 模型已参与集成")
        probs_avg = probs_sum / args.folds
        m = compute_metrics(labels, probs_avg, ordinal_ranks=BACH_ORDINAL_RANKS)
        m["loss"] = float("nan")
        logger.log(format_metrics("ensemble_test", m, cn))
        save_ensemble_predictions(labels, probs_avg, cn, args.pred_file)
        logger.log(f"集成预测已写入 {args.pred_file}（共 {len(labels)} 张）")
    else:
        logger.log("未找到 val/ 或 test/ 目录，跳过 hold-out 集成评估。")


if __name__ == "__main__":
    main()

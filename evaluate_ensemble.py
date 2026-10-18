# -*- coding: utf-8 -*-
"""BACH 5 折集成评估：out-of-fold 温度缩放 + 约登指数阈值 + hold-out 测试。

流程：
1. 复现 train_cv.py 的患者级 5 折划分（同 seed），得到 out-of-fold (OOF) 预测；
2. 在 OOF 上拟合温度系数 T（最小化 NLL），并逐类搜索约登指数最优阈值；
3. 在 hold-out（BACH/val）上做 5 模型集成，对比多种决策规则；
4. 导出带 T 和阈值的校准集成模型文件。

注意：T 与阈值只在 OOF（训练池内）上拟合，hold-out 全程不参与，无泄漏。
"""

import argparse
import os
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import load_model_state
from train_cv import build_model, patient_group_kfold
from train import IMAGENET_MEAN, IMAGENET_STD, class_names, compute_metrics


def make_tf(input_size):
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    outs, labels = [], []
    use_amp = device.startswith("cuda")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(x)
        outs.append(logits.float().cpu())
        labels.append(y)
    return torch.cat(outs).numpy(), torch.cat(labels).numpy()


def fit_temperature(oof_logits, labels, num_classes):
    """在 OOF logits 上网格搜索温度 T（最小化 NLL）。"""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 10.0, 96):
        probs = F.softmax(torch.from_numpy(oof_logits) / t, dim=1).numpy()
        nll = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_nll, best_t = nll, t
    # 细化
    for t in np.linspace(best_t * 0.8, best_t * 1.25, 60):
        probs = F.softmax(torch.from_numpy(oof_logits) / t, dim=1).numpy()
        nll = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_nll, best_t = nll, t
    return float(best_t), best_nll


def fit_youden_thresholds(oof_logits, labels, num_classes, temperature):
    """逐类 one-vs-rest 搜索约登指数 (tpr - fpr) 最大的阈值。"""
    from sklearn.metrics import roc_curve
    probs = F.softmax(torch.from_numpy(oof_logits) / temperature, dim=1).numpy()
    thresholds = np.zeros(num_classes)
    for c in range(num_classes):
        y_bin = (labels == c).astype(int)
        fpr, tpr, thr = roc_curve(y_bin, probs[:, c])
        j = tpr - fpr
        thresholds[c] = thr[int(np.argmax(j))]
    return thresholds


def ece(probs, labels, n_bins=15):
    """期望校准误差（越低越好）。"""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += np.abs(acc[m].mean() - conf[m].mean()) * m.mean()
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="BACH/BACH")
    ap.add_argument("--pid-scheme", default="bach",
                    choices=["bach", "dataset_split"],
                    help="来源 id 提取规则；用错会校验报错")
    ap.add_argument("--ckpt-dir", default="checkpoints_bach_cv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ensemble_bach_calibrated.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = make_tf(args.input_size)
    train_ds = datasets.ImageFolder(os.path.join(args.data_dir, "train"), transform=tf)
    holdout_ds = datasets.ImageFolder(os.path.join(args.data_dir, "val"), transform=tf)
    n_classes = len(train_ds.classes)
    cn = [class_names(train_ds)[i] for i in range(n_classes)]
    print(f"train {len(train_ds)} 张，hold-out {len(holdout_ds)} 张，{n_classes} 类")

    folds_val, _ = patient_group_kfold(train_ds, args.folds, args.seed,
                                       args.pid_scheme)

    margs = types.SimpleNamespace(
        num_classes=n_classes, fusion_dim=512, dropout=0.3, se_ratio=32,
        input_size=args.input_size, vit_variant="mobilevit_xxs")

    oof_logits = np.zeros((len(train_ds), n_classes), dtype=np.float32)
    holdout_logits = np.zeros((args.folds, len(holdout_ds), n_classes), dtype=np.float32)
    for f in range(args.folds):
        ckpt = os.path.join(args.ckpt_dir, f"fold{f}", "best.pt")
        if not os.path.exists(ckpt):
            print(f"[跳过] {ckpt} 不存在")
            continue
        model = build_model(margs, device)
        state, _ = load_model_state(ckpt, device)
        model.load_state_dict(state)
        val_loader = DataLoader(Subset(train_ds, folds_val[f]),
                                batch_size=args.batch_size, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
        lg, lb = predict_logits(model, val_loader, device)
        oof_logits[folds_val[f]] = lg
        ho_loader = DataLoader(holdout_ds, batch_size=args.batch_size,
                               shuffle=False, num_workers=args.workers,
                               pin_memory=True)
        hl, hlabels = predict_logits(model, ho_loader, device)
        holdout_logits[f] = hl
        m = compute_metrics(hlabels, F.softmax(torch.from_numpy(hl), dim=1).numpy())
        print(f"fold {f}:  hold-out acc={m['acc']:.4f} auc={m['auc']:.4f} f1={m['macro_f1']:.4f}")

    y_all = np.array([lbl for _, lbl in train_ds.samples])
    T, nll = fit_temperature(oof_logits, y_all, n_classes)
    print(f"\n温度系数 T = {T:.3f}（OOF NLL = {nll:.4f}）")
    thr = fit_youden_thresholds(oof_logits, y_all, n_classes, T)
    print("约登指数阈值 per class:", dict(zip(cn, np.round(thr, 3))))

    # OOF 上校准前后对比
    probs_raw = F.softmax(torch.from_numpy(oof_logits), dim=1).numpy()
    probs_cal = F.softmax(torch.from_numpy(oof_logits) / T, dim=1).numpy()
    print(f"OOF ECE: 原始 {ece(probs_raw, y_all):.4f} -> 温度缩放后 {ece(probs_cal, y_all):.4f}")

    # hold-out 集成（各 fold 顺序一致，shuffle=False）
    ens_raw = F.softmax(torch.from_numpy(holdout_logits.mean(axis=0)), dim=1).numpy()
    ens_cal = F.softmax(torch.from_numpy(holdout_logits.mean(axis=0) / T), dim=1).numpy()

    def youden_predict(probs, thresholds):
        # 逐类阈值启发式：概率除以该类约登阈值后再 argmax，让"概率超过
        # 自身阈值"的类更容易胜出。阈值先 clip 防除零。
        return np.argmax(probs / np.maximum(thresholds, 1e-12), axis=1)

    def metrics_from_pred(labels, pred):
        """由实际决策 pred 计算 acc 与 macro-F1。

        不能用 compute_metrics(labels, probs)（它内部再 argmax，等价于忽略
        传入的决策规则），否则不同规则会共享同一概率矩阵、指标差异被掩盖。
        """
        labels = np.asarray(labels)
        pred = np.asarray(pred)
        acc = float((pred == labels).mean())
        f1s = []
        for c in range(int(labels.max()) + 1):
            tp = int(((pred == c) & (labels == c)).sum())
            fp = int(((pred == c) & (labels != c)).sum())
            fn = int(((pred != c) & (labels == c)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1s.append(2 * prec * rec / max(prec + rec, 1e-12))
        return acc, float(np.mean(f1s))

    yd = youden_predict(ens_cal, thr)
    rules = {
        "argmax（原始）": (ens_raw.argmax(axis=1), ens_raw),
        "argmax（温度缩放）": (ens_cal.argmax(axis=1), ens_cal),
        "约登阈值（温度缩放）": (yd, ens_cal),
    }
    print("\n===== hold-out 集成结果（5 模型平均）=====")
    for name, (pred, probs) in rules.items():
        acc, mf1 = metrics_from_pred(hlabels, pred)
        auc = compute_metrics(hlabels, probs)["auc"]
        print(f"{name}: acc={acc:.4f} auc={auc:.4f} macro_f1={mf1:.4f} ECE={ece(probs, hlabels):.4f}")

    # 保存校准集成
    state_dicts = {}
    for f in range(args.folds):
        ckpt = os.path.join(args.ckpt_dir, f"fold{f}", "best.pt")
        if os.path.exists(ckpt):
            state_dicts[f"fold{f}"], _ = load_model_state(ckpt, "cpu")
    torch.save({
        "state_dicts": state_dicts,
        "temperature": T,
        "youden_thresholds": thr,
        "class_names": cn,
        "input_size": args.input_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }, args.out)
    print(f"\n已保存校准集成模型 -> {args.out}")


if __name__ == "__main__":
    main()

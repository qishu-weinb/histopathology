"""TTA and multi-seed ensemble evaluation with per-image evidence.

Reuses train.py's dataloaders and prediction functions; does not modify train.py,
so the frozen training-code hashes stay unchanged. Real image inference only.

031 起支持显式目录列表：--ckpt-dirs 逗号分隔的 checkpoint 目录，
--seeds 对应的训练种子（载入 best.pt 时逐组校验 expected_seed）；
不传时保持旧行为（--base/seed{N}，SEEDS 0/1/2）。

2026-10-29 按方案任务4改造：
- --eval-split val|test 显式选择评估划分（默认 val），只迭代选中的 loader，
  验证模式绝不访问 test loader；
- TTA 必须显式 --tta 开启，默认不触发；
- 每个单模型与集成保存逐图证据 JSON（唯一图片ID、真实标签、各类概率、
  预测类别、seed、checkpoint 摘要、划分摘要、预处理配置），写入新文件、
  已有文件永不覆盖；
- 集成平均与跨运行比较都按图片 ID 对齐，划分/标签不一致直接拒绝，
  不靠汇总混淆矩阵推断。
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

import train
from experiment_io import file_sha256, write_new_json
from image_preprocessing import preprocessing_metadata
from model_factory import build_model

BASE = 'checkpoints_bach_fusion_resolution_20261023/384'
SEEDS = (0, 1, 2)


def parse_ensemble_args(argv=None):
    """先摘走本脚本自己的参数，剩余 argv 交给 train.parse_args()。"""
    # allow_abbrev=False：否则 train 的 --seed 会被前缀匹配成 --seeds 吞掉
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--base', default=BASE)
    p.add_argument('--seeds', default=None)
    p.add_argument('--ckpt-dirs', default=None)
    p.add_argument('--eval-split', default='val', choices=['val', 'test'],
                   help='评估划分；默认 val，绝不访问 test loader')
    p.add_argument('--tta', action='store_true',
                   help='显式开启 TTA；默认不触发')
    p.add_argument('--evidence-dir', default='ensemble_evidence',
                   help='逐图证据 JSON 输出目录（新文件，不覆盖）')
    # parse_known_args 显式传参时不含 prog 位（与读 sys.argv 时不同），需去掉首项
    ns, rest = p.parse_known_args(argv[1:] if argv is not None else None)
    sys.argv = [sys.argv[0]] + rest
    seeds = tuple(int(s) for s in ns.seeds.split(',')) if ns.seeds else SEEDS
    dirs = tuple(ns.ckpt_dirs.split(',')) if ns.ckpt_dirs \
        else tuple(f'{ns.base}/seed{s}' for s in seeds)
    if len(dirs) != len(seeds):
        raise ValueError('--ckpt-dirs 与 --seeds 数量必须一致')
    ns.groups = list(zip(seeds, dirs))
    return ns


def load_seed_model(ckpt_dir, args, device, seed):
    model = build_model(
        num_classes=args.num_classes, fusion_dim=args.fusion_dim,
        dropout=args.dropout, se_ratio=args.se_ratio,
        pretrained=False, vit_variant=args.vit_variant,
        ordinal=False, model_variant=args.model_variant)
    model = model.to(device)
    train.load_checkpoint(f'{ckpt_dir}/best.pt', model, device=device,
                          expected_split=getattr(args, 'bach_split', None),
                          expected_seed=seed)
    model.eval()
    return model


def select_eval_loader(loaders, eval_split):
    """只返回选中的划分 loader；验证模式绝不返回/触碰 test loader。"""
    _, val_loader, test_loader = loaders
    if eval_split == 'val':
        if val_loader is None:
            raise ValueError('数据集中没有验证划分，无法按 --eval-split val 评估。')
        return val_loader
    if test_loader is None:
        raise ValueError('数据集中没有独立测试划分，拒绝用验证集冒充 test。')
    return test_loader


def loader_image_ids(loader):
    """按 loader 迭代顺序（shuffle=False）返回每张图片的唯一 ID。

    ID 取相对数据集根目录的路径（正斜杠），同一目录内互一；
    Subset 按 indices 展开，与 DataLoader 实际读取顺序一致。
    """
    ds = loader.dataset
    if isinstance(ds, torch.utils.data.Subset):
        base = ds.dataset
        pairs = [base.samples[i] for i in ds.indices]
        root = getattr(base, 'root', '')
    else:
        pairs = ds.samples
        root = getattr(ds, 'root', '')
    return [os.path.relpath(p, root).replace(os.sep, '/') for p, _ in pairs]


def split_sha256(ids, labels):
    """被评估划分身份：（图片ID, 真实标签）集合的规范化哈希。"""
    payload = json.dumps(sorted([[str(i), int(l)] for i, l in zip(ids, labels)]),
                         ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def preprocessing_config(args, tta):
    meta = preprocessing_metadata(getattr(args, 'resize_mode', 'stretch'))
    meta.update({'input_size': int(args.input_size),
                 'normalize_mean': list(train.IMAGENET_MEAN),
                 'normalize_std': list(train.IMAGENET_STD),
                 'tta_transform': 'dihedral8' if tta else None})
    return meta


def build_evidence(ids, labels, probs, meta):
    """把逐图预测组装成证据 dict；行数、ID 唯一性与标签必须一致。"""
    if not (len(ids) == len(labels) == len(probs)):
        raise ValueError(f'图片ID/标签/概率数量不一致：'
                         f'{len(ids)}/{len(labels)}/{len(probs)}')
    if len(set(map(str, ids))) != len(ids):
        raise ValueError('图片ID存在重复，无法保证逐图证据互一。')
    labels = [int(l) for l in labels]
    rows = []
    for image_id, lab, prob in zip(ids, labels, probs):
        prob = [float(x) for x in prob]
        rows.append({'image_id': str(image_id), 'true': lab,
                     'pred': int(np.argmax(prob)), 'probs': prob})
    ev = dict(meta)
    ev['split_sha256'] = split_sha256(ids, labels)
    ev['rows'] = rows
    return ev


def _evidence_arrays(ev):
    """按 image_id 排序对齐，返回 (ids, trues, preds, probs)；行序无关。"""
    rows = sorted(ev['rows'], key=lambda r: r['image_id'])
    ids = [r['image_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('证据内图片ID重复，拒绝使用。')
    trues = np.array([r['true'] for r in rows])
    preds = np.array([r['pred'] for r in rows])
    probs = np.array([r['probs'] for r in rows], dtype=np.float64)
    return ids, trues, preds, probs


def _check_comparable(ev_a, ev_b):
    if ev_a.get('split_sha256') != ev_b.get('split_sha256'):
        raise ValueError('两份证据的评估划分不一致（split_sha256 不同），'
                         '禁止平均或比较。')
    ids_a, trues_a, _, probs_a = _evidence_arrays(ev_a)
    ids_b, trues_b, _, probs_b = _evidence_arrays(ev_b)
    if ids_a != ids_b:
        raise ValueError('两份证据的图片ID集合不一致，禁止平均或比较。')
    if not np.array_equal(trues_a, trues_b):
        raise ValueError('同一图片ID的真实标签不一致，证据已损坏或划分混用，'
                         '禁止平均或比较。')
    if probs_a.shape != probs_b.shape:
        raise ValueError('两份证据的概率张量形状不一致，禁止平均或比较。')
    return ids_a, trues_a, probs_a, probs_b


def average_evidences(evs):
    """按图片 ID 对齐后平均概率，生成集成证据；任何不一致直接拒绝。"""
    if not evs:
        raise ValueError('没有可平均的单模型证据。')
    ids, trues, _, acc = _evidence_arrays(evs[0])
    acc = acc.copy()
    for ev in evs[1:]:
        _, _, _, probs_b = _check_comparable(evs[0], ev)
        acc += probs_b
    members = []
    for ev in evs:
        if ev.get('members'):
            members.extend(ev['members'])
        elif ev.get('checkpoint'):
            members.append({'seed': ev.get('seed'), 'path': ev['checkpoint'],
                            'sha256': ev.get('checkpoint_sha256')})
    base = evs[0]
    meta = {k: base.get(k) for k in ('eval_split', 'tta', 'class_labels',
                                     'num_classes', 'preprocessing')}
    meta.update({'model': 'ensemble', 'members': members})
    probs = acc / len(evs)
    return build_evidence(ids, trues, probs, meta)


def confusion_matrix(labels, preds, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def compare_evidences(ev_a, ev_b, benign_label=0, malignant_labels=(1, 2)):
    """按图片 ID 对齐比较错误集合，不靠混淆矩阵推断。

    返回：双方错误ID集合、交集、各自独有、预测不一致张数、
    癌判良性数量（真值属 malignant_labels 而预测为 benign_label）。
    """
    ids, trues_a, probs_a, probs_b = _check_comparable(ev_a, ev_b)
    preds_a = probs_a.argmax(axis=1)
    preds_b = probs_b.argmax(axis=1)
    errors_a = {i for i, t, p in zip(ids, trues_a, preds_a) if t != p}
    errors_b = {i for i, t, p in zip(ids, trues_a, preds_b) if t != p}
    malignant = set(malignant_labels)
    return {
        'errors_a': sorted(errors_a),
        'errors_b': sorted(errors_b),
        'common_errors': sorted(errors_a & errors_b),
        'only_in_a': sorted(errors_a - errors_b),
        'only_in_b': sorted(errors_b - errors_a),
        'n_different_predictions': int((preds_a != preds_b).sum()),
        'malignant_as_benign_a': sorted(
            i for i, t, p in zip(ids, trues_a, preds_a)
            if t in malignant and p == benign_label),
        'malignant_as_benign_b': sorted(
            i for i, t, p in zip(ids, trues_a, preds_b)
            if t in malignant and p == benign_label),
    }


def report(name, labels, probs):
    m = train.compute_metrics(labels, probs)
    print(f'{name}: acc {m["acc"]:.4f} | auc {m["auc"]:.4f} | macro_f1 {m["macro_f1"]:.4f}')
    print(f'  cm {m["cm"]}')
    return m


def main():
    ens = parse_ensemble_args()
    args = train.parse_args()
    train.validate_model_args(args)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device.startswith('cuda'):
        torch.backends.cudnn.benchmark = True
    loaders = train.get_dataloaders(args)
    loader = select_eval_loader(loaders, ens.eval_split)
    ids = loader_image_ids(loader)
    os.makedirs(ens.evidence_dir, exist_ok=True)
    preprocessing = preprocessing_config(args, ens.tta)

    plain, tta = [], []
    labels = None
    for s, d in ens.groups:
        ckpt = f'{d}/best.pt'
        model = load_seed_model(d, args, device, s)
        lab, p = train.predict_probs(model, loader, device)
        labels = lab if labels is None else labels
        meta = {'model': f'seed{s}', 'seed': s, 'checkpoint': ckpt,
                'checkpoint_sha256': file_sha256(ckpt),
                'eval_split': ens.eval_split, 'tta': False,
                'class_labels': getattr(args, 'class_labels', None),
                'num_classes': args.num_classes,
                'preprocessing': preprocessing}
        ev = build_evidence(ids, lab, p, meta)
        plain.append(ev)
        written = write_new_json(
            os.path.join(ens.evidence_dir,
                         f'evidence_{ens.eval_split}_seed{s}_plain.json'), ev)
        print(f'\n=== seed{s} [{d}] (no TTA) ===')
        report('single', lab, p)
        print(f'  逐图证据：{written}')
        if ens.tta:
            _, tp = train.predict_tta(model, loader, device)
            meta_t = dict(meta, tta=True,
                          preprocessing=preprocessing_config(args, True))
            ev_t = build_evidence(ids, lab, tp, meta_t)
            tta.append(ev_t)
            written = write_new_json(
                os.path.join(ens.evidence_dir,
                             f'evidence_{ens.eval_split}_seed{s}_tta.json'), ev_t)
            print(f'=== seed{s} [{d}] (TTA) ===')
            report('single', lab, tp)
            print(f'  逐图证据：{written}')

    n = len(ens.groups)
    print(f'\n=== {n}-seed ensemble (no TTA) ===')
    ev = average_evidences(plain)
    rows = ev['rows']
    lab_arr = np.array([r['true'] for r in rows])
    probs = np.array([r['probs'] for r in rows])
    report('ensemble', lab_arr, probs)
    written = write_new_json(
        os.path.join(ens.evidence_dir,
                     f'evidence_{ens.eval_split}_ensemble_plain.json'), ev)
    print(f'  逐图证据：{written}')
    if ens.tta:
        print(f'=== {n}-seed ensemble + TTA ===')
        ev = average_evidences(tta)
        probs = np.array([r['probs'] for r in ev['rows']])
        report('ensemble + TTA', lab_arr, probs)
        written = write_new_json(
            os.path.join(ens.evidence_dir,
                         f'evidence_{ens.eval_split}_ensemble_tta.json'), ev)
        print(f'  逐图证据：{written}')


if __name__ == '__main__':
    main()

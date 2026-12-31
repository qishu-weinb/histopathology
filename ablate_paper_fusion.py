"""Paper-inspired BACH comparison. Default: prepare only, no training/inference.

--run / --final-test require the repository's prior user commit decision.
"""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score

from ablate_bach_whole import (RECIPE as BASELINE_RECIPE, completed_result,
                              final_test_result, launch_job)
from experiment_io import exclusive_lock, file_sha256, write_new_json
from model_factory import build_model, model_metadata
from train import training_code_hashes

VARIANTS = ('fusion', 'paper_avg', 'paper_aag')
SEEDS = (0, 1, 2)
RECIPE = dict(BASELINE_RECIPE, fusion_dim=256, dropout=0.3)


def code_hashes(root):
    names = ('model.py', 'paper_model.py', 'model_factory.py', 'train.py',
             'bach_patient_split.py', 'experiment_io.py', 'ablate_bach_whole.py',
             'ablate_paper_fusion.py', 'ablate_paper_fusion.ps1')
    return {name: file_sha256(Path(root) / name) for name in names}


@lru_cache(maxsize=2)
def expected_identity(variant):
    # Metadata only: no forward pass, dataset, downloads, or global RNG changes.
    with torch.random.fork_rng(devices=[]):
        return model_metadata(build_model(num_classes=4, model_variant=variant,
                                          pretrained=False, fusion_dim=256, dropout=0.3))


def build_jobs(root, output_root):
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    jobs = []
    for variant in VARIANTS[1:]:
        for seed in SEEDS:
            folder = output_root / variant / f'seed{seed}'
            args = ['--data-layout', 'bach-whole', '--data-dir', str(root / 'ICIAR2018_BACH_Challenge'),
                    '--patient-map', str(root / 'data_metadata/bach_microscopy_patients.json'),
                    '--unknown-patient-policy', 'singleton', '--val-ratio', '0.2', '--test-ratio', '0.2',
                    '--split-seed', '0', '--seed', str(seed), '--split-reference',
                    str(root / 'checkpoints_bach_whole_256_patient602020/split.json'),
                    '--model-variant', variant, '--validation-only', '--no-pretrained',
                    '--device', 'cuda', '--workers', '2', '--amp', '--no-tta', '--resume', 'auto',
                    '--log-every', '10', '--run-lock', str(output_root / '.experiment.lock'),
                    '--ckpt-dir', str(folder), '--log-file', str(folder / 'train.log'),
                    '--metrics-file', str(folder / 'metrics.csv'), '--pred-file', str(folder / 'val.csv'),
                    '--test-pred-file', str(folder / 'test.csv')]
            for key, value in RECIPE.items():
                args.extend(['--' + key.replace('_', '-'), str(value)])
            jobs.append({'variant': variant, 'seed': seed, 'run_dir': str(folder), 'train_args': args})
    return jobs


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def latest(folder, pattern):
    paths = sorted(Path(folder).glob(pattern), key=lambda p: (p.stat().st_mtime_ns, p.name))
    if not paths:
        raise ValueError(f'缺少结果文件：{folder}/{pattern}')
    return paths[-1]


def audit_predictions(path, items, metrics):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = [name for name in (reader.fieldnames or []) if name.startswith('p_')]
        rows = list(reader)
    if len(columns) != 4 or len(rows) != len(items):
        raise ValueError(f'预测维度或行数不匹配：{path}')
    expected = {item['source_id']: item['label'] for item in items}
    actual = [row['pid'] for row in rows]
    if (len(expected) != len(items) or len(set(actual)) != len(actual)
            or set(actual) != set(expected)):
        raise ValueError(f'预测原图ID不匹配：{path}')
    labels = np.array([int(row['true']) for row in rows])
    probs = np.array([[float(row[column]) for column in columns] for row in rows])
    if (not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=1), 1., atol=5e-6, rtol=0)
            or any(expected[row['pid']] != int(row['true']) for row in rows)):
        raise ValueError(f'预测标签或概率无效：{path}')
    predictions = probs.argmax(axis=1)
    if any(int(row['pred']) != pred for row, pred in zip(rows, predictions)):
        raise ValueError(f'预测类别与概率不匹配：{path}')
    recomputed = {
        'acc': float(accuracy_score(labels, predictions)),
        'auc': float(np.mean([roc_auc_score(labels == c, probs[:, c]) for c in range(4)])),
        'macro_f1': float(f1_score(labels, predictions, average='macro', labels=range(4), zero_division=0)),
        'cm': confusion_matrix(labels, predictions, labels=range(4)).tolist(),
        'recall': recall_score(labels, predictions, labels=range(4), average=None, zero_division=0).tolist(),
    }
    for key in ('acc', 'auc', 'macro_f1'):
        if not np.isfinite(metrics[key]) or abs(recomputed[key] - metrics[key]) > (0.0005 if key == 'auc' else 5e-6):
            raise ValueError(f'预测CSV与汇总指标不一致：{key}，{path}')
    if 'cm' in metrics and recomputed['cm'] != metrics['cm']:
        raise ValueError(f'混淆矩阵不一致：{path}')
    return recomputed


def check_epochs(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        epochs = [int(row['epoch']) for row in csv.DictReader(stream)]
    # A crash between CSV append and last.pt publication may repeat an epoch.
    if set(epochs) != set(range(50)) or epochs[-1] != 49:
        raise ValueError(f'训练轮次不完整：{path}')
    return len(epochs)


def check_checkpoint(path, variant, seed, reference, recipe, pretrained):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    args = payload['args']
    if (args.get('model_variant', 'fusion') != variant or args.get('seed') != seed
            or args.get('bach_split') != reference or args.get('pretrained') is not pretrained
            or args.get('amp') is not True or any(args.get(k) != v for k, v in recipe.items())):
        raise ValueError(f'checkpoint配方/模型/种子/数据身份不一致：{path}')
    if variant != 'fusion':
        if (any(args.get(k) != v for k, v in expected_identity(variant).items())
                or args.get('code_sha256') != training_code_hashes()):
            raise ValueError(f'checkpoint论文结构或代码身份不一致：{path}')
    return payload


def load_reused_fusion(root, reference, reference_hash):
    root, results = Path(root), []
    for seed in SEEDS:
        folder = (root / 'checkpoints_bach_whole_256_patient602020' if seed == 0 else
                  root / 'checkpoints_bach_ablation_20261022/fusion' / f'seed{seed}')
        summary_path = folder / 'summary.json' if seed == 0 else latest(folder, 'validation_summary*.json')
        summary = read_json(summary_path)
        best = check_checkpoint(folder / 'best.pt', 'fusion', seed, reference, BASELINE_RECIPE, True)
        last = check_checkpoint(folder / 'last.pt', 'fusion', seed, reference, BASELINE_RECIPE, True)
        if last['epoch'] != 49 or best['epoch'] != summary['selected_epoch']:
            raise ValueError(f'历史基线轮次不匹配：{folder}')
        if seed and (summary['training_seed'] != seed or summary['model_variant'] != 'fusion'
                     or summary['split_sha256'] != reference_hash or summary['test_evaluated'] is not False
                     or summary['epochs_completed'] != 50
                     or summary['checkpoint_sha256'] != file_sha256(folder / 'best.pt')):
            raise ValueError(f'历史基线摘要不匹配：{summary_path}')
        predictions = (root / 'predictions_bach_whole_256_patient602020_val.csv' if seed == 0
                       else Path(summary['predictions']))
        metrics_path = root / 'metrics_bach_whole_256_patient602020.csv' if seed == 0 else folder / 'metrics.csv'
        check_epochs(metrics_path)
        audited = audit_predictions(predictions, reference['val'], summary['validation'])
        provenance = {'best_sha256': file_sha256(folder / 'best.pt'),
                      'last_sha256': file_sha256(folder / 'last.pt'),
                      'summary_sha256': file_sha256(summary_path),
                      'metrics_sha256': file_sha256(metrics_path),
                      'predictions_sha256': file_sha256(predictions)}
        results.append({'variant': 'fusion', 'seed': seed, 'selected_epoch': best['epoch'],
                        'validation': summary['validation'], 'audit': audited,
                        'reused_from': str(folder), 'provenance': provenance})
    return results


def summarize_results(results):
    indexed = {}
    for row in results:
        key = (row['variant'], row['seed'])
        if key in indexed or key[0] not in VARIANTS or key[1] not in SEEDS:
            raise ValueError(f'重复或未知实验：{key}')
        if any(not np.isfinite(row['validation'][m]) or not 0 <= row['validation'][m] <= 1
               for m in ('acc', 'auc', 'macro_f1')):
            raise ValueError(f'实验指标无效：{key}')
        indexed[key] = row
    missing = [{'variant': v, 'seed': s} for v in VARIANTS for s in SEEDS if (v, s) not in indexed]
    table = {}
    for variant in VARIANTS:
        if any((variant, s) not in indexed for s in SEEDS):
            continue
        table[variant] = {}
        for metric in ('acc', 'auc', 'macro_f1'):
            values = [indexed[variant, s]['validation'][metric] for s in SEEDS]
            table[variant][metric] = {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values),
                                      'by_seed': dict(zip(map(str, SEEDS), values))}
    selected = (max(VARIANTS, key=lambda v: (table[v]['auc']['mean'], table[v]['macro_f1']['mean'],
                                             -VARIANTS.index(v))) if not missing else None)
    paired = [{'seed': s, **{m: indexed['paper_aag', s]['validation'][m]
                              - indexed['paper_avg', s]['validation'][m]
                             for m in ('acc', 'auc', 'macro_f1')}}
              for s in SEEDS if ('paper_aag', s) in indexed and ('paper_avg', s) in indexed]
    return {'validation': table, 'missing': missing, 'selected_variant': selected,
            'selection_metric': 'mean validation macro OvR AUC; tie macro F1; tie fixed order',
            'final_test_seed': 0, 'aag_minus_avg_paired': paired,
            'limitations': 'Old fusion is pretrained, new branches random: whole-system comparison. '
                           'Unknown patient independence unverified; 400 images used before. '
                           'Three training seeds are not three independent datasets.'}


def validated_completed(job, reference, reference_hash):
    result = completed_result(job, reference_hash)
    if result is None:
        return None
    folder = Path(job['run_dir'])
    best = check_checkpoint(folder / 'best.pt', job['variant'], job['seed'], reference, RECIPE, False)
    last = check_checkpoint(folder / 'last.pt', job['variant'], job['seed'], reference, RECIPE, False)
    if last['epoch'] != 49 or best['epoch'] != result['selected_epoch']:
        raise ValueError(f'已完成组的轮次不一致：{folder}')
    summary = read_json(result['summary'])
    if any(summary.get(k) != v for k, v in expected_identity(job['variant']).items()):
        raise ValueError(f'验证摘要的结构身份不一致：{folder}')
    check_epochs(folder / 'metrics.csv')
    result['audit'] = audit_predictions(summary['predictions'], reference['val'], result['validation'])
    result['resources'] = {k: summary.get(k) for k in (
        'trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes')}
    return result


def freeze_json(path, payload):
    payload = json.loads(json.dumps(payload, allow_nan=False))
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f'冻结计划/代码/选择不一致；使用新实验目录，禁止覆盖：{path}')
    else:
        write_new_json(path, payload)


def finalize(output, root, jobs, results, report, reference, reference_hash):
    if report['missing']:
        raise ValueError('全部9组比较完成前禁止最终测试。')
    variant = report['selected_variant']
    selected = next(r for r in results if r['variant'] == variant and r['seed'] == 0)
    folder = Path(selected['reused_from']) if variant == 'fusion' else Path(
        next(j for j in jobs if j['variant'] == variant and j['seed'] == 0)['run_dir'])
    selection = {'variant': variant, 'seed': 0, 'selected_epoch': selected['selected_epoch'],
                 'checkpoint_sha256': file_sha256(folder / 'best.pt'), 'split_sha256': reference_hash,
                 'identity': {'model_variant': 'fusion'} if variant == 'fusion' else expected_identity(variant),
                 'validation': report['validation']}
    freeze_json(output / 'selection.json', selection)
    if variant == 'fusion':
        summary_path = folder / 'summary.json'
        summary = read_json(summary_path)
        audit = audit_predictions(root / 'predictions_bach_whole_256_patient602020_test.csv',
                                  reference['test'], summary['test'])
        final = {'variant': variant, 'seed': 0, 'summary': str(summary_path), 'metrics': summary['test'],
                 'reused': True, 'audit': audit}
    else:
        job = next(j for j in jobs if j['variant'] == variant and j['seed'] == 0)
        final = final_test_result(job, reference_hash, selected['selected_epoch'])
        if final is None:
            launch_job(root, job, final_test=True)
            final = final_test_result(job, reference_hash, selected['selected_epoch'])
        if final is None:
            raise RuntimeError('最终测试未产生完整摘要，请保留日志。')
        summary = read_json(final['summary'])
        if (any(summary.get(k) != v for k, v in expected_identity(variant).items())
                or summary.get('code_sha256') != training_code_hashes()):
            raise ValueError('最终测试摘要的论文结构或代码身份不一致。')
        # Locate the per-attempt CSV via metadata, never guess the newest prediction.
        predictions = Path(summary['test_predictions'])
        final['audit'] = audit_predictions(predictions, reference['test'], final['metrics'])
    if file_sha256(folder / 'best.pt') != selection['checkpoint_sha256']:
        raise ValueError('最终评估期间模型身份改变。')
    report['final_test'] = final


def run_batch(args, root, output):
    root, output = Path(root), Path(output)
    reference_path = root / 'checkpoints_bach_whole_256_patient602020/split.json'
    reference, reference_hash = read_json(reference_path), file_sha256(reference_path)
    jobs = build_jobs(root, output)
    results = load_reused_fusion(root, reference, reference_hash)
    plan = {'recipe': RECIPE, 'seeds': SEEDS, 'variants': VARIANTS, 'jobs': jobs,
            'identities': {v: expected_identity(v) for v in VARIANTS[1:]},
            'reference_split_sha256': reference_hash, 'code_sha256': code_hashes(root),
            'baseline_provenance': {str(r['seed']): r['provenance'] for r in results},
            'selection': 'Mean val AUC; tie mean macro F1; tie fusion/paper_avg/paper_aag; seed0 only.'}
    freeze_json(output / 'plan.json', plan)
    for job in jobs:
        result = validated_completed(job, reference, reference_hash)
        if result is None and args.run:
            for name in ('last.pt', 'best.pt'):
                path = Path(job['run_dir']) / name
                if path.exists():
                    check_checkpoint(path, job['variant'], job['seed'], reference, RECIPE, False)
            print(f'Start/resume {job["variant"]}/seed{job["seed"]}', flush=True)
            launch_job(root, job)
            result = validated_completed(job, reference, reference_hash)
            if result is None:
                raise RuntimeError('训练退出但缺少完整验证摘要。')
        if result is not None:
            results.append(result)
    report = summarize_results(results)
    report['runs'] = results
    print(f'Prepared 6 new runs, 3 verified reused baselines: {output / "plan.json"}', flush=True)
    if args.final_test:
        finalize(output, root, jobs, results, report, reference, reference_hash)
    report_path = write_new_json(output / 'paper_fusion_report.json', report)
    print(f'Report: {report_path}; selected={report["selected_variant"]}; missing={len(report["missing"])}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_paper_fusion_20261022')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--final-test', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / '.batch.lock'):
        with exclusive_lock(output / '.experiment.lock'):
            pass
        run_batch(args, root, output)


if __name__ == '__main__':
    main()

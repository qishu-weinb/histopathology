"""BACH fixed-split ablation. Default: prepare only. --run starts experiments.

Before --run or --final-test, obtain the repository-required commit decision.
All variants use the same 010 split. Selection uses validation only; final test
uses seed 0 of the selected variant, never the best-scoring seed.
"""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from experiment_io import exclusive_lock, file_sha256, write_new_json


VARIANTS = ('cnn', 'vit', 'fusion', 'gated')
SEEDS = (0, 1, 2)
RECIPE = {
    'num_classes': 4, 'input_size': 256, 'epochs': 50, 'batch_size': 16,
    'lr': 1e-4, 'weight_decay': 1e-4, 'min_lr': 1e-5, 'vit_lr_scale': 1.0,
    'warmup_epochs': 0, 'label_smoothing': 0.0, 'mixup': 0.0, 'cutmix': 0.0,
    'ema_decay': 0.0, 'class_weights': 'none', 'fusion_dim': 512,
    'dropout': 0.5, 'se_ratio': 32, 'vit_variant': 'mobilevit_xxs',
}


def build_jobs(root, output_root, variants=VARIANTS, seeds=SEEDS):
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    if not variants or len(set(variants)) != len(variants) or set(variants) - set(VARIANTS):
        raise ValueError('Variants must be nonempty, unique and supported.')
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError('Training seeds must be nonempty, unique and nonnegative.')
    reference = root / 'checkpoints_bach_whole_256_patient602020/split.json'
    jobs = []
    for variant in variants:
        for seed in seeds:
            run_dir = output_root / variant / f'seed{seed}'
            args = ['--data-layout', 'bach-whole', '--data-dir',
                    str(root / 'ICIAR2018_BACH_Challenge'), '--patient-map',
                    str(root / 'data_metadata/bach_microscopy_patients.json'),
                    '--unknown-patient-policy', 'singleton', '--val-ratio', '0.2',
                    '--test-ratio', '0.2', '--split-seed', '0', '--seed', str(seed),
                    '--split-reference', str(reference), '--model-variant', variant,
                    '--validation-only', '--device', 'cuda', '--workers', '2',
                    '--run-lock', str(output_root / '.experiment.lock'),
                    '--amp', '--no-tta', '--resume', 'auto', '--log-every', '10',
                    '--ckpt-dir', str(run_dir), '--log-file', str(run_dir / 'train.log'),
                    '--metrics-file', str(run_dir / 'metrics.csv'),
                    '--pred-file', str(run_dir / 'val.csv'),
                    '--test-pred-file', str(run_dir / 'test.csv')]
            for key, value in RECIPE.items():
                args.extend(['--' + key.replace('_', '-'), str(value)])
            job = {'variant': variant, 'seed': seed, 'run_dir': str(run_dir),
                   'train_args': args}
            if variant == 'fusion' and seed == 0:
                job['reuse_from'] = str(root / 'checkpoints_bach_whole_256_patient602020')
            jobs.append(job)
    return jobs


def summarize_results(results, variants=VARIANTS, seeds=SEEDS):
    indexed = {}
    for result in results:
        key = (result['variant'], result['seed'])
        if key in indexed:
            raise ValueError(f'Duplicate result: {key}')
        indexed[key] = result
    table, missing = {}, []
    for variant in variants:
        rows = []
        for seed in seeds:
            if (variant, seed) not in indexed:
                missing.append({'variant': variant, 'seed': seed})
            else:
                rows.append(indexed[(variant, seed)])
        if len(rows) != len(seeds):
            continue
        table[variant] = {}
        for metric in ('auc', 'acc', 'macro_f1'):
            values = [float(row['validation'][metric]) for row in rows]
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                raise ValueError(f'Invalid validation {metric}: {variant}')
            table[variant][metric] = {
                'mean': statistics.mean(values),
                'sample_std': statistics.stdev(values) if len(values) > 1 else 0.0,
                'by_seed': dict(zip(map(str, seeds), values)),
            }
    selected = None
    if not missing:
        # Predeclared tie break: mean validation AUC, then mean macro F1,
        # then the fixed variant order. Test scores are never accessed.
        selected = max(variants, key=lambda v: (table[v]['auc']['mean'],
                                               table[v]['macro_f1']['mean'],
                                               -VARIANTS.index(v)))
    differences = []
    for seed in seeds:
        if ('fusion', seed) in indexed and ('gated', seed) in indexed:
            baseline = indexed[('fusion', seed)]['validation']
            gated = indexed[('gated', seed)]['validation']
            differences.append({'seed': seed, **{
                key: gated[key] - baseline[key] for key in ('auc', 'acc', 'macro_f1')}})
    return {'selection_metric': 'mean best-checkpoint validation macro OvR AUC',
            'selected_variant': selected, 'final_test_seed': 0,
            'validation': table, 'missing': missing,
            'gated_minus_fusion_paired': differences,
            'limitations': 'Three training seeds are not three independent datasets. '
            'Unknown patient independence is unverified; 400 images were used before.'}


def validate_reused_baseline(job, reference):
    """Reuse completed 010 only after checking its saved recipe and split."""
    import torch
    folder = Path(job['reuse_from'])
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    checkpoints = [torch.load(folder / name, map_location='cpu', weights_only=False)
                   for name in ('best.pt', 'last.pt')]
    for checkpoint in checkpoints:
        args = checkpoint['args']
        if any(args.get(key) != value for key, value in RECIPE.items()):
            raise ValueError('Existing 010 recipe differs; do not reuse or overwrite it.')
        if (args.get('seed') != 0 or args.get('model_variant', 'fusion') != 'fusion'
                or args.get('bach_split') != reference or args.get('pretrained') is not True
                or args.get('amp') is not True):
            raise ValueError('Existing 010 seed/variant/split/initialization differs.')
    if checkpoints[1]['epoch'] != 49 or checkpoints[0]['epoch'] != summary['selected_epoch']:
        raise ValueError('Existing baseline is incomplete or its selected epoch differs.')
    return {'variant': 'fusion', 'seed': 0, 'validation': summary['validation'],
            'selected_epoch': summary['selected_epoch'], 'reused_from': str(folder)}


def completed_result(job, reference_hash):
    folder = Path(job['run_dir'])
    paths = sorted(folder.glob('validation_summary*.json'), key=lambda path: path.stat().st_mtime_ns)
    if not paths:
        return None
    summary = json.loads(paths[-1].read_text(encoding='utf-8'))
    if (summary['model_variant'] != job['variant'] or summary['training_seed'] != job['seed']
            or summary['split_sha256'] != reference_hash or summary['test_evaluated'] is not False
            or summary['epochs_completed'] != 50):
        raise ValueError(f'Completed result does not match frozen plan: {folder}')
    if not (folder / 'best.pt').is_file() or not (folder / 'last.pt').is_file():
        raise ValueError(f'Completed result is missing model checkpoints: {folder}')
    if summary['checkpoint_sha256'] != file_sha256(folder / 'best.pt'):
        raise ValueError(f'Best checkpoint changed after validation: {folder}')
    return {'variant': job['variant'], 'seed': job['seed'],
            'validation': summary['validation'], 'selected_epoch': summary['selected_epoch'],
            'summary': str(paths[-1])}


def final_test_result(job, reference_hash, selected_epoch):
    folder = Path(job['run_dir'])
    paths = sorted(folder.glob('summary*.json'), key=lambda path: path.stat().st_mtime_ns)
    if not paths:
        return None
    summary = json.loads(paths[-1].read_text(encoding='utf-8'))
    if (summary.get('model_variant') != job['variant'] or summary.get('training_seed') != job['seed']
            or summary.get('split_sha256') != reference_hash
            or summary.get('selected_epoch') != selected_epoch or summary.get('test_count') != 80
            or summary.get('checkpoint_sha256') != file_sha256(folder / 'best.pt')):
        raise ValueError(f'Final test identity differs from the frozen selection: {folder}')
    return {'variant': job['variant'], 'seed': job['seed'],
            'summary': str(paths[-1]), 'metrics': summary['test']}


def launch_job(root, job, final_test=False):
    folder = Path(job['run_dir'])
    folder.mkdir(parents=True, exist_ok=True)
    stage = 'final_test' if final_test else 'train'
    attempt = 1
    while (folder / f'{stage}_attempt{attempt:02d}.json').exists():
        attempt += 1
    prefix = folder / f'{stage}_attempt{attempt:02d}'
    args = list(job['train_args'])
    if final_test:
        args.remove('--validation-only')
        args.append('--evaluate-only')
    for flag, name in [('--pred-file', 'val'), ('--test-pred-file', 'test')]:
        args[args.index(flag) + 1] = str(folder / f'{stage}_{name}_attempt{attempt:02d}.csv')
    info = {'started_at': datetime.now().astimezone().isoformat(),
            'variant': job['variant'], 'seed': job['seed'], 'stage': stage,
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'command': [sys.executable, '-u', str(root / 'train.py'), *args]}
    write_new_json(prefix.with_suffix('.json'), info)
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    with prefix.with_suffix('.stdout.log').open('x', encoding='utf-8') as out, \
            prefix.with_suffix('.stderr.log').open('x', encoding='utf-8') as err:
        result = subprocess.run(info['command'], cwd=root, env=env, stdout=out, stderr=err,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    write_new_json(folder / f'{stage}_attempt{attempt:02d}_finished.json', {
        'finished_at': datetime.now().astimezone().isoformat(), 'exit_code': result.returncode})
    if result.returncode:
        raise RuntimeError(f'{job["variant"]}/seed{job["seed"]} failed; keep logs: {prefix}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_ablation_20261022')
    parser.add_argument('--run', action='store_true', help='Start/resume the frozen batch after commit decision')
    parser.add_argument('--final-test', action='store_true', help='After all runs, test selected variant/seed0 once')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / '.batch.lock'):
        # A surviving hidden training child still owns this lock after its
        # coordinator is forcibly killed. Never launch another GPU experiment.
        with exclusive_lock(output / '.experiment.lock'):
            pass
        run_batch(args, root, output)


def run_batch(args, root, output):
    reference_path = root / 'checkpoints_bach_whole_256_patient602020/split.json'
    reference_bytes = reference_path.read_bytes()
    reference = json.loads(reference_bytes)
    reference_hash = hashlib.sha256(reference_bytes).hexdigest()
    jobs = build_jobs(root, output)
    code_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                   for name in ('model.py', 'train.py', 'bach_patient_split.py',
                                'ablate_bach_whole.py', 'experiment_io.py')}
    plan = {'recipe': RECIPE, 'variants': VARIANTS, 'seeds': SEEDS,
            'reference_split_sha256': reference_hash, 'code_sha256': code_hashes,
            'jobs': jobs, 'selection': 'Mean validation AUC; tie mean macro F1; tie fixed variant order.',
            'final_test': 'Selected variant, seed 0; never select a seed by its score.'}
    # JSON round trip normalizes tuples before an exact resume comparison.
    plan = json.loads(json.dumps(plan))
    plan_path = output / 'plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('Frozen plan/code differs. Use a new experiment directory; never overwrite logs.')
    else:
        write_new_json(plan_path, plan)
    baseline = validate_reused_baseline(next(job for job in jobs if job.get('reuse_from')), reference)
    print(f'Frozen plan: {plan_path}; 12 comparisons, 11 new runs, reuse completed fusion/seed0.', flush=True)
    results = [baseline]
    for job in jobs:
        if job.get('reuse_from'):
            continue
        result = completed_result(job, reference_hash)
        if result is None and args.run:
            print(f'Start/resume {job["variant"]}/seed{job["seed"]}', flush=True)
            launch_job(root, job)
            result = completed_result(job, reference_hash)
            if result is None:
                raise RuntimeError('Training exited without a completed validation summary.')
        if result is not None:
            results.append(result)
    report = summarize_results(results)
    report['runs'] = results
    report_path = write_new_json(output / 'ablation_report.json', report)
    print(f'Validation report: {report_path}; selected={report["selected_variant"]}', flush=True)
    if args.final_test:
        if report['missing']:
            raise ValueError('Final test forbidden until all predeclared runs are complete.')
        selected = next(job for job in jobs if job['variant'] == report['selected_variant'] and job['seed'] == 0)
        selected_result = next(result for result in results if result['variant'] == selected['variant']
                               and result['seed'] == 0)
        final_folder = Path(selected.get('reuse_from', selected['run_dir']))
        selection = {'variant': selected['variant'], 'seed': 0,
                     'checkpoint_sha256': file_sha256(final_folder / 'best.pt'),
                     'split_sha256': reference_hash, 'validation': report['validation']}
        selection_path = output / 'selection.json'
        if selection_path.exists():
            if json.loads(selection_path.read_text(encoding='utf-8')) != selection:
                raise ValueError('Final selection is already frozen; do not change it after testing.')
        else:
            write_new_json(selection_path, selection)
        if selected.get('reuse_from'):
            print('Selected baseline already has final test results in experiment 010; no repeated testing.')
            summary_path = final_folder / 'summary.json'
            report['final_test'] = {'variant': 'fusion', 'seed': 0, 'summary': str(summary_path),
                                    'metrics': json.loads(summary_path.read_text(encoding='utf-8'))['test']}
        else:
            final = final_test_result(selected, reference_hash, selected_result['selected_epoch'])
            if final is None:
                launch_job(root, selected, final_test=True)
                final = final_test_result(selected, reference_hash, selected_result['selected_epoch'])
                if final is None:
                    raise RuntimeError('Final test exited without a completed summary.')
            else:
                print('Selected run has a verified final test summary; no repeated testing.')
            report['final_test'] = final
        print(f'Final report: {write_new_json(output / "ablation_report.json", report)}', flush=True)


if __name__ == '__main__':
    main()

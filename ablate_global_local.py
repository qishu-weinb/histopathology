"""Prepare only by default; --run requires the new batch's commit decision.

Reuse audited 384 global-only artifacts; train three shared global/local models.
"""
import argparse
import hashlib
from pathlib import Path
import statistics
import subprocess

import torch

from ablate_bach_whole import RECIPE, SEEDS, completed_result, launch_job
from ablate_fusion_initialization import expected_identity
from ablate_fusion_resolution import build_jobs as resolution_jobs, latest, read
from ablate_paper_fusion import audit_predictions, check_epochs, freeze_json
from experiment_io import exclusive_lock, file_sha256, write_new_json
from split_identity import partition_sha256
from train import training_code_hashes

VARIANT = 'fusion_se_global_local'
BASELINE = 'fusion_se_identity'
RECIPE_384 = dict(RECIPE, input_size=384)
POLICY = ('Only consider global/local for next-stage validation if mean benign recall and benign F1 improve, '
          'mean macro F1 and AUC do not drop, mean recall of each cancer class does not drop, '
          'and no seed adds cancer-to-benign errors; otherwise retain global-only. No default promotion or test.')


def build_jobs(root, output):
    jobs = resolution_jobs(root, output)
    for job in jobs:
        old = Path(job['run_dir'])
        folder = Path(output).resolve()/'global_local'/f"seed{job['seed']}"
        argv = job['train_args']
        argv[argv.index('--model-variant')+1] = VARIANT
        for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
            i = argv.index(flag)+1
            argv[i] = str(folder/Path(argv[i]).relative_to(old))
        argv.extend(['--resize-mode', 'stretch'])
        job.update(variant=VARIANT, run_dir=str(folder))
    return jobs


def validate_result(folder, variant, seed, manifest, hashes, ref_hash):
    folder = Path(folder)
    summary_path = latest(folder, 'validation_summary*.json')
    if summary_path is None:
        return None
    if read(folder/'split.json') != manifest:
        raise ValueError('Frozen full split changed.')
    result = completed_result({'variant': variant, 'seed': seed, 'run_dir': str(folder)}, file_sha256(folder/'split.json'))
    identity = expected_identity(variant)
    for name in ('best.pt', 'last.pt'):
        checkpoint = torch.load(folder/name, map_location='cpu', weights_only=False)
        options = checkpoint['args']
        if (any(options.get(k) != v for k, v in identity.items())
                or any(options.get(k) != v for k, v in RECIPE_384.items())
                or options.get('code_sha256') != hashes or options.get('bach_split') != manifest
                or options.get('seed') != seed or options.get('resize_mode', 'stretch') != 'stretch'
                or options.get('pretrained') is not True or options.get('amp') is not True
                or options.get('tta') is not False or options.get('data_layout') != 'bach-whole'
                or options.get('input_size') != 384
                or options.get('partition_sha256') != partition_sha256(manifest)
                or options.get('partition_reference_sha256') != ref_hash):
            raise ValueError(f'Checkpoint configuration/source mismatch: {folder/name}')
        transfer = options.get('pretrained_report') or {}
        if transfer.get('conv1_bias_loaded') is not True or transfer.get('fire_convolutions_loaded') != 24:
            raise ValueError('Corrected pretrained identity is missing.')
        if checkpoint['epoch'] != (result['selected_epoch'] if name == 'best.pt' else 49):
            raise ValueError('Incomplete or inconsistent selected epoch.')
        if name == 'last.pt' and not all(checkpoint.get(k) for k in ('optimizer', 'scheduler', 'scaler')):
            raise ValueError('Full automatic-resume state is missing.')
    summary = read(summary_path)
    if any(summary.get(k) != v for k, v in identity.items()) or summary.get('code_sha256') != hashes:
        raise ValueError('Validation summary model/source mismatch.')
    if variant == VARIANT and summary.get('preprocessing', {}).get('views') != 'global_then_TL_TR_BL_BR':
        raise ValueError('Global/local view metadata is missing.')
    check_epochs(folder/'metrics.csv')
    result['audit'] = audit_predictions(summary['predictions'], manifest['val'], result['validation'])
    result['provenance'] = {name: file_sha256(folder/name) for name in ('best.pt', 'last.pt', 'split.json', 'metrics.csv')}
    result['provenance'].update(summary=file_sha256(summary_path), predictions=file_sha256(summary['predictions']))
    result['resources'] = {k: summary.get(k) for k in ('trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes')}
    return result


def load_baseline(root):
    history = Path(root)/'checkpoints_bach_fusion_aspect_20261024'
    audit = read(history/'result_audit.json')
    report = read(audit['report'])
    if audit['status'] != 'passed' or file_sha256(audit['report']) != audit['report_sha256'] or report['missing']:
        raise ValueError('Historical artifact audit/report changed.')
    old_plan = read(Path(root)/'checkpoints_bach_fusion_resolution_20261023/plan.json')
    hashes = old_plan['training_code_sha256']
    for name, digest in hashes.items():
        blob = subprocess.check_output(['git', 'show', f'ab7502b:{name}'], cwd=root)
        lf = blob.replace(b'\r\n', b'\n')
        if digest not in {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest()}:
            raise ValueError('Historical source differs from original training commit.')
    # The model implementation itself remains byte-identical. Factory routing now
    # adds the new class; paired CPU tests verify old parameters/outputs unchanged.
    for name in ('model.py', 'paper_model.py', 'bach_patient_split.py', 'split_identity.py'):
        if file_sha256(Path(root)/name) != hashes[name]:
            raise ValueError('Historical model or patient grouping changed.')
    manifest = read(history/'plan.json')['manifest']
    ref_hash = file_sha256(Path(root)/'checkpoints_bach_whole_256_patient602020/split.json')
    results = []
    for seed in SEEDS:
        previous = next(r for r in report['runs'] if r['resize_mode'] == 'stretch' and r['seed'] == seed)
        folder = Path(previous['summary']).parent
        result = validate_result(folder, BASELINE, seed, manifest, hashes, ref_hash)
        if result is None or result['provenance'] != previous['provenance']:
            raise ValueError('Historical 384 global-only artifacts changed or are incomplete.')
        results.append(result)
    return results, manifest


def class_metrics(row):
    cm = row['audit']['cm']
    tp = cm[0][0]
    actual = sum(cm[0])
    predicted = sum(r[0] for r in cm)
    return {'benign_recall': tp/actual, 'benign_precision': tp/predicted if predicted else 0.,
            'benign_f1': 2*tp/(actual+predicted), 'insitu_recall': row['audit']['recall'][1],
            'invasive_recall': row['audit']['recall'][2], 'cancer_to_benign': cm[1][0]+cm[2][0]}


def summarize(rows):
    indexed = {(r['variant'], r['seed']): r for r in rows}
    if len(indexed) != len(rows) or any(v not in (BASELINE, VARIANT) or s not in SEEDS for v, s in indexed):
        raise ValueError('Duplicate/unsupported results.')
    missing = [(v, s) for v in (BASELINE, VARIANT) for s in SEEDS if (v, s) not in indexed]
    table = {}
    for variant in (BASELINE, VARIANT):
        group = [indexed[variant, s] for s in SEEDS if (variant, s) in indexed]
        if len(group) != 3:
            continue
        metrics = [dict(r['validation'], **class_metrics(r)) for r in group]
        table[variant] = {k: {'mean': statistics.mean(m[k] for m in metrics),
                             'sample_std': statistics.stdev(m[k] for m in metrics)}
                          for k in ('auc', 'acc', 'macro_f1', *class_metrics(group[0]))}
    checks, selected = {}, None
    if not missing:
        low, high = table[BASELINE], table[VARIANT]
        checks = {k: high[k]['mean'] > low[k]['mean'] for k in ('benign_f1', 'benign_recall')}
        checks.update({f'{k}_not_lower': high[k]['mean'] >= low[k]['mean']-1e-12
                       for k in ('auc', 'macro_f1', 'insitu_recall', 'invasive_recall')})
        checks['no_seed_adds_cancer_to_benign'] = all(
            class_metrics(indexed[VARIANT, s])['cancer_to_benign'] <=
            class_metrics(indexed[BASELINE, s])['cancer_to_benign'] for s in SEEDS)
        selected = VARIANT if all(checks.values()) else BASELINE
    return {'validation': table, 'missing': missing, 'selected_for_next_stage': selected,
            'criteria': checks, 'policy': POLICY, 'test_evaluated': False,
            'limitations': 'Repeated internal validation; unknown patient independence unverified. '
            'Views change training BN statistics and computation, not just image detail. Three seeds are not independent splits.'}


def code_hashes(root):
    names = set(training_code_hashes()) | {'ablate_global_local.py', 'ablate_global_local.ps1',
            'ablate_fusion_resolution.py', 'ablate_fusion_initialization.py', 'ablate_bach_whole.py', 'ablate_paper_fusion.py'}
    return {name: file_sha256(Path(root)/name) for name in sorted(names)}


def run_batch(args, root, output):
    baseline, manifest = load_baseline(root)
    jobs = build_jobs(root, output)
    plan = {'jobs': jobs, 'manifest': manifest, 'recipe': RECIPE_384, 'policy': POLICY,
            'identity': expected_identity(VARIANT), 'baseline_provenance': [r['provenance'] for r in baseline],
            'training_code_sha256': training_code_hashes(), 'code_sha256': code_hashes(root)}
    freeze_json(output/'plan.json', plan)
    rows = list(baseline)
    ref_hash = file_sha256(Path(root)/'checkpoints_bach_whole_256_patient602020/split.json')
    for job in jobs:
        if code_hashes(root) != plan['code_sha256']:
            raise ValueError('Frozen code changed during batch.')
        result = validate_result(job['run_dir'], VARIANT, job['seed'], manifest, plan['training_code_sha256'], ref_hash)
        if result is None and args.run:
            launch_job(root, job)
            result = validate_result(job['run_dir'], VARIANT, job['seed'], manifest, plan['training_code_sha256'], ref_hash)
            if result is None:
                raise RuntimeError('No complete validation artifacts after training.')
        if result is not None:
            rows.append(result)
    if code_hashes(root) != plan['code_sha256']:
        raise ValueError('Frozen code changed before result publication.')
    report = summarize(rows)
    report['runs'] = rows
    if not report['missing']:
        freeze_json(output/'validation_selection.json', {
            'selected_for_next_stage': report['selected_for_next_stage'], 'criteria': report['criteria'],
            'code_sha256': plan['code_sha256'], 'provenance': [r['provenance'] for r in rows]})
    print(write_new_json(output/'global_local_report.json', report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_global_local_20261024')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    root, output = Path(__file__).resolve().parent, Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output/'.batch.lock'):
        with exclusive_lock(output/'.experiment.lock'):
            pass
        run_batch(args, root, output)


if __name__ == '__main__':
    main()

"""Frozen whole-image cross-attention comparison; prepares unless --run.

Reuse three audited 384 SE-identity controls. Train nine jobs sequentially:
CNN reads ViT, ViT reads CNN, and synchronous bidirectional attention, three seeds each.
The user must authorize this batch's commit decision before --run.
"""
import argparse
import math
from pathlib import Path
import statistics

import torch

from ablate_bach_whole import SEEDS, completed_result, launch_job
from ablate_fusion_initialization import expected_identity
from ablate_fusion_resolution import build_jobs as resolution_jobs, latest, read
from ablate_global_local import load_baseline, class_metrics
from ablate_paper_fusion import audit_predictions, check_epochs, freeze_json
from experiment_io import exclusive_lock, file_sha256, write_new_json
from train import training_code_hashes
from split_identity import partition_sha256

from cross_attention_model import CROSS_VARIANTS, CrossBranchBridge

MODEL = 'fusion_se_identity'
BASELINE = 'baseline'
FACTORS = {variant: {} for variant in CROSS_VARIANTS}
POLICY = ('Each condition is compared separately with baseline, never stacked. '
          'Eligible only if mean benign recall/F1 improve, mean accuracy/AUC/macro F1 '
          'and each cancer recall do not drop, and no seed adds cancer-to-benign errors. '
          'Require all twelve results; no test, winner-seed selection or default promotion.')


def build_jobs(root, output):
    jobs = []
    for condition, factor in FACTORS.items():
        for job in resolution_jobs(root, output):
            old = Path(job['run_dir'])
            folder = Path(output).resolve()/condition/f"seed{job['seed']}"
            argv = job['train_args']
            argv[argv.index('--model-variant')+1] = condition
            for key, value in factor.items():
                argv[argv.index('--'+key.replace('_', '-'))+1] = str(value)
            for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
                i = argv.index(flag)+1
                argv[i] = str(folder/Path(argv[i]).relative_to(old))
            argv.extend(['--resize-mode', 'stretch'])
            job.update(condition=condition, variant=condition, run_dir=str(folder))
            jobs.append(job)
    return jobs


def recipe_for(job):
    from ablate_bach_whole import RECIPE
    return dict(RECIPE, input_size=384, **FACTORS[job['condition']])


def check_checkpoint(path, job, manifest, hashes, ref_hash, full):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    options = checkpoint['args']
    expected = dict(expected_identity(job['variant']), **recipe_for(job), seed=job['seed'],
                    bach_split=manifest, code_sha256=hashes, amp=True, pretrained=True,
                    tta=False, validation_only=True, data_layout='bach-whole',
                    partition_sha256=partition_sha256(manifest), partition_reference_sha256=ref_hash)
    if any(options.get(k) != v for k, v in expected.items()) or options.get('resize_mode', 'stretch') != 'stretch':
        raise ValueError(f'Frozen recipe/model/source/split differs: {path}')
    preload = options.get('pretrained_report') or {}
    if preload.get('conv1_bias_loaded') is not True or preload.get('fire_convolutions_loaded') != 24:
        raise ValueError(f'Corrected pretrained transfer missing: {path}')
    if not 0 <= checkpoint['epoch'] < 50:
        raise ValueError(f'Unexpected training epoch: {path}')
    if full:
        if not all(checkpoint.get(k) for k in ('model', 'optimizer', 'scheduler', 'scaler')):
            raise ValueError(f'Incomplete resume state: {path}')
        has_ema = options['ema_decay'] > 0
        if bool(checkpoint.get('ema')) != has_ema:
            raise ValueError(f'EMA resume state mismatch: {path}')
        if has_ema and (checkpoint['ema'].keys() != checkpoint['model'].keys()
                        or any(checkpoint['ema'][k].shape != v.shape for k, v in checkpoint['model'].items())):
            raise ValueError(f'EMA tensor identity mismatch: {path}')
        rates = [options['lr'], options['lr']*options['vit_lr_scale']]
        if (checkpoint['scheduler'].get('base_lrs') != rates
                or checkpoint['scheduler'].get('last_epoch') != checkpoint['epoch']+1):
            raise ValueError(f'Resume LR schedule mismatch: {path}')
    attention_parameters(checkpoint, job['variant'])
    return checkpoint


def attention_parameters(checkpoint, variant):
    if variant not in CROSS_VARIANTS:
        raise ValueError('Unsupported attention direction.')
    state = checkpoint.get('model', {})
    actual = {k.removeprefix('cross_attention.'): v for k, v in state.items()
              if k.startswith('cross_attention.')}
    expected = CrossBranchBridge(variant).state_dict()
    if actual.keys() != expected.keys() or any(
            not isinstance(actual[k], torch.Tensor) or actual[k].shape != v.shape
            or not torch.isfinite(actual[k]).all() for k, v in expected.items()):
        raise ValueError('Attention state missing, nonfinite, or wrong direction/shape.')
    if any(not torch.isfinite(v).all() for v in state.values()
           if isinstance(v, torch.Tensor) and v.is_floating_point()):
        raise ValueError('Nonfinite model checkpoint.')
    return {k + '_norm': v.float().norm().item() for k, v in actual.items()
            if k.endswith('.weight') and '_read.' in k}


def validate_resume(job, manifest, hashes, ref_hash):
    """Check partial last.pt before the training process can consume its optimizer/EMA."""
    path = Path(job['run_dir'])/'last.pt'
    if path.exists():
        return check_checkpoint(path, job, manifest, hashes, ref_hash, full=True)['epoch']+1
    if (path.parent/'best.pt').exists() or (path.parent/'metrics.csv').exists():
        raise ValueError('Existing training artifacts without last.pt; preserve them, do not restart.')
    return 0


def validate_result(job, manifest, hashes, ref_hash):
    folder = Path(job['run_dir'])
    summary_path = latest(folder, 'validation_summary*.json')
    if summary_path is None:
        return None
    if read(folder/'split.json') != manifest:
        raise ValueError('Frozen whole-image split changed.')
    result = completed_result(job, file_sha256(folder/'split.json'))
    best = check_checkpoint(folder/'best.pt', job, manifest, hashes, ref_hash, full=False)
    last = check_checkpoint(folder/'last.pt', job, manifest, hashes, ref_hash, full=True)
    if best['epoch'] != result['selected_epoch'] or last['epoch'] != 49:
        raise ValueError('Selected checkpoint or completed epoch differs.')
    summary = read(summary_path)
    if (any(summary.get(k) != v for k, v in expected_identity(job['variant']).items())
            or summary.get('code_sha256') != hashes
            or summary.get('partition_sha256') != partition_sha256(manifest)
            or summary.get('partition_reference_sha256') != ref_hash
            or summary.get('input_size') != 384):
        raise ValueError('Validation summary identity differs.')
    predictions = Path(summary['predictions']).resolve()
    if not predictions.is_relative_to(folder.resolve()):
        raise ValueError('Validation predictions belong to a different run.')
    if list(folder.glob('*test*.csv')):
        raise ValueError('Unexpected test predictions in validation-only batch.')
    count = check_epochs(folder/'metrics.csv')
    result.update(condition=job['condition'], recipe=recipe_for(job), metrics_rows=count,
                  selected_attention_parameters=attention_parameters(best, job['variant']),
                  last_attention_parameters=attention_parameters(last, job['variant']))
    result['audit'] = audit_predictions(predictions, manifest['val'], result['validation'])
    result['provenance'] = {name: file_sha256(folder/name) for name in ('best.pt', 'last.pt', 'split.json', 'metrics.csv')}
    result['provenance'].update(summary=file_sha256(summary_path), predictions=file_sha256(predictions))
    result['resources'] = {k: summary.get(k) for k in ('trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes')}
    return result


def summarize(rows):
    conditions = (BASELINE, *FACTORS)
    indexed = {(r['condition'], r['seed']): r for r in rows}
    if len(indexed) != len(rows) or any(c not in conditions or s not in SEEDS for c, s in indexed):
        raise ValueError('Duplicate or unsupported recipe result.')
    missing = [(c, s) for c in conditions for s in SEEDS if (c, s) not in indexed]
    table, paired, checks = {}, {}, {}
    for condition in conditions:
        if any((condition, s) not in indexed for s in SEEDS):
            continue
        metrics = [dict(indexed[condition, s]['validation'], **class_metrics(indexed[condition, s])) for s in SEEDS]
        keys = ('auc', 'acc', 'macro_f1', *class_metrics(indexed[condition, 0]))
        if any(not math.isfinite(m[k]) or not 0 <= m[k] <= 1 for m in metrics for k in keys if k != 'cancer_to_benign'):
            raise ValueError('Invalid recipe comparison metric.')
        table[condition] = {k: {'mean': statistics.mean(m[k] for m in metrics),
                                'sample_std': statistics.stdev(m[k] for m in metrics)} for k in keys}
    if not missing:
        for condition in FACTORS:
            a, b = table[BASELINE], table[condition]
            passed = {k+'_improved': b[k]['mean'] > a[k]['mean'] for k in ('benign_recall', 'benign_f1')}
            passed.update({k+'_not_lower': b[k]['mean'] >= a[k]['mean']-1e-12
                           for k in ('acc', 'auc', 'macro_f1', 'insitu_recall', 'invasive_recall')})
            passed['no_seed_adds_cancer_to_benign'] = all(
                class_metrics(indexed[condition, s])['cancer_to_benign'] <=
                class_metrics(indexed[BASELINE, s])['cancer_to_benign'] for s in SEEDS)
            checks[condition] = passed
            paired[condition] = [{'seed': s, **{k: indexed[condition, s]['validation'][k]-indexed[BASELINE, s]['validation'][k]
                                               for k in ('acc', 'auc', 'macro_f1')}} for s in SEEDS]
    return {'validation': table, 'missing': missing, 'criteria': checks,
            'eligible_for_next_stage': None if missing else [c for c in FACTORS if all(checks[c].values())],
            'paired_differences': paired, 'policy': POLICY, 'test_evaluated': False,
            'limitations': 'Repeated internal validation; benign patient concentration; unknown-patient '
            'independence unverified. Three training seeds are not independent patient splits. '
            'Historical controls are reused; no formal significance or clinical safety claim.'}


def code_hashes(root):
    names = set(training_code_hashes()) | {'ablate_cross_attention.py', 'ablate_cross_attention.ps1',
            'ablate_global_local.py', 'ablate_fusion_resolution.py', 'ablate_fusion_initialization.py',
            'ablate_bach_whole.py', 'ablate_paper_fusion.py'}
    return {name: file_sha256(Path(root)/name) for name in sorted(names)}


def launch_isolated(root, job):
    """Retain a separate human-readable training log for every resume attempt."""
    folder, attempt = Path(job['run_dir']), 1
    while (folder/f'train_attempt{attempt:02d}.json').exists():
        attempt += 1
    copied = dict(job, train_args=list(job['train_args']))
    argv = copied['train_args']
    argv[argv.index('--log-file')+1] = str(folder/f'train_attempt{attempt:02d}.train.log')
    launch_job(root, copied)


def run_batch(args, root, output):
    baseline, manifest = load_baseline(root)
    baseline = [dict(row, condition=BASELINE) for row in baseline]
    jobs = build_jobs(root, output)
    ref_hash = file_sha256(Path(root)/'checkpoints_bach_whole_256_patient602020/split.json')
    plan = {'jobs': jobs, 'manifest': manifest, 'factors': FACTORS, 'policy': POLICY,
            'identities': {v: expected_identity(v) for v in CROSS_VARIANTS},
            'reference_sha256': ref_hash, 'baseline_provenance': [r['provenance'] for r in baseline],
            'training_code_sha256': training_code_hashes(), 'code_sha256': code_hashes(root)}
    freeze_json(output/'plan.json', plan)
    rows = list(baseline)
    for job in jobs:
        if code_hashes(root) != plan['code_sha256']:
            raise ValueError('Frozen batch code changed; preserve all artifacts.')
        result = validate_result(job, manifest, plan['training_code_sha256'], ref_hash)
        if result is None:
            start = validate_resume(job, manifest, plan['training_code_sha256'], ref_hash)
            if args.run:
                print(f"Start/resume {job['condition']}/seed{job['seed']} at epoch {start}", flush=True)
                launch_isolated(root, job)
                result = validate_result(job, manifest, plan['training_code_sha256'], ref_hash)
                if result is None:
                    raise RuntimeError('Training ended without complete validation artifacts.')
        if result is not None:
            rows.append(result)
    if code_hashes(root) != plan['code_sha256']:
        raise ValueError('Frozen code changed before publication.')
    report = dict(summarize(rows), runs=rows)
    if not report['missing']:
        freeze_json(output/'validation_selection.json', {
            'eligible_for_next_stage': report['eligible_for_next_stage'], 'criteria': report['criteria'],
            'code_sha256': plan['code_sha256'], 'provenance': [r['provenance'] for r in rows]})
    print(write_new_json(output/'cross_attention_report.json', report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_cross_attention_20261027')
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

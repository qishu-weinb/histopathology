"""Initialization-only BACH comparison. Default prepares a plan; --run trains.

Obtain this batch's user commit decision before --run. Validation only: no
test-set evaluation and no automatic default-model replacement.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import statistics

import torch

from ablate_bach_whole import RECIPE, SEEDS, build_jobs as baseline_jobs
from ablate_bach_whole import completed_result, launch_job
from ablate_paper_fusion import audit_predictions, check_epochs, freeze_json, load_reused_fusion
from experiment_io import exclusive_lock, file_sha256, write_new_json
from model_factory import INITIALIZATION_VARIANTS, build_model, model_metadata
from train import training_code_hashes

VARIANTS = ('fusion', *INITIALIZATION_VARIANTS)


@lru_cache(maxsize=2)
def expected_identity(variant):
    with torch.random.fork_rng(devices=[]):
        return model_metadata(build_model(num_classes=4, pretrained=False, model_variant=variant))


def build_jobs(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    jobs = []
    for variant in INITIALIZATION_VARIANTS:
        for job in baseline_jobs(root, output/variant, variants=('fusion',)):
            job.pop('reuse_from', None)
            old_folder = Path(job['run_dir'])
            folder = output/variant/f"seed{job['seed']}"
            job['variant'], job['run_dir'] = variant, str(folder)
            args = job['train_args']
            args[args.index('--model-variant')+1] = variant
            for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
                index = args.index(flag)+1
                args[index] = str(folder/Path(args[index]).relative_to(old_folder))
            args[args.index('--run-lock')+1] = str(output/'.experiment.lock')
            args.append('--pretrained')
            jobs.append(job)
    return jobs


def code_hashes(root):
    names = ('model.py', 'model_factory.py', 'paper_model.py', 'train.py',
             'bach_patient_split.py', 'experiment_io.py', 'ablate_bach_whole.py',
             'ablate_paper_fusion.py', 'ablate_fusion_initialization.py',
             'ablate_fusion_initialization.ps1')
    return {name: file_sha256(Path(root)/name) for name in names}


def validated_completed(job, reference, reference_hash):
    result = completed_result(job, reference_hash)
    if result is None:
        return None
    folder = Path(job['run_dir'])
    expected = expected_identity(job['variant'])
    checkpoints = []
    for name in ('best.pt', 'last.pt'):
        payload = torch.load(folder/name, map_location='cpu', weights_only=False)
        args = payload['args']
        if (any(args.get(key) != value for key, value in expected.items())
                or any(args.get(key) != value for key, value in RECIPE.items())
                or args.get('code_sha256') != training_code_hashes()
                or args.get('seed') != job['seed'] or args.get('bach_split') != reference
                or args.get('amp') is not True or args.get('pretrained') is not True):
            raise ValueError(f'Completed checkpoint identity differs: {folder/name}')
        checkpoints.append(payload)
    if (checkpoints[0]['epoch'] != result['selected_epoch'] or checkpoints[1]['epoch'] != 49
            or not checkpoints[1].get('optimizer')):
        raise ValueError(f'Incomplete checkpoint or resume state: {folder}')
    summary = json.loads(Path(result['summary']).read_text(encoding='utf-8'))
    if (any(summary.get(key) != value for key, value in expected.items())
            or summary.get('code_sha256') != training_code_hashes()):
        raise ValueError(f'Completed validation identity differs: {folder}')
    check_epochs(folder/'metrics.csv')
    result['audit'] = audit_predictions(summary['predictions'], reference['val'], result['validation'])
    result['provenance'] = {name: file_sha256(folder/name) for name in ('best.pt', 'last.pt', 'metrics.csv')}
    result['resources'] = {key: summary.get(key) for key in (
        'trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes')}
    return result


def summarize_results(results):
    indexed = {}
    for result in results:
        key = (result['variant'], result['seed'])
        if key in indexed or key[0] not in VARIANTS or key[1] not in SEEDS:
            raise ValueError(f'Duplicate/unknown validation result: {key}')
        indexed[key] = result
    missing = [{'variant': variant, 'seed': seed} for variant in VARIANTS for seed in SEEDS
               if (variant, seed) not in indexed]
    table = {}
    for variant in VARIANTS:
        if any((variant, seed) not in indexed for seed in SEEDS):
            continue
        table[variant] = {}
        for metric in ('auc', 'acc', 'macro_f1'):
            values = [float(indexed[(variant, seed)]['validation'][metric]) for seed in SEEDS]
            if not all(0 <= value <= 1 for value in values):
                raise ValueError(f'Invalid validation metric: {variant}/{metric}')
            table[variant][metric] = {'mean': statistics.mean(values),
                                      'sample_std': statistics.stdev(values),
                                      'by_seed': dict(zip(map(str, SEEDS), values))}
        # Recomputed from the per-image validation CSV, not test predictions.
        recalls = [indexed[(variant, seed)].get('audit', {}).get('recall') for seed in SEEDS]
        if all(recalls):
            table[variant]['benign_recall_mean'] = statistics.mean(row[0] for row in recalls)
    selected = None if missing else max(VARIANTS, key=lambda variant: (
        table[variant]['auc']['mean'], table[variant]['macro_f1']['mean'], -VARIANTS.index(variant)))
    paired = []
    for seed in SEEDS:
        if all((variant, seed) in indexed for variant in INITIALIZATION_VARIANTS):
            base, identity = [indexed[(variant, seed)]['validation'] for variant in INITIALIZATION_VARIANTS]
            paired.append({'seed': seed, **{key: identity[key]-base[key] for key in ('auc', 'acc', 'macro_f1')}})
    return {'validation': table, 'missing': missing, 'selected_for_next_stage': selected,
            'se_identity_minus_fixed_paired': paired, 'test_evaluated': False,
            'limitations': 'Training seeds share one split. Unknown patient independence is unverified. '
            'Historical test images were used before. No test-based selection or automatic model promotion.'}


def run_batch(args, root, output):
    root, output = Path(root), Path(output)
    reference_path = root/'checkpoints_bach_whole_256_patient602020/split.json'
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    reference_hash = file_sha256(reference_path)
    jobs = build_jobs(root, output)
    baseline = load_reused_fusion(root, reference, reference_hash)
    plan = {'recipe': RECIPE, 'seeds': SEEDS, 'variants': VARIANTS, 'jobs': jobs,
            'reference_split_sha256': reference_hash, 'code_sha256': code_hashes(root),
            'identities': {variant: expected_identity(variant) for variant in INITIALIZATION_VARIANTS},
            'baseline_provenance': [row['provenance'] for row in baseline],
            'selection': 'Mean validation AUC, then mean macro F1, then fixed variant order.',
            'test_policy': 'Validation only. No final-test command or automatic default replacement.'}
    freeze_json(output/'plan.json', plan)
    print(f'Frozen plan: {output / "plan.json"}; 6 new runs, 3 reused validation baselines.', flush=True)
    results = list(baseline)
    for job in jobs:
        if code_hashes(root) != plan['code_sha256']:
            raise ValueError('Code changed during the frozen batch; stop and preserve logs.')
        result = validated_completed(job, reference, reference_hash)
        if result is None and args.run:
            print(f'Start/resume {job["variant"]}/seed{job["seed"]}', flush=True)
            launch_job(root, job)
            result = validated_completed(job, reference, reference_hash)
            if result is None:
                raise RuntimeError('Training exited without a complete validation summary.')
        if result is not None:
            results.append(result)
    if code_hashes(root) != plan['code_sha256']:
        raise ValueError('Code changed during the frozen batch; results cannot be frozen.')
    report = summarize_results(results)
    report['runs'] = results
    if not report['missing']:
        freeze_json(output/'validation_selection.json', {
            'selected_for_next_stage': report['selected_for_next_stage'],
            'validation': report['validation'], 'code_sha256': plan['code_sha256'],
            'reference_split_sha256': reference_hash,
            'provenance': [row['provenance'] for row in results]})
    path = write_new_json(output/'initialization_report.json', report)
    print(f'Validation report: {path}; next_stage={report["selected_for_next_stage"]}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_fusion_initialization_20261023')
    parser.add_argument('--run', action='store_true', help='Run after this batch commit decision')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output/'.batch.lock'):
        with exclusive_lock(output/'.experiment.lock'):
            pass
        run_batch(args, root, output)


if __name__ == '__main__':
    main()

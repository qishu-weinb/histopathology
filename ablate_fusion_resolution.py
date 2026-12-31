"""SE fusion 256/384 comparison. Default prepares; --run trains 3 new 384 jobs.

The completed 256 runs are artifact-only historical controls, verified against
their original commit and frozen hashes. No test inference or automatic promotion.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import hashlib

import torch

from ablate_bach_whole import RECIPE, SEEDS, completed_result, launch_job
from ablate_fusion_initialization import build_jobs as initialization_jobs, expected_identity
from ablate_paper_fusion import audit_predictions, check_epochs, freeze_json
from experiment_io import exclusive_lock, file_sha256, write_new_json
from split_identity import partition_sha256
from train import training_code_hashes

VARIANT = 'fusion_se_identity'
BASELINE_COMMIT = '5547a170f855d04df93222e5ef1775f0a5ec935d'
OLD_TRAINING_FILES = ('model.py', 'paper_model.py', 'model_factory.py', 'train.py',
                      'bach_patient_split.py', 'experiment_io.py')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def latest(folder, pattern):
    paths = list(Path(folder).glob(pattern))
    return max(paths, key=lambda path: path.stat().st_mtime_ns) if paths else None


def build_jobs(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    jobs = []
    for job in initialization_jobs(root, output):
        if job['variant'] != VARIANT:
            continue
        old = Path(job['run_dir'])
        folder = output/'384'/f"seed{job['seed']}"
        args = job['train_args']
        args[args.index('--input-size')+1] = '384'
        args[args.index('--split-reference')] = '--partition-reference'
        for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
            index = args.index(flag)+1
            args[index] = str(folder/Path(args[index]).relative_to(old))
        job.update(input_size=384, run_dir=str(folder))
        jobs.append(job)
    return jobs


def code_hashes(root):
    names = (*training_code_hashes(), 'ablate_bach_whole.py', 'ablate_paper_fusion.py',
             'ablate_fusion_initialization.py', 'ablate_fusion_resolution.py',
             'ablate_fusion_resolution.ps1')
    return {name: file_sha256(Path(root)/name) for name in names}


def validate_result(folder, seed, manifest, hashes, reference_hash=None):
    folder = Path(folder)
    summary_path = latest(folder, 'validation_summary*.json')
    if summary_path is None:
        return None
    if read(folder/'split.json') != manifest:
        raise ValueError(f'Actual full split/resolution differs: {folder}')
    job = {'variant': VARIANT, 'seed': seed, 'run_dir': str(folder)}
    result = completed_result(job, file_sha256(folder/'split.json'))
    recipe = dict(RECIPE, input_size=manifest['input_size'])
    identity = expected_identity(VARIANT)
    extra = {} if reference_hash is None else {
        'input_size': manifest['input_size'], 'partition_sha256': partition_sha256(manifest),
        'partition_reference_sha256': reference_hash}
    checkpoints = []
    for name in ('best.pt', 'last.pt'):
        saved = torch.load(folder/name, map_location='cpu', weights_only=False)
        args = saved['args']
        if (any(args.get(key) != value for key, value in identity.items())
                or any(args.get(key) != value for key, value in recipe.items())
                or any(args.get(key) != value for key, value in extra.items())
                or args.get('code_sha256') != hashes or args.get('bach_split') != manifest
                or args.get('seed') != seed or args.get('amp') is not True
                or args.get('pretrained') is not True or args.get('data_layout') != 'bach-whole'):
            raise ValueError(f'Checkpoint identity/configuration differs: {folder/name}')
        preload = args.get('pretrained_report') or {}
        if not preload.get('conv1_bias_loaded') or preload.get('fire_convolutions_loaded') != 24:
            raise ValueError(f'Corrected pretrained transfer is unverified: {folder/name}')
        checkpoints.append(saved)
    if (checkpoints[0]['epoch'] != result['selected_epoch'] or checkpoints[1]['epoch'] != 49
            or not checkpoints[1].get('optimizer') or not checkpoints[1].get('scheduler')
            or not checkpoints[1].get('scaler')):
        raise ValueError(f'Incomplete training/resume state: {folder}')
    summary = read(summary_path)
    if (any(summary.get(key) != value for key, value in identity.items())
            or any(summary.get(key) != value for key, value in extra.items())
            or summary.get('code_sha256') != hashes):
        raise ValueError(f'Validation summary identity differs: {summary_path}')
    check_epochs(folder/'metrics.csv')
    result['input_size'] = manifest['input_size']
    result['audit'] = audit_predictions(summary['predictions'], manifest['val'], result['validation'])
    result['provenance'] = {name: file_sha256(folder/name) for name in ('best.pt', 'last.pt', 'metrics.csv', 'split.json')}
    result['provenance'].update(summary=file_sha256(summary_path), predictions=file_sha256(summary['predictions']))
    result['resources'] = {key: summary.get(key) for key in (
        'trainable_parameters', 'training_seconds', 'peak_cuda_memory_allocated_bytes')}
    return result


def load_reused_256(root, reference):
    root = Path(root)
    history = root/'checkpoints_bach_fusion_initialization_20261023'
    old_plan = read(history/'plan.json')
    selection = read(history/'validation_selection.json')
    report_path = latest(history, 'initialization_report*.json')
    report = read(report_path)
    if (selection['selected_for_next_stage'] != VARIANT or report['selected_for_next_stage'] != VARIANT
            or report['missing'] or old_plan['recipe'] != RECIPE
            or selection['code_sha256'] != old_plan['code_sha256']
            or selection['reference_split_sha256'] != file_sha256(root/'checkpoints_bach_whole_256_patient602020/split.json')
            or old_plan['identities'][VARIANT] != expected_identity(VARIANT)):
        raise ValueError('Historical 256 selection/recipe/architecture differs.')
    # Bind historical hashes to the actual old commit, allowing LF/CRLF only.
    for name, digest in old_plan['code_sha256'].items():
        blob = subprocess.check_output(['git', 'show', f'{BASELINE_COMMIT}:{name}'], cwd=root)
        lf = blob.replace(b'\r\n', b'\n')
        allowed = {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest()}
        if digest not in allowed:
            raise ValueError(f'Historical source hash differs from original commit: {name}')
    for name in ('model.py', 'model_factory.py', 'paper_model.py', 'bach_patient_split.py'):
        if file_sha256(root/name) != old_plan['code_sha256'][name]:
            raise ValueError(f'Resolution-only comparison cannot change model/grouping: {name}')
    hashes = {name: old_plan['code_sha256'][name] for name in OLD_TRAINING_FILES}
    results = []
    for seed in SEEDS:
        folder = history/VARIANT/f'seed{seed}'
        result = validate_result(folder, seed, reference, hashes)
        if result is None:
            raise ValueError(f'Historical 256 group is incomplete: {folder}')
        starts = [p for p in folder.glob('train_attempt*.json') if not p.stem.endswith('_finished')]
        if not starts or any(read(p)['git_commit'] != BASELINE_COMMIT for p in starts):
            raise ValueError(f'Historical training commit differs: {folder}')
        previous = next(row for row in report['runs'] if row['variant'] == VARIANT and row['seed'] == seed)
        frozen = {name: result['provenance'][name] for name in ('best.pt', 'last.pt', 'metrics.csv')}
        if (frozen != previous['provenance'] or frozen not in selection['provenance']
                or result['validation'] != previous['validation']):
            raise ValueError(f'Historical trained artifacts differ from frozen selection: {folder}')
        result['reused_from'] = str(folder)
        results.append(result)
    lineage = {name: file_sha256(history/name) for name in ('plan.json', 'validation_selection.json')}
    lineage.update(report=file_sha256(report_path), commit=BASELINE_COMMIT)
    return results, lineage


def summarize_results(results):
    indexed = {}
    for row in results:
        key = (row['input_size'], row['seed'])
        if key in indexed or key[0] not in (256, 384) or key[1] not in SEEDS:
            raise ValueError(f'Duplicate/unsupported resolution result: {key}')
        indexed[key] = row
    missing = [{'input_size': size, 'seed': seed} for size in (256, 384) for seed in SEEDS if (size, seed) not in indexed]
    table, paired = {}, []
    for size in (256, 384):
        if any((size, seed) not in indexed for seed in SEEDS):
            continue
        table[str(size)] = {}
        for metric in ('auc', 'acc', 'macro_f1'):
            values = [float(indexed[(size, seed)]['validation'][metric]) for seed in SEEDS]
            if not all(0 <= value <= 1 for value in values):
                raise ValueError('Invalid validation metric.')
            table[str(size)][metric] = {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values),
                                       'by_seed': dict(zip(map(str, SEEDS), values))}
        table[str(size)]['benign_recall_mean'] = statistics.mean(indexed[(size, seed)]['audit']['recall'][0] for seed in SEEDS)
    for seed in SEEDS:
        if (256, seed) in indexed and (384, seed) in indexed:
            low, high = [indexed[(size, seed)]['validation'] for size in (256, 384)]
            paired.append({'seed': seed, **{key: high[key]-low[key] for key in ('auc', 'acc', 'macro_f1')}})
    selected = None if missing else max((256, 384), key=lambda size: (
        table[str(size)]['auc']['mean'], table[str(size)]['macro_f1']['mean'], -size))
    return {'validation': table, 'paired_384_minus_256': paired, 'missing': missing,
            'selected_input_size': selected, 'test_evaluated': False,
            'limitations': 'Same internal 80-image validation split; unknown patient independence unverified. '
            'No test-based selection or automatic model promotion.'}


def run_batch(args, root, output):
    root, output = Path(root), Path(output)
    ref_path = root/'checkpoints_bach_whole_256_patient602020/split.json'
    reference = read(ref_path)
    high_manifest = dict(reference, input_size=384)
    ref_hash = file_sha256(ref_path)
    results, historical_lineage = load_reused_256(root, reference)
    jobs = build_jobs(root, output)
    plan = {'model_variant': VARIANT, 'recipe': RECIPE, 'new_input_size': 384, 'seeds': SEEDS,
            'jobs': jobs, 'code_sha256': code_hashes(root), 'historical_256': historical_lineage,
            'baseline_provenance': [r['provenance'] for r in results],
            'partition_sha256': partition_sha256(reference), 'reference_sha256': ref_hash,
            'training_code_sha256': training_code_hashes(), 'identity': expected_identity(VARIANT),
            'selection': 'Mean validation AUC; then mean macro F1; then smaller resolution.',
            'test_policy': 'Validation only; no automatic final test or default replacement.'}
    freeze_json(output/'plan.json', plan)
    print(f'Frozen resolution plan: {output / "plan.json"}; reuse 3x256, train 3x384.', flush=True)
    for job in jobs:
        if code_hashes(root) != plan['code_sha256']:
            raise ValueError('Frozen runtime code changed during batch.')
        result = validate_result(job['run_dir'], job['seed'], high_manifest, plan['training_code_sha256'], ref_hash)
        if result is None and args.run:
            print(f'Start/resume 384/seed{job["seed"]}', flush=True)
            launch_job(root, job)
            result = validate_result(job['run_dir'], job['seed'], high_manifest, plan['training_code_sha256'], ref_hash)
            if result is None:
                raise RuntimeError('Training exited without a complete validation summary.')
        if result is not None:
            results.append(result)
    if code_hashes(root) != plan['code_sha256']:
        raise ValueError('Code changed before result publication.')
    report = summarize_results(results)
    report['runs'] = results
    if not report['missing']:
        freeze_json(output/'validation_selection.json', {
            'selected_input_size': report['selected_input_size'], 'validation': report['validation'],
            'partition_sha256': plan['partition_sha256'], 'code_sha256': plan['code_sha256'],
            'provenance': [r['provenance'] for r in results]})
    path = write_new_json(output/'resolution_report.json', report)
    print(f'Validation report: {path}; selected_input_size={report["selected_input_size"]}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_fusion_resolution_20261023')
    parser.add_argument('--run', action='store_true', help='Requires this batch commit decision')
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

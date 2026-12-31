"""Prepare by default; --run requires the new batch's user commit decision.

Reuse audited 384 stretch validation artifacts; train only three letterbox seeds.
Never infer on test images or promote the default model.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import statistics
import subprocess

import torch

import ablate_fusion_resolution as resolution
from ablate_bach_whole import SEEDS, launch_job
from ablate_paper_fusion import freeze_json
from experiment_io import exclusive_lock, file_sha256, write_new_json
from image_preprocessing import preprocessing_metadata
from train import training_code_hashes

HISTORY = 'checkpoints_bach_fusion_resolution_20261023'
BASELINE_COMMIT = 'ab7502b'


def build_jobs(root, output):
    jobs = resolution.build_jobs(root, output)
    for job in jobs:
        old = Path(job['run_dir'])
        folder = Path(output).resolve()/'letterbox'/f"seed{job['seed']}"
        args = job['train_args']
        for flag in ('--ckpt-dir', '--log-file', '--metrics-file', '--pred-file', '--test-pred-file'):
            i = args.index(flag)+1
            args[i] = str(folder/Path(args[i]).relative_to(old))
        args.extend(['--resize-mode', 'letterbox'])
        job.update(run_dir=str(folder), resize_mode='letterbox')
    return jobs


def code_hashes(root):
    names = set(training_code_hashes()) | {
        'ablate_fusion_aspect.py', 'ablate_fusion_aspect.ps1',
        'ablate_fusion_resolution.py', 'ablate_fusion_initialization.py',
        'ablate_bach_whole.py', 'ablate_paper_fusion.py'}
    return {name: file_sha256(Path(root)/name) for name in sorted(names)}


def load_baseline(root):
    root = Path(root)
    plan = resolution.read(root/HISTORY/'plan.json')
    hashes = plan['training_code_sha256']
    # Bind historical source to its original commit, allowing line endings only.
    for name, digest in hashes.items():
        blob = subprocess.check_output(['git', 'show', f'{BASELINE_COMMIT}:{name}'], cwd=root)
        lf = blob.replace(b'\r\n', b'\n')
        if digest not in {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest()}:
            raise ValueError(f'Historical code identity changed: {name}')
    for name in ('model.py', 'paper_model.py', 'model_factory.py', 'bach_patient_split.py', 'split_identity.py'):
        if file_sha256(root/name) != hashes[name]:
            raise ValueError(f'Geometry-only comparison changed architecture/grouping: {name}')
    rows = []
    for seed in SEEDS:
        folder = root/HISTORY/'384'/f'seed{seed}'
        manifest = resolution.read(folder/'split.json')
        ref = root/'checkpoints_bach_whole_256_patient602020/split.json'
        if manifest != dict(resolution.read(ref), input_size=384):
            raise ValueError('Historical 384 split differs from 010.')
        row = resolution.validate_result(folder, seed, manifest, hashes, file_sha256(ref))
        if row is None:
            raise ValueError('Historical 384 validation is incomplete.')
        validate_preprocessing(folder, 'stretch', historical=True)
        row['resize_mode'] = 'stretch'
        rows.append(row)
    return rows, manifest


def validate_preprocessing(folder, mode, historical=False):
    for name in ('best.pt', 'last.pt'):
        args = torch.load(Path(folder)/name, map_location='cpu', weights_only=False)['args']
        if args.get('resize_mode', 'stretch') != mode:
            raise ValueError('Checkpoint preprocessing differs from experiment.')
    if not historical:
        summary = resolution.read(resolution.latest(folder, 'validation_summary*.json'))
        if summary.get('preprocessing') != preprocessing_metadata(mode):
            raise ValueError('Summary preprocessing differs from experiment.')


def summarize(rows):
    indexed = {(row['resize_mode'], row['seed']): row for row in rows}
    if len(indexed) != len(rows) or any(mode not in ('stretch', 'letterbox') or seed not in SEEDS
                                      for mode, seed in indexed):
        raise ValueError('Duplicate/unsupported experiment result.')
    missing = [(mode, seed) for mode in ('stretch', 'letterbox') for seed in SEEDS
               if (mode, seed) not in indexed]
    table = {}
    for mode in ('stretch', 'letterbox'):
        group = [indexed[(mode, seed)] for seed in SEEDS if (mode, seed) in indexed]
        if len(group) != len(SEEDS):
            continue
        table[mode] = {metric: {'mean': statistics.mean(r['validation'][metric] for r in group),
                               'sample_std': statistics.stdev(r['validation'][metric] for r in group)}
                       for metric in ('auc', 'acc', 'macro_f1')}
        table[mode]['benign_recall_mean'] = statistics.mean(r['audit']['recall'][0] for r in group)
    selected = None if missing else max(('stretch', 'letterbox'), key=lambda m: (
        table[m]['auc']['mean'], table[m]['macro_f1']['mean'], m == 'stretch'))
    return {'validation': table, 'missing': missing, 'selected_resize_mode': selected,
            'test_evaluated': False, 'paired_letterbox_minus_stretch': [] if missing else [
                {'seed': seed, **{m: indexed[('letterbox', seed)]['validation'][m] -
                 indexed[('stretch', seed)]['validation'][m] for m in ('auc', 'acc', 'macro_f1')}}
                for seed in SEEDS],
            'limitations': 'Same repeatedly used internal validation set; unknown patient independence '
            'unverified. Seeds are not independent patient splits. No test-based selection.'}


def write_error_review(root, output, baseline, manifest):
    """Use only frozen validation predictions, never the test predictions."""
    predictions = {}
    for row in baseline:
        summary = resolution.read(row['summary'])
        with Path(summary['predictions']).open(encoding='utf-8-sig', newline='') as stream:
            predictions[row['seed']] = {r['pid']: r for r in csv.DictReader(stream)}
    lines = ['# 384 拉伸模型：验证集良性错例清单', '',
             '只读取已有验证预测；不是病理诊断或标注复核结论。图片属于开发数据。', '',
             '| 原图 | 患者 | seed0/1/2预测 | 错分次数 |', '|---|---|---|---:|']
    records = []
    for record in manifest['val']:
        if record['label'] != 0:
            continue
        rows = [predictions[seed][record['source_id']] for seed in SEEDS]
        wrong = sum(int(r['pred']) != 0 for r in rows)
        if wrong:
            records.append((wrong, record, rows))
    for wrong, record, rows in sorted(records, key=lambda r: (-r[0], r[1]['source_id'])):
        path = (Path(manifest['data_dir'])/'Photos'/record['file']).as_posix()
        lines.append(f"| [{record['source_id']}]({path}) | {record.get('patient_id') or '未知'} | "
                     + ' / '.join(r['pred_name'] for r in rows) + f' | {wrong}/3 |')
    lines.extend(['', '审阅时依次检查组织覆盖、局部结构是否在缩图中消失、颜色差异；'
                  '有标注疑问需专业人员确认，不能根据模型预测改标签。', '',
                  '补边对照保持长边384，2048×1536原图变成384×288再居中补白。'
                  '保留形状同时减少组织区域像素，不能把结果当成纯粹的形状因素。'])
    write_new_json(output/'benign_validation_errors.json', {
        'validation_only': True, 'sources': [r['provenance'] for r in baseline],
        'errors': [{'wrong_seeds': n, 'record': rec, 'predictions': rows} for n, rec, rows in records]})
    # Exclusive creation: preserve every previous review.
    index = 1
    while True:
        path = output/('benign_validation_review.md' if index == 1 else f'benign_validation_review_{index:02d}.md')
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write('\n'.join(lines)+'\n')
            break
        except FileExistsError:
            index += 1


def run_batch(args, root, output):
    baseline, manifest = load_baseline(root)
    jobs = build_jobs(root, output)
    hashes = training_code_hashes()
    plan = {'jobs': jobs, 'training_code_sha256': hashes, 'code_sha256': code_hashes(root),
            'baseline_provenance': [r['provenance'] for r in baseline],
            'manifest': manifest, 'preprocessing': preprocessing_metadata('letterbox'),
            'selection': 'Mean validation AUC, then macro F1, then stretch; no test or default promotion.'}
    freeze_json(output/'plan.json', plan)
    write_error_review(root, output, baseline, manifest)
    results = list(baseline)
    ref_hash = file_sha256(Path(root)/'checkpoints_bach_whole_256_patient602020/split.json')
    for job in jobs:
        if code_hashes(root) != plan['code_sha256']:
            raise ValueError('Frozen code changed; preserve existing experiment and use a new directory.')
        folder = Path(job['run_dir'])
        result = resolution.validate_result(folder, job['seed'], manifest, hashes, ref_hash)
        if result is None and args.run:
            launch_job(root, job)
            result = resolution.validate_result(folder, job['seed'], manifest, hashes, ref_hash)
            if result is None:
                raise RuntimeError('Training ended without complete validation artifacts.')
        if result is not None:
            validate_preprocessing(folder, 'letterbox')
            result['resize_mode'] = 'letterbox'
            results.append(result)
    if code_hashes(root) != plan['code_sha256']:
        raise ValueError('Frozen code changed before publication.')
    report = summarize(results)
    report['runs'] = results
    if not report['missing']:
        freeze_json(output/'validation_selection.json', {
            'selected_resize_mode': report['selected_resize_mode'],
            'code_sha256': plan['code_sha256'], 'provenance': [r['provenance'] for r in results]})
    print(write_new_json(output/'aspect_report.json', report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_fusion_aspect_20261024')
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

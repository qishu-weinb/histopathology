"""Offline stain preprocessing. No torch, model inference, or dataset training.

fit: select and freeze a BACH-training-only reference.
apply: preserve BRACS partitions, write separate resumable PNGs and per-file records.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import uuid

import numpy as np
from PIL import Image, __version__ as pillow_version
from threadpoolctl import threadpool_limits

from stain_normalization import StainConfig, StainEstimationError, estimate_profile, normalize_rgb, validate_profile

VERSION = 1
CLASSES = ('0_N', '1_PB', '5_DCIS', '6_IC')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def code_identity():
    return {p.name: file_hash(p) for p in (Path(__file__), Path(__file__).with_name('stain_normalization.py'))}


def save_json_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def safe_relative(root, name):
    root = Path(root).resolve()
    candidate = (root / name).resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError('path escapes image root')
    return candidate


def load_rgb(path):
    with Image.open(path) as image:
        if image.mode != 'RGB':
            raise ValueError(f'expected RGB, got {image.mode}: {path}')
        return np.array(image)


def fit_reference(split_path, photos, output, config=StainConfig()):
    output = Path(output)
    if output.exists():
        raise FileExistsError('reference already exists; choose a new output')
    manifest = json.loads(Path(split_path).read_text(encoding='utf-8'))
    train = manifest['train']
    train_names = [r['file'] for r in train]
    canonical = lambda name: str(safe_relative(photos, name))
    train_paths = [canonical(n) for n in train_names]
    held_paths = {canonical(r['file']) for part in ('val', 'test') for r in manifest.get(part, [])}
    train_groups = {r['group_id'] for r in train if r.get('group_id') is not None}
    held_groups = {r['group_id'] for part in ('val', 'test') for r in manifest.get(part, []) if r.get('group_id') is not None}
    train_patients = {r['patient_id'] for r in train if r.get('patient_id') is not None}
    held_patients = {r['patient_id'] for part in ('val', 'test') for r in manifest.get(part, []) if r.get('patient_id') is not None}
    if (not train or len(set(train_paths)) != len(train_paths) or set(train_paths) & held_paths
            or train_groups & held_groups or train_patients & held_patients):
        raise ValueError('training reference partition overlap or duplicate')
    candidates, failures = [], []
    for row in sorted(train, key=lambda r: r['file']):
        path = safe_relative(photos, row['file'])
        evidence = {'file': row['file'], 'sha256': file_hash(path), 'label': row['label']}
        try:
            profile = estimate_profile(load_rgb(path), config)
            candidates.append({**evidence, 'profile': profile})
        except StainEstimationError as exc:
            failures.append({**evidence, 'reason': str(exc)})
        if (len(candidates) + len(failures)) % 40 == 0:
            print(f'Reference candidates checked {len(candidates) + len(failures)}/{len(train)}', flush=True)
    if not candidates:
        raise ValueError('no usable training reference')
    features = np.array([r['profile']['stains'][0] + r['profile']['stains'][1]
                         + np.log(r['profile']['concentration_high']).tolist() for r in candidates])
    center = np.median(features, axis=0)
    spread = np.maximum(np.median(np.abs(features - center), axis=0), .02)
    distance = np.sum(np.abs((features - center) / spread), axis=1)
    selected = candidates[int(np.argmin(distance))]
    reference = {'version': VERSION, 'method': 'macenko_project_v1', 'config': asdict(config),
                 'code': code_identity(), 'fit_partition': 'train',
                 'selection': 'nearest_training_image_to_componentwise_median_scaled_by_MAD_floor_0.02',
                 'split_path': str(Path(split_path).resolve()), 'split_sha256': file_hash(split_path),
                 'photos_root': str(Path(photos).resolve()), 'selected': selected,
                 'candidates': candidates, 'rejected_candidates': failures,
                 'heldout_images_read': 0,
                 'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pillow': pillow_version}}
    save_json_new(output, reference)
    return reference


def read_reference(path):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    if (reference['version'] != VERSION or reference['method'] != 'macenko_project_v1'
            or reference['fit_partition'] != 'train' or reference['heldout_images_read'] != 0
            or reference['code'] != code_identity()):
        raise ValueError('reference method/code/provenance mismatch')
    config = StainConfig(**reference['config'])
    validate_profile(reference['selected']['profile'], config)
    return reference, config


def process_image(source, output, relative, reference, config, reference_sha, expected_source_sha):
    src = safe_relative(source, relative)
    dst = safe_relative(output, relative)
    record_path = safe_relative(output / '.records', relative + '.json')
    source_sha = file_hash(src)
    if source_sha != expected_source_sha:
        raise ValueError(f'source changed after inventory freeze: {relative}')
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if (record['source_sha256'] != source_sha or record['reference_sha256'] != reference_sha
                or not dst.exists() or file_hash(dst) != record['output_sha256']):
            raise ValueError(f'resume identity mismatch: {relative}')
        return {**record, 'resumed': True}
    original = load_rgb(src)
    try:
        result, diagnostics = normalize_rgb(original, reference['selected']['profile'], config)
        status, reason = 'normalized', None
    except StainEstimationError as exc:
        result, diagnostics = original, {}
        status, reason = 'unchanged_fallback', str(exc)
    # Keep fallback bytes exactly unchanged, not just visually similar.
    if status == 'unchanged_fallback':
        encoded = src.read_bytes()
    else:
        stream = io.BytesIO()
        Image.fromarray(result).save(stream, format='PNG', compress_level=3)
        encoded = stream.getvalue()
    result_sha = digest(encoded)
    record = {'path': relative, 'source_sha256': source_sha, 'output_sha256': result_sha,
              'reference_sha256': reference_sha, 'status': status, 'reason': reason,
              'size': [original.shape[1], original.shape[0]], **diagnostics}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        # A crash after the image write but before the record is recoverable only
        # when deterministic reprocessing gives exactly the existing bytes.
        if file_hash(dst) != result_sha:
            raise ValueError(f'untracked output differs; refusing overwrite: {relative}')
    else:
        temp_dir = output / '.work'
        temp_dir.mkdir(exist_ok=True)
        temporary = temp_dir / (uuid.uuid4().hex + '.png.tmp')
        with temporary.open('xb') as f:
            f.write(encoded)
        # Windows rename refuses to overwrite an existing destination.
        if dst.exists():
            raise FileExistsError(dst)
        temporary.rename(dst)
    with Image.open(dst) as image:
        image.load()
        if image.mode != 'RGB' or list(image.size) != record['size']:
            raise ValueError(f'invalid saved image: {relative}')
    # Record through temporary file so interruption cannot leave truncated JSON.
    record_path.parent.mkdir(parents=True, exist_ok=True)
    temp_record = output / '.work' / (uuid.uuid4().hex + '.json.tmp')
    temp_record.parent.mkdir(exist_ok=True)
    save_json_new(temp_record, record)
    temp_record.rename(record_path)
    return {**record, 'resumed': False}


def apply_dataset(source, output, reference_path, workers=4, limit=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('source and output must be disjoint directories')
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError('workers/limit must be positive')
    reference, config = read_reference(reference_path)
    reference_sha = file_hash(reference_path)
    files = []
    for split in ('train', 'val', 'test'):
        for cls in CLASSES:
            directory = source / split / cls
            if not directory.is_dir():
                raise ValueError(f'missing class directory: {directory}')
            files.extend(p.relative_to(source).as_posix() for p in sorted(directory.glob('*.png')))
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*.png')}
    if set(files) != actual or not files:
        raise ValueError('unexpected or empty image inventory')
    if limit is not None:
        # Preview is training-only and evenly covers the four categories.
        groups = [[f for f in files if f.startswith(f'train/{cls}/')] for cls in CLASSES]
        preview = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
        files = preview[:limit]
    print(f'Freezing source content hashes for {len(files)} files', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(pool.map(lambda name: file_hash(safe_relative(source, name)), files))
    plan = {'version': VERSION, 'source': str(source), 'reference_sha256': reference_sha,
            'code': code_identity(), 'files': files, 'preview_limit': limit,
            'source_sha256': dict(zip(files, hashes)),
            'runtime': {'numpy': np.__version__, 'pillow': pillow_version},
            'fallback': 'preserve_original_and_report', 'png_compress_level': 3}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'normalization_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('output plan mismatch; choose a new directory')
    else:
        if any(output.iterdir()):
            raise ValueError('refusing unplanned nonempty output directory')
        save_json_new(plan_path, plan)
    # Prevent simultaneous writers. An interrupted lock requires manual inspection.
    lock = output / '.normalizing.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    log_path = output / f'normalization_{attempt}.jsonl'
    records = []
    try:
        with log_path.open('x', encoding='utf-8') as log, threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            def work(relative):
                return process_image(source, output, relative, reference, config, reference_sha,
                                     plan['source_sha256'][relative])
            for record in pool.map(work, files):
                records.append(record)
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                log.flush()
                if len(records) % 100 == 0:
                    print(f'Processed {len(records)}/{len(files)}: {dict(Counter(r["status"] for r in records))}', flush=True)
        summary = {'total': len(records), 'status': dict(Counter(r['status'] for r in records)),
                   'counts': dict(sorted(Counter('/'.join(r['path'].split('/')[:2]) for r in records).items())),
                   'resumed': sum(r['resumed'] for r in records),
                   'fallbacks': [{'path': r['path'], 'reason': r['reason']} for r in records if r['status'] != 'normalized'],
                   'reference_file': reference['selected']['file'], 'reference_sha256': reference_sha,
                   'input_inventory_sha256': digest(json.dumps([(r['path'], r['source_sha256']) for r in records]).encode()),
                   'model_training_or_inference': False}
        save_json_new(output / f'summary_{attempt}.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit')
    fit.add_argument('--split', required=True)
    fit.add_argument('--photos', required=True)
    fit.add_argument('--output', required=True)
    apply = commands.add_parser('apply')
    apply.add_argument('--source', required=True)
    apply.add_argument('--output', required=True)
    apply.add_argument('--reference', required=True)
    apply.add_argument('--workers', type=int, default=4)
    apply.add_argument('--preview-limit', type=int)
    args = parser.parse_args()
    if args.command == 'fit':
        with threadpool_limits(limits=1):
            reference = fit_reference(args.split, args.photos, args.output)
        print(json.dumps({'selected': reference['selected']['file'], 'usable': len(reference['candidates']),
                          'rejected': len(reference['rejected_candidates'])}, ensure_ascii=False))
    else:
        apply_dataset(args.source, args.output, args.reference, args.workers, args.preview_limit)


if __name__ == '__main__':
    main()

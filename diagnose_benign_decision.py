"""Prepare by default. --run is a new CPU decision-rule experiment.

Use frozen validation CSVs only. Leave each complete source group out when
choosing a benign score offset. No model inference, test predictions or deployment.
The network checkpoint was selected on this same validation set, so results are
exploratory even though the decision-rule fitting respects group boundaries.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from experiment_io import exclusive_lock, file_sha256, write_new_json
from split_identity import partition_sha256

SEEDS = (0, 1, 2)
OFFSETS = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)
LIMITATIONS = [
    'Checkpoints were selected on the entire validation set; this is not independent OOF model evaluation.',
    'Unknown patients remain singleton assumptions, not verified independent patients.',
    'Three model seeds predict the same images, not three independent patient cohorts.',
    'Offsets selected without extra cancer errors on fitting groups can still cause extra errors on held-out groups.',
    'No decision rule is automatically adopted; new patient validation is required.',
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def decide(probabilities, offset):
    if offset == 0:
        return probabilities.argmax(axis=1)
    scores = np.log(np.maximum(probabilities, np.finfo(float).tiny))
    scores[:, 0] += offset
    return scores.argmax(axis=1)


def metrics(labels, predictions):
    cm = confusion_matrix(labels, predictions, labels=range(4))
    totals = cm.sum(axis=1)
    recall = np.divide(cm.diagonal(), totals, out=np.zeros(4), where=totals > 0)
    predicted_benign = cm[:, 0].sum()
    return {'acc': float(np.mean(labels == predictions)),
            'macro_f1': float(f1_score(labels, predictions, labels=range(4), average='macro', zero_division=0)),
            'benign_f1': float(f1_score(labels == 0, predictions == 0, zero_division=0)),
            'benign_precision': float(cm[0, 0]/predicted_benign) if predicted_benign else 0.,
            'recall': recall.tolist(), 'cm': cm.tolist(),
            'cancer_to_benign': int(cm[1:3, 0].sum())}


def admissible(candidate, baseline):
    return (candidate['cancer_to_benign'] <= baseline['cancer_to_benign']
            and all(candidate['recall'][i] >= baseline['recall'][i] for i in (1, 2))
            and candidate['macro_f1'] >= baseline['macro_f1']-1e-12)


def fit_offset(probabilities, labels):
    # Missing classes cannot establish the declared four-class safeguards.
    if set(labels.tolist()) != set(range(4)):
        return 0., 'missing_fitting_class'
    baseline = metrics(labels, decide(probabilities, 0.))
    candidates = []
    for offset in OFFSETS:
        value = metrics(labels, decide(probabilities, offset))
        if admissible(value, baseline):
            candidates.append((value['benign_f1'], value['macro_f1'], value['recall'][0], -offset, offset))
    return max(candidates)[-1], None


def crossfit(probabilities, labels, groups, ids):
    if len(set(groups)) < 2:
        raise ValueError('At least two complete source groups are required.')
    predictions = np.empty(len(labels), dtype=int)
    folds = []
    groups = np.asarray(groups)
    for group in sorted(set(groups)):
        held = groups == group
        fitting = ~held
        offset, reason = fit_offset(probabilities[fitting], labels[fitting])
        predictions[held] = decide(probabilities[held], offset)
        folds.append({'held_group': str(group), 'fitting_groups': sorted(set(groups[fitting])),
                      'held_ids': [ids[i] for i in np.flatnonzero(held)],
                      'fitting_class_counts': np.bincount(labels[fitting], minlength=4).tolist(),
                      'offset': offset, 'fallback_reason': reason})
    baseline = metrics(labels, decide(probabilities, 0.))
    adjusted = metrics(labels, predictions)
    return {'baseline': baseline, 'group_crossfit': adjusted, 'folds': folds,
            'predictions': predictions.tolist(),
            'heldout_safeguards_pass': admissible(adjusted, baseline),
            'benign_f1_improved': adjusted['benign_f1'] > baseline['benign_f1']+1e-12,
            'deployment_authorized': False}


def read_predictions(path, manifest):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {r['source_id']: r for r in manifest['val']}
    patient_groups = {}
    for record in manifest['val']:
        group = record.get('group_id')
        if not isinstance(group, str) or not group:
            raise ValueError('Every validation image needs an explicit source group.')
        patient = record.get('patient_id')
        if patient is not None:
            key = str(patient)
            if key in patient_groups and patient_groups[key] != group:
                raise ValueError('One known patient cannot be divided into multiple groups.')
            patient_groups[key] = group
    if len(rows) != len(expected) or len({r['pid'] for r in rows}) != len(rows):
        raise ValueError('Validation predictions contain duplicate/missing image IDs.')
    # Preserve exact class order; CSV display names are the historical Chinese names.
    columns = ['p_良性', 'p_原位癌', 'p_浸润癌', 'p_正常']
    if not rows or any(c not in rows[0] for c in columns):
        raise ValueError('Unexpected class probability schema.')
    ids = [r['pid'] for r in rows]
    if set(ids) != set(expected) or any(int(r['true']) != expected[r['pid']]['label'] for r in rows):
        raise ValueError('Only the frozen validation IDs and labels are allowed.')
    probabilities = np.array([[float(r[c]) for c in columns] for r in rows])
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(1), 1., atol=3e-6, rtol=0)):
        raise ValueError('Invalid prediction probabilities.')
    if not np.array_equal(probabilities.argmax(1), [int(r['pred']) for r in rows]):
        raise ValueError('Saved prediction labels do not match probabilities.')
    return probabilities, np.array([int(r['true']) for r in rows]), [expected[i]['group_id'] for i in ids], ids


def prepare(root):
    history = root/'checkpoints_bach_fusion_aspect_20261024'
    original_plan = read(history/'plan.json')
    manifest = original_plan['manifest']
    partition_sha256(manifest)  # Keep original image/patient overlap guards.
    if manifest['class_to_idx'] != {'Benign': 0, 'InSitu': 1, 'Invasive': 2, 'Normal': 3}:
        raise ValueError('Unexpected class labels/order.')
    audit = read(history/'result_audit.json')
    report_path = Path(audit['report'])
    if audit['status'] != 'passed' or file_sha256(report_path) != audit['report_sha256']:
        raise ValueError('Historical result audit/report changed.')
    report = read(report_path)
    rows = [r for r in report['runs'] if r['resize_mode'] == 'stretch']
    if sorted(r['seed'] for r in rows) != list(SEEDS):
        raise ValueError('Require exactly the three predeclared stretch seeds.')
    sources, data = [], []
    for row in sorted(rows, key=lambda r: r['seed']):
        summary = read(row['summary'])
        prediction_path = Path(summary['predictions'])
        folder = Path(row['summary']).parent
        if (summary['training_seed'] != row['seed'] or summary['test_evaluated'] is not False
                or read(folder/'split.json') != manifest
                or file_sha256(row['summary']) != row['provenance']['summary']
                or file_sha256(prediction_path) != row['provenance']['predictions']
                or file_sha256(folder/'best.pt') != row['provenance']['best.pt']):
            raise ValueError('Frozen validation source identity changed.')
        data.append(read_predictions(prediction_path, manifest))
        sources.append({'seed': row['seed'], 'summary': row['summary'],
                        'predictions': str(prediction_path), 'provenance': row['provenance']})
    records = manifest['val']
    group_summary = []
    for group in sorted({r['group_id'] for r in records}):
        held = [r for r in records if r['group_id'] == group]
        remaining = [r for r in records if r['group_id'] != group]
        group_summary.append({'group': group, 'held_images': len(held),
                              'held_benign': sum(r['label'] == 0 for r in held),
                              'fitting_benign': sum(r['label'] == 0 for r in remaining),
                              'patient_ids': sorted({str(r['patient_id']) for r in held if r.get('patient_id') is not None})})
    plan = {'sources': sources, 'manifest_sha256': partition_sha256(manifest),
            'offset_grid': list(OFFSETS), 'group_summary': group_summary,
            'class_order': ['Benign', 'InSitu', 'Invasive', 'Normal'],
            'selection': 'Fitting groups only: benign F1, macro F1, benign recall, smallest nonnegative offset.',
            'fitting_constraints': 'No extra cancer-to-benign errors, no drop in either cancer-class recall, no macro F1 drop.',
            'limitations': LIMITATIONS, 'test_predictions_accessed': False,
            'code_sha256': {name: file_sha256(root/name) for name in (
                'diagnose_benign_decision.py', 'experiment_io.py', 'split_identity.py')},
            'source_audit_sha256': file_sha256(history/'result_audit.json')}
    return plan, data


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError('Frozen plan/source changed; use a new diagnostic directory.')
    else:
        write_new_json(path, payload)


def run(args, root, output):
    plan, data = prepare(root)
    freeze(output/'plan.json', plan)
    if not args.run:
        print(f'Prepared {len(data)} seeds, {len(plan["group_summary"])} held-group folds per seed; no fitting or evaluation performed.')
        return None
    results = [dict(seed=seed, **crossfit(*values)) for seed, values in zip(SEEDS, data)]
    current, _ = prepare(root)
    if current != plan:
        raise ValueError('Sources changed during diagnosis; no result published.')
    report = {'results': results, 'limitations': LIMITATIONS, 'test_predictions_accessed': False,
              'neural_network_training_or_inference': False, 'deployment_authorized': False,
              'plan_sha256': file_sha256(output/'plan.json'),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
    print(write_new_json(output/'decision_report.json', report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='checkpoints_bach_benign_decision_20261024')
    parser.add_argument('--run', action='store_true', help='Requires this new experiment commit decision, even though CPU-only.')
    args = parser.parse_args()
    root, output = Path(__file__).resolve().parent, Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output/'.diagnostic.lock'):
        run(args, root, output)


if __name__ == '__main__':
    main()

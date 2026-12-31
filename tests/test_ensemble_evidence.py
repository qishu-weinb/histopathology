# -*- coding: utf-8 -*-
"""逐图预测证据的保存与比较测试（方案任务4验收）。

验收：构造混淆矩阵完全相同但错图不同的两组数据，程序必须给出不同错误
集合；打乱行顺序仍正确对齐；不同划分/标签不一致时拒绝平均；只验证模式
不得访问 test loader；默认不触发 TTA。另含 .scratch/test_ens_args.py 的
3 个参数解析用例。全部为合成数据，不触碰真实 checkpoint。
"""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import eval_tta_ensemble as e
from experiment_io import write_new_json

ROOT = Path(__file__).resolve().parents[1]


def make_ev(ids, trues, preds, margin=0.4):
    """由（ID, 真值, 预测）构造证据：预测类概率最高即可，argmax 复现预测。"""
    n = max(set(trues) | set(preds)) + 1
    probs = []
    for t, p in zip(trues, preds):
        row = [0.5 / (n - 1)] * n
        row[p] = 0.5 + margin
        row[t] = max(row[t], 0.5 - margin) if p != t else row[t]
        s = sum(row)
        probs.append([x / s for x in row])
    return e.build_evidence(ids, trues, np.array(probs),
                            {'eval_split': 'val', 'tta': False,
                             'num_classes': n, 'class_labels': None,
                             'preprocessing': {'input_size': 16}})


class EnsArgsTests(unittest.TestCase):
    """原 .scratch/test_ens_args.py 的 3 个用例 + 新增默认值检查。"""

    def _parse(self, argv):
        with patch('sys.argv', argv):
            return e.parse_ensemble_args(argv)

    def test_explicit_dirs_and_argv_passthrough(self):
        argv = ['eval_tta_ensemble.py', '--seeds', '0,1,2',
                '--ckpt-dirs', 'd0,d1,d2', '--data-dir', 'X', '--seed', '0']
        with patch('sys.argv', list(argv)):
            ns = e.parse_ensemble_args(argv)
            self.assertEqual(ns.groups, [(0, 'd0'), (1, 'd1'), (2, 'd2')])
            self.assertEqual(sys.argv,
                             ['eval_tta_ensemble.py', '--data-dir', 'X', '--seed', '0'])

    def test_default_base_layout(self):
        ns = self._parse(['eval_tta_ensemble.py', '--base', 'B'])
        self.assertEqual(ns.groups,
                         [(0, 'B/seed0'), (1, 'B/seed1'), (2, 'B/seed2')])

    def test_counts_mismatch_refused(self):
        with self.assertRaisesRegex(ValueError, '数量必须一致'):
            self._parse(['eval_tta_ensemble.py', '--seeds', '0,1',
                         '--ckpt-dirs', 'a'])

    def test_defaults_validation_only_no_tta(self):
        ns = self._parse(['eval_tta_ensemble.py'])
        self.assertEqual(ns.eval_split, 'val')
        self.assertFalse(ns.tta)


class LoaderSelectionTests(unittest.TestCase):
    def test_val_mode_never_touches_test_loader(self):
        class Poison:
            def __iter__(self):
                raise AssertionError('验证模式不得访问 test loader')

        val = object()
        self.assertIs(e.select_eval_loader((None, val, Poison()), 'val'), val)
        with self.assertRaises(ValueError):
            e.select_eval_loader((None, None, Poison()), 'val')
        with self.assertRaises(ValueError):
            e.select_eval_loader((None, val, None), 'test')


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        # 6 张图：img0/2/5 真类1，img1/3/4 真类0。
        self.ids = [f'img{i}' for i in range(6)]
        self.trues = [1, 0, 1, 0, 0, 1]
        # ev_a 错在 img0、img1；ev_b 错在 img2、img3 —— 混淆矩阵完全相同。
        self.ev_a = make_ev(self.ids, self.trues, [0, 1, 1, 0, 0, 1])
        self.ev_b = make_ev(self.ids, self.trues, [1, 0, 0, 1, 0, 1])

    def test_same_confusion_different_error_sets(self):
        cm_a = e.confusion_matrix(self.trues,
                                  [r['pred'] for r in self.ev_a['rows']], 2)
        cm_b = e.confusion_matrix(self.trues,
                                  [r['pred'] for r in self.ev_b['rows']], 2)
        self.assertEqual(cm_a, cm_b)
        cmp = e.compare_evidences(self.ev_a, self.ev_b,
                                  benign_label=0, malignant_labels=(1,))
        self.assertEqual(cmp['errors_a'], ['img0', 'img1'])
        self.assertEqual(cmp['errors_b'], ['img2', 'img3'])
        self.assertEqual(cmp['common_errors'], [])
        self.assertEqual(cmp['only_in_a'], ['img0', 'img1'])
        self.assertEqual(cmp['only_in_b'], ['img2', 'img3'])
        self.assertEqual(cmp['n_different_predictions'], 4)
        self.assertEqual(cmp['malignant_as_benign_a'], ['img0'])
        self.assertEqual(cmp['malignant_as_benign_b'], ['img2'])

    def test_shuffled_rows_still_align(self):
        shuffled = copy.deepcopy(self.ev_b)
        random.Random(11).shuffle(shuffled['rows'])
        cmp_plain = e.compare_evidences(self.ev_a, self.ev_b)
        cmp_shuf = e.compare_evidences(self.ev_a, shuffled)
        self.assertEqual(cmp_plain, cmp_shuf)
        avg_plain = e.average_evidences([self.ev_a, self.ev_b])
        avg_shuf = e.average_evidences([self.ev_a, shuffled])
        self.assertEqual(avg_plain['rows'], avg_shuf['rows'])

    def test_label_mismatch_refused(self):
        tampered = copy.deepcopy(self.ev_b)
        tampered['split_sha256'] = self.ev_a['split_sha256']
        tampered['rows'][0]['true'] = 0  # 同一 ID 真值被改
        with self.assertRaisesRegex(ValueError, '真实标签不一致'):
            e.average_evidences([self.ev_a, tampered])

    def test_different_split_refused(self):
        other = make_ev([f'other{i}' for i in range(6)], self.trues,
                        [0, 1, 1, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, '划分不一致'):
            e.average_evidences([self.ev_a, other])

    def test_duplicate_ids_and_length_mismatch_refused(self):
        with self.assertRaisesRegex(ValueError, '数量不一致'):
            e.build_evidence(['a', 'b'], [0], np.eye(2), {})
        with self.assertRaisesRegex(ValueError, 'ID存在重复'):
            e.build_evidence(['a', 'a'], [0, 1], np.eye(2), {})

    def test_evidence_files_never_overwritten(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            path = os.path.join(tmp, 'evidence_val_seed0_plain.json')
            first = str(write_new_json(path, self.ev_a))
            second = str(write_new_json(path, self.ev_b))
            self.assertEqual(first, path)
            self.assertTrue(second.endswith('evidence_val_seed0_plain_02.json'))
            with open(first, encoding='utf-8') as f:
                self.assertEqual(json.load(f)['rows'], self.ev_a['rows'])


if __name__ == '__main__':
    unittest.main()

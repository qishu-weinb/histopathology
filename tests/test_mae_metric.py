"""MAE 序数距离指标回归：仅合成 CPU 数据，不做数据集实验。"""
import unittest

import numpy as np

import train


class MaeMetricTests(unittest.TestCase):
    def test_mae_uses_severity_ranks_not_index_distance(self):
        # BACH ImageFolder 索引：良性=0, 原位癌=1, 浸润癌=2, 正常=3
        # 严重度序：正常(0) < 良性(1) < 原位癌(2) < 浸润癌(3)
        # 浸润癌(2) 预测成 良性(0)：严重度距离 |3-1| = 2
        # 良性(0) 预测成 正常(3)：索引距离是 3，但严重度距离只有 |1-0| = 1
        # 若误用索引序，mae 会算成 (2+3)/2=2.5，本测试即可捕获。
        labels = np.array([2, 0])
        probs = np.zeros((2, 4))
        probs[0, 0] = 1.0
        probs[1, 3] = 1.0
        m = train.compute_metrics(labels, probs,
                                  ordinal_ranks=train.BACH_ORDINAL_RANKS)
        self.assertAlmostEqual(m["mae"], 1.5)

    def test_mae_zero_when_all_correct(self):
        labels = np.array([0, 1, 2, 3])
        probs = np.eye(4)
        m = train.compute_metrics(labels, probs,
                                  ordinal_ranks=train.BACH_ORDINAL_RANKS)
        self.assertEqual(m["mae"], 0.0)

    def test_mae_falls_back_to_index_distance_without_ranks(self):
        labels = np.array([0, 2])
        probs = np.zeros((2, 3))
        probs[0, 2] = 1.0  # 档距 2
        probs[1, 1] = 1.0  # 档距 1
        m = train.compute_metrics(labels, probs)
        self.assertAlmostEqual(m["mae"], 1.5)


if __name__ == "__main__":
    unittest.main()

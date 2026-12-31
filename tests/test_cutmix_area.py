"""CutMix 面积修正与重叠拷贝修复：标签权重必须等于边界截断后的实际保留面积占比，
且 flip 配对样本必须真的贴入对方内容。仅 CPU，小尺寸张量。"""
import numpy as np
import torch
import unittest

import train


class CutMixAreaTest(unittest.TestCase):
    def _make_batch(self, bs=4, size=32):
        # 每个样本一个唯一常数，便于按像素值区分来源。
        images = torch.stack([torch.full((3, size, size), float(i + 1))
                              for i in range(bs)])
        labels = torch.arange(bs)
        return images, labels

    def test_mix_lam_equals_kept_pixel_fraction(self):
        """mix_lam 必须等于每个样本实际保留的原图像素占比（逐样本精确一致）。"""
        np.random.seed(0)
        bs, size = 4, 224
        for _ in range(50):
            images, labels = self._make_batch(bs, size)
            out, labels_b, mix_lam = train.apply_cutmix(images, labels, 0.5)
            for i in range(bs):
                kept = (out[i] == float(i + 1)).float().mean().item()
                self.assertAlmostEqual(kept, mix_lam, places=6)

    def test_flip_partner_content_pasted(self):
        """每个样本贴入的必须是 flip(0) 配对样本的内容（捕获重叠拷贝互相覆盖）。"""
        np.random.seed(1)
        bs, size = 4, 224
        for _ in range(50):
            images, labels = self._make_batch(bs, size)
            out, labels_b, mix_lam = train.apply_cutmix(images, labels, 0.5)
            for i in range(bs):
                partner = float(bs - i)  # flip(0) 配对样本 i' = bs-1-i 的常数
                vals = set(out[i].unique().tolist())
                self.assertEqual(vals, {float(i + 1), partner})
                pasted = (out[i] == partner).float().mean().item()
                self.assertAlmostEqual(pasted, 1.0 - mix_lam, places=6)
            self.assertTrue(torch.equal(labels_b, labels.flip(0)))

    def test_corrected_lam_geq_nominal_and_biased(self):
        """截断只会让贴入面积变小：修正后的 mix_lam ≥ 采样值 lam；
        lam=0.5 时平均保留面积显著高于 0.5（实测约 0.66），证明修正必要。"""
        np.random.seed(2)
        bs, size = 4, 224
        lams = []
        for _ in range(1000):
            images, labels = self._make_batch(bs, size)
            _, _, mix_lam = train.apply_cutmix(images, labels, 0.5)
            lams.append(mix_lam)
            self.assertGreaterEqual(mix_lam, 0.5 - 1e-9)
        mean_lam = float(np.mean(lams))
        self.assertGreater(mean_lam, 0.60)
        self.assertLess(mean_lam, 0.72)

    def test_extreme_lam_bounds(self):
        """lam→1 时几乎不贴入（mix_lam→1）；lam→0 时贴入占主导，
        但框仍可能被截断，mix_lam 只要求远小于 0.9。"""
        np.random.seed(3)
        images, labels = self._make_batch(4, 64)
        _, _, mix_lam = train.apply_cutmix(images.clone(), labels, 0.999)
        self.assertGreater(mix_lam, 0.99)
        images, labels = self._make_batch(4, 64)
        _, _, mix_lam = train.apply_cutmix(images.clone(), labels, 0.001)
        self.assertLess(mix_lam, 0.9)


if __name__ == "__main__":
    unittest.main()

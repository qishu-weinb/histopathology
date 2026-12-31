# -*- coding: utf-8 -*-
"""轻度染色增强：训练时随机缩放 H/E 染色浓度，模拟染色深浅变化。

复用 stain_normalization.py 的光密度（OD）、两染色方向估计与非负浓度求解；
不调用会匹配参考图浓度的归一化路径（那是 027 测过的离线归一化，与此不同）。

要点（方案 2026-10-28 任务6）：
- 仅训练图使用；val/test 保持固定预处理，绝不进入本增强。
- 以 OD_new = OD + (C_new - C) @ stains 保留两染色模型分解不掉的残差，
  只改变 H/E 两列浓度分量；近白背景像素原样保留。
- 非法估计（组织不足、染色平面退化等）返回原图并按原因累计回退计数。
- 随机性走 Torch CPU 生成器（capture_rng_state 已覆盖）；prob=0 时不消耗
  任何随机数，不改变旧基线行为。
- workers>0 时每个 DataLoader 子进程持有独立 stats 副本，回退计数只反映
  主进程读取；训练前的单进程预览脚本才是回退率与耗时的正式口径。
"""
import time

import numpy as np
import torch

from stain_normalization import (StainConfig, StainEstimationError,
                                 concentrations, estimate_profile,
                                 optical_density, rgb_array, validate_profile)


class StainJitter:
    """PIL/ndarray 输入输出一致的染色浓度抖动 transform。

    位置：几何变换之后、ColorJitter 之前（作用于 uint8 RGB）。
    """

    def __init__(self, prob=0.5, h_lo=0.9, h_hi=1.1, e_lo=0.9, e_hi=1.1,
                 config=StainConfig(), stats=None):
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"stain_aug_prob 必须在 [0,1]：{prob}")
        for name, lo, hi in (("H", h_lo, h_hi), ("E", e_lo, e_hi)):
            if not (0.0 < lo <= hi) or hi > 10.0:
                raise ValueError(f"{name} 染色浓度范围非法：[{lo}, {hi}]")
        self.prob = float(prob)
        self.ranges = ((float(h_lo), float(h_hi)), (float(e_lo), float(e_hi)))
        self.config = config
        self.stats = stats if stats is not None else {
            "attempts": 0, "applied": 0, "fallback": 0,
            "reasons": {}, "elapsed": 0.0}

    def _draw_multipliers(self):
        """从 Torch CPU 随机流抽取；prob=0 完全不消耗随机数。"""
        if self.prob <= 0.0:
            return None
        if float(torch.rand(1)) >= self.prob:
            return None
        mults = []
        for lo, hi in self.ranges:
            mults.append(lo + (hi - lo) * float(torch.rand(1)))
        return np.asarray(mults, dtype=np.float64)

    def __call__(self, img):
        mults = self._draw_multipliers()
        if mults is None:
            return img
        stats = self.stats
        stats["attempts"] += 1
        t0 = time.perf_counter()
        try:
            out = self._apply(img, mults)
        except StainEstimationError as exc:
            stats["fallback"] += 1
            reason = str(exc)
            stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
            stats["elapsed"] += time.perf_counter() - t0
            return img
        except ValueError:
            # 非 uint8/形状非法等输入问题：回退并记录，不让训练崩溃。
            stats["fallback"] += 1
            stats["reasons"]["bad_input"] = stats["reasons"].get("bad_input", 0) + 1
            stats["elapsed"] += time.perf_counter() - t0
            return img
        stats["applied"] += 1
        stats["elapsed"] += time.perf_counter() - t0
        return out

    def _apply(self, img, mults):
        import PIL.Image
        is_pil = isinstance(img, PIL.Image.Image)
        array = np.asarray(img)
        rgb = rgb_array(array)
        profile = estimate_profile(rgb, self.config)
        stains, _ = validate_profile(profile, self.config)
        pixels = rgb.reshape(-1, 3)
        od = optical_density(pixels)
        conc = concentrations(od, stains)
        od_new = od + (conc * mults - conc) @ stains
        if not np.isfinite(od_new).all():
            raise StainEstimationError("nonfinite_output")
        out = np.clip(np.rint(255.0 * np.power(10.0, -od_new)), 0, 255).astype(np.uint8)
        background = np.all(pixels >= self.config.white_threshold, axis=1)
        out[background] = pixels[background]
        out = out.reshape(rgb.shape)
        if out.shape != rgb.shape or out.dtype != np.uint8:
            raise StainEstimationError("shape_or_dtype_changed")
        return PIL.Image.fromarray(out) if is_pil else out

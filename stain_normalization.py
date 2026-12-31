"""Deterministic two-stain Macenko variant, NumPy/Pillow only.

OD uses log10(I/255); 1/99 angle percentiles and 99th concentration percentile.
Project safeguards: deterministic pixel sampling, exact two-variable NNLS,
near-white preservation, and explicit refusal of unreliable estimates.
"""
from dataclasses import asdict, dataclass

import numpy as np


class StainEstimationError(ValueError):
    """Insufficient evidence for a safe two-stain transform."""


@dataclass(frozen=True)
class StainConfig:
    od_threshold: float = 0.15
    angle_percentile: float = 1.0
    concentration_percentile: float = 99.0
    max_fit_pixels: int = 50000
    min_tissue_pixels: int = 128
    white_threshold: int = 235
    min_plane_ratio: float = 0.001
    max_stain_cosine: float = 0.995
    min_scale: float = 0.25
    max_scale: float = 4.0

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('configuration must be finite')
        if not (0 < self.od_threshold < 2 and 0 < self.angle_percentile < 50
                and 50 < self.concentration_percentile < 100
                and 3 <= self.min_tissue_pixels <= self.max_fit_pixels
                and 0 < self.white_threshold <= 255
                and 0 < self.min_plane_ratio < 1
                and 0 < self.max_stain_cosine < 1
                and 0 < self.min_scale <= 1 <= self.max_scale):
            raise ValueError('invalid stain configuration')
        for name in ('max_fit_pixels', 'min_tissue_pixels', 'white_threshold'):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f'{name} must be an integer')


def rgb_array(rgb):
    array = np.asarray(rgb)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or not array.size:
        raise ValueError('expected nonempty HxWx3 uint8 RGB')
    return array


def optical_density(rgb):
    return -np.log10(np.maximum(np.asarray(rgb, dtype=np.float64), 1.0) / 255.0)


def concentrations(od, stains):
    """Exact NNLS for two columns: interior or the best nonnegative ray."""
    od = np.asarray(od, dtype=np.float64)
    stains = np.asarray(stains, dtype=np.float64)
    gram = stains @ stains.T
    projected = od @ stains.T
    values = projected @ np.linalg.inv(gram)
    invalid = np.any(values < 0, axis=1)
    if np.any(invalid):
        dot = projected[invalid]
        ray = np.maximum(dot / np.diag(gram), 0)
        # Squared residual differs from ||OD||^2 by -dot^2 / ||stain||^2.
        improvement = ray * (2 * dot - ray * np.diag(gram))
        choose = np.argmax(improvement, axis=1)
        best = np.zeros_like(ray)
        best[np.arange(len(best)), choose] = ray[np.arange(len(best)), choose]
        values[invalid] = best
    return values


def validate_profile(profile, config):
    stains = np.asarray(profile['stains'], dtype=np.float64)
    c99 = np.asarray(profile['concentration_high'], dtype=np.float64)
    if (stains.shape != (2, 3) or c99.shape != (2,) or not np.isfinite(stains).all()
            or not np.isfinite(c99).all() or np.any(stains < 0) or np.any(c99 <= 1e-6)
            or not np.allclose(np.linalg.norm(stains, axis=1), 1, atol=1e-5)
            or float(stains[0] @ stains[1]) >= config.max_stain_cosine):
        raise ValueError('invalid or degenerate stain profile')
    return stains, c99


def estimate_profile(rgb, config=StainConfig()):
    pixels = rgb_array(rgb).reshape(-1, 3)
    if len(pixels) > config.max_fit_pixels:
        # Fixed spatial coverage; no random state, labels or other images involved.
        pixels = pixels[np.linspace(0, len(pixels) - 1, config.max_fit_pixels, dtype=np.int64)]
    od = optical_density(pixels)
    tissue = ((np.linalg.norm(od, axis=1) > config.od_threshold)
              & ~np.all(pixels >= config.white_threshold, axis=1))
    od = od[tissue]
    if len(od) < config.min_tissue_pixels:
        raise StainEstimationError('insufficient_tissue')
    # Uncentred second moment equals right-singular directions of OD.
    eigenvalues, vectors = np.linalg.eigh(od.T @ od / len(od))
    ratio = float(eigenvalues[-2] / max(eigenvalues[-1], 1e-12))
    if ratio < config.min_plane_ratio:
        raise StainEstimationError('degenerate_stain_plane')
    first, second = vectors[:, -1], vectors[:, -2]
    if first @ od.mean(axis=0) < 0:
        first = -first
    if second[np.argmax(np.abs(second))] < 0:
        second = -second
    angles = np.arctan2(od @ second, od @ first)
    ends = np.percentile(angles, [config.angle_percentile, 100 - config.angle_percentile])
    stains = np.cos(ends)[:, None] * first + np.sin(ends)[:, None] * second
    if np.min(stains) < -0.05:
        raise StainEstimationError('nonphysical_stain_direction')
    stains = np.maximum(stains, 0)
    stains /= np.linalg.norm(stains, axis=1, keepdims=True)
    # Align H/E order to conventional directions, not arbitrary eigenvector signs.
    anchors = np.array([[.65, .70, .29], [.07, .99, .11]])
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    if np.sum(stains[::-1] * anchors) > np.sum(stains * anchors):
        stains = stains[::-1].copy()
    if stains[0] @ stains[1] >= config.max_stain_cosine:
        raise StainEstimationError('inseparable_stains')
    c_high = np.percentile(concentrations(od, stains), config.concentration_percentile, axis=0)
    profile = {'stains': stains.tolist(), 'concentration_high': c_high.tolist(),
               'sampled_tissue_pixels': len(od), 'plane_ratio': ratio}
    try:
        validate_profile(profile, config)
    except ValueError as exc:
        raise StainEstimationError(str(exc)) from exc
    return profile


def normalize_rgb(rgb, target, config=StainConfig(), chunk_pixels=262144):
    rgb = rgb_array(rgb)
    target_stains, target_high = validate_profile(target, config)
    if chunk_pixels < 1:
        raise ValueError('chunk_pixels must be positive')
    source = estimate_profile(rgb, config)
    source_stains, source_high = validate_profile(source, config)
    scale = target_high / source_high
    if np.any(scale < config.min_scale) or np.any(scale > config.max_scale):
        raise StainEstimationError('concentration_scale_out_of_bounds')
    pixels = rgb.reshape(-1, 3)
    result = np.empty_like(pixels)
    changed = 0
    for start in range(0, len(pixels), chunk_pixels):
        block = pixels[start:start + chunk_pixels]
        background = np.all(block >= config.white_threshold, axis=1)
        c = concentrations(optical_density(block), source_stains)
        converted = np.clip(np.rint(255 * np.power(10.0, -(c * scale) @ target_stains)), 0, 255).astype(np.uint8)
        converted[background] = block[background]
        result[start:start + len(block)] = converted
        changed += int(np.count_nonzero(np.any(converted != block, axis=1)))
    return result.reshape(rgb.shape), {'source_profile': source, 'scale': scale.tolist(),
                                       'changed_pixel_fraction': changed / len(pixels)}

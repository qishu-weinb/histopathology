# -*- coding: utf-8 -*-
"""Unit tests for exp058 Part-B-only zero-BRACS isolation and strict subset normalization."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from exp058_in1k_ablation_and_nobracs import (
    compute_subset_spatial_stats,
    filter_partb_only_indices,
    resolve_fold_dir,
    standardize_global_subset_strict,
)
from extract_spatial_teacher_features import N_SPATIAL_CELLS


def test_filter_partb_only_zero_bracs():
    recs = [
        {"path": "G:/light_net/pool/partb/01_0001.jpg", "source": "bach_partb_wsi"},
        {"path": "G:/light_net/BRACS_pre2048/train/0_N/BRACS_1_N_1.png", "source": "bracs_train"},
        {"path": "G:/light_net/pool/partb/02_0002.jpg", "source": "bach_partb_wsi"},
    ]
    idx = filter_partb_only_indices(recs)
    assert idx == [0, 2]

    bad = [{"path": "G:/light_net/BRACS_pre2048/train/0_N/x.png", "source": "bach_partb_wsi"}]
    try:
        filter_partb_only_indices(bad)
        raise AssertionError("Should reject bracs path labeled as bach_partb_wsi")
    except RuntimeError:
        pass


def test_standardize_global_subset_excludes_bracs_from_stats():
    # Rows 0,1 are Part B (values 1 and 3 -> mean 2, std 1); Row 2 is BRACS outlier (1000)
    tr = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1000.0, -1000.0]], dtype=torch.float32)
    va = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
    tr_norm, va_norm, mean, std = standardize_global_subset_strict(tr, va, [0, 1])
    assert torch.allclose(mean, torch.tensor([2.0, 3.0]), atol=1e-5)
    assert torch.allclose(std, torch.tensor([1.0, 1.0]), atol=1e-5)
    assert tr_norm.shape == (3, 2) and va_norm.shape == (1, 2)
    # Row 0 standardized is [-1, -1], L2 normalized is [-0.7071, -0.7071]
    assert abs(float(tr_norm[0, 0]) - (-1.0 / np.sqrt(2.0))) < 1e-5


def test_compute_subset_spatial_stats_excludes_bracs():
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "sp.mmap"
        d = 4
        mm = np.memmap(str(mp), dtype=np.float16, mode="w+", shape=(3, N_SPATIAL_CELLS, d))
        mm[0, :, :] = 1.0
        mm[1, :, :] = 3.0
        mm[2, :, :] = 500.0  # BRACS outlier, must be ignored!
        mm.flush()
        del mm
        mean, std = compute_subset_spatial_stats(mp, total_n=3, subset_indices=[0, 1], spatial_dim=d, chunk_size=2)
        assert mean.shape == (1, 1, d) and std.shape == (1, 1, d)
        assert torch.allclose(mean, torch.full((1, 1, d), 2.0), atol=1e-2)
        assert torch.allclose(std, torch.full((1, 1, d), 1.0), atol=1e-2)


def test_resolve_fold_dir_reuses_rep0():
    dirs = {0: Path("exp056/ours"), 1: Path("exp058/D"), 2: Path("exp058/D")}
    assert resolve_fold_dir(dirs, 0, 3) == Path("exp056/ours/rep0_fold3")
    assert resolve_fold_dir(dirs, 1, 2) == Path("exp058/D/rep1_fold2")

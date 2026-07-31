from __future__ import annotations

import numpy as np

from ib4mask.ib4_smoothing import (
    Ib4SmoothingConfig,
    posterior_from_gmm,
    smooth_ib4_plane,
)


def test_posterior_is_ordered_and_normalized():
    values = np.array([0.0, 5.0, 10.0])
    p = posterior_from_gmm(
        values,
        {"center": 0.0, "scale": 1.0},
        {
            "means": [10.0, 0.0, 5.0],
            "variances": [0.5, 0.5, 0.5],
            "weights": [0.2, 0.5, 0.3],
        },
    )
    assert p.shape == (3, 3)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.argmax(p, axis=-1).tolist() == [0, 1, 2]


def test_connected_weak_support_is_distance_limited_and_isolated_speckle_is_not():
    shape = (25, 25)
    strong = np.zeros(shape, bool)
    strong[12, 3:7] = True
    posterior = np.zeros((*shape, 3), float)
    posterior[..., 0] = 1.0
    posterior[12, 3:21] = [0.02, 0.88, 0.10]
    posterior[3, 3] = [0.02, 0.88, 0.10]
    result = smooth_ib4_plane(strong, posterior, np.ones(shape, bool), 0.5)
    assert result.cytoplasm_mask[12, 9]
    assert not result.cytoplasm_mask[12, 10]
    assert not result.cytoplasm_mask[12, 20]
    assert not result.cytoplasm_mask[3, 3]
    assert result.added_weak_support[12, 9]


def test_vascular_loop_hole_is_preserved_and_microhole_is_repaired():
    strong = np.zeros((31, 31), bool)
    strong[4:27, 4:27] = True
    strong[8:23, 8:23] = False
    strong[5, 5] = False
    posterior = np.zeros((*strong.shape, 3), float)
    posterior[..., 0] = 1.0
    posterior[strong] = [0.01, 0.04, 0.95]
    config = Ib4SmoothingConfig(microhole_max_um2=0.5)
    result = smooth_ib4_plane(strong, posterior, np.ones_like(strong), 0.5, config)
    assert not result.cytoplasm_mask[15, 15]
    assert result.cytoplasm_mask[5, 5]
    assert result.metrics.holes_after == 1


def test_maximum_outward_displacement_is_enforced():
    strong = np.zeros((21, 21), bool)
    strong[10, 10] = True
    posterior = np.zeros((*strong.shape, 3), float)
    posterior[..., 0] = 1.0
    posterior[10, 10:20] = [0.01, 0.89, 0.10]
    config = Ib4SmoothingConfig(max_outward_displacement_um=1.0)
    result = smooth_ib4_plane(strong, posterior, np.ones_like(strong), 0.5, config)
    assert result.metrics.max_outward_displacement_um <= 1.0
    assert result.cytoplasm_mask[10, 12]
    assert not result.cytoplasm_mask[10, 13]


def test_smoothing_accepts_disk_backed_combined_positive_probability(tmp_path):
    strong = np.zeros((32, 32), bool)
    strong[16, 4:8] = True
    path = tmp_path / "positive.dat"
    positive = np.memmap(path, mode="w+", shape=strong.shape, dtype=np.float32)
    positive[:] = 0
    positive[16, 4:25] = 0.9
    result = smooth_ib4_plane(strong, positive, np.ones_like(strong), 0.5)
    assert result.cytoplasm_mask[16, 10]
    assert not result.cytoplasm_mask[16, 11]

from __future__ import annotations

import numpy as np
import pytest

import ib4mask.foxo1_background as module
from ib4mask.foxo1_background import (
    RollingBallConfig,
    correct_foxo1_plane_cpu,
    minimum_pool_valid,
    rolling_ball_radius_px,
)


def test_radius_uses_physical_calibration():
    assert rolling_ball_radius_px(100.0, 0.5) == pytest.approx(200.0)


def test_minimum_pool_ignores_pixels_outside_valid_roi():
    image = np.array([[0, 8, 9, 9], [0, 7, 9, 9], [5, 5, 6, 6], [5, 5, 6, 6]], np.uint16)
    roi = np.array([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], bool)
    pooled, pooled_roi = minimum_pool_valid(image, roi, factor=2)
    np.testing.assert_array_equal(pooled, np.array([[7, 9], [5, 6]], np.float32))
    assert pooled_roi.all()


def test_correction_removes_gradient_and_preserves_spot():
    image = np.tile(np.arange(64, dtype=np.float32), (64, 1))
    image[30:34, 30:34] += 100
    corrected = correct_foxo1_plane_cpu(image, np.ones_like(image, bool), 10.0, RollingBallConfig())
    assert np.median(corrected[:, :10]) == pytest.approx(np.median(corrected[:, -10:]), abs=3.0)
    assert corrected[31, 31] > 80
    assert corrected.dtype == np.float32


def test_large_radius_uses_factor_eight(monkeypatch):
    calls: list[int] = []
    original = module.minimum_pool_valid

    def tracked(image, roi, factor):
        calls.append(factor)
        return original(image, roi, factor)

    monkeypatch.setattr(module, "minimum_pool_valid", tracked)
    correct_foxo1_plane_cpu(
        np.ones((32, 32), np.uint16),
        np.ones((32, 32), bool),
        0.5,
        RollingBallConfig(),
    )
    assert calls == [8]


def test_roi_exterior_is_zero_and_progress_is_detailed():
    image = np.full((16, 16), 20, np.uint16)
    roi = np.zeros_like(image, bool)
    roi[2:-2, 2:-2] = True
    events: list[str] = []
    corrected = correct_foxo1_plane_cpu(
        image,
        roi,
        10.0,
        RollingBallConfig(),
        progress_callback=lambda stage, detail: events.append(stage),
    )
    assert not corrected[~roi].any()
    assert events == [
        "Minimum-pooling ch01",
        "Estimating rolling-ball background",
        "Enlarging local background",
        "Subtracting local background",
    ]

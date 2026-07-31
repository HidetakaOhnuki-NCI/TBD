from __future__ import annotations

import numpy as np
import pytest

from ib4mask.foxo1_ib4_union import (
    corrected_projection,
    quantify_2d_union,
    update_union_and_maximum,
)
from ib4mask.stack_manifest import PhysicalCalibration


@pytest.mark.parametrize("plane_count", [1, 3, 5])
def test_logical_union_and_maximum_projection_are_pixel_exact(plane_count):
    union = np.zeros((3, 5), bool)
    maximum = np.zeros((3, 5), np.uint16)
    masks: list[np.ndarray] = []
    planes: list[np.ndarray] = []
    for z in range(plane_count):
        mask = np.zeros((3, 5), bool)
        mask[z % 3, z % 5] = True
        plane = np.full((3, 5), z + 2, np.uint16)
        plane[2, 4] = 20 + z
        masks.append(mask)
        planes.append(plane)
        update_union_and_maximum(union, maximum, mask, plane)

    np.testing.assert_array_equal(union, np.logical_or.reduce(masks))
    np.testing.assert_array_equal(maximum, np.maximum.reduce(planes))


def test_uint8_foxo1_is_converted_to_analysis_uint16_before_projection():
    union = np.zeros((1, 2), bool)
    maximum = np.zeros((1, 2), np.uint16)
    update_union_and_maximum(union, maximum, np.array([[1, 0]], bool), np.array([[1, 255]], np.uint8))
    np.testing.assert_array_equal(maximum, [[257, 65535]])


def test_metrics_use_roi_outside_union_median_and_clip_corrected_pixels():
    maximum = np.array([[2, 4, 8], [10, 20, 65535]], np.uint16)
    roi = np.array([[1, 1, 1], [1, 1, 0]], bool)
    union = np.array([[0, 0, 1], [0, 1, 1]], bool)

    result = quantify_2d_union(
        maximum,
        union,
        roi,
        PhysicalCalibration(0.5, None, None),
    )

    assert result.background_intensity == 4.0
    assert result.valid_roi_pixel_count == 5
    assert result.valid_roi_area_um2 == 1.25
    assert result.ib4_positive_pixel_count == 2
    assert result.ib4_positive_area_um2 == 0.5
    assert result.ib4_positive_roi_fraction == 0.4
    assert result.raw_mean == 14.0
    assert result.raw_median == 14.0
    assert result.raw_maximum == 20.0
    assert result.raw_integrated == 28.0
    assert result.corrected_mean == 10.0
    assert result.corrected_median == 10.0
    assert result.corrected_maximum == 16.0
    assert result.corrected_integrated == 20.0
    assert result.saturated_pixel_count == 0

    corrected = corrected_projection(maximum, result.background_intensity, roi)
    assert corrected.dtype == np.float32
    np.testing.assert_array_equal(corrected, [[0, 0, 4], [6, 16, 0]])


def test_saturated_pixel_metrics_are_restricted_to_ib4_inside_roi():
    maximum = np.array([[65535, 10], [65535, 1]], np.uint16)
    roi = np.ones((2, 2), bool)
    union = np.array([[1, 1], [0, 0]], bool)
    result = quantify_2d_union(maximum, union, roi, PhysicalCalibration(1, None, None))
    assert result.saturated_pixel_count == 1
    assert result.saturated_pixel_fraction == 0.5


def test_no_background_pixels_is_explicit_failure():
    with pytest.raises(ValueError, match="no valid background pixels"):
        quantify_2d_union(
            np.ones((2, 2), np.uint16),
            np.ones((2, 2), bool),
            np.ones((2, 2), bool),
            PhysicalCalibration(1, None, None),
        )


def test_empty_ib4_territory_is_explicit_failure():
    with pytest.raises(ValueError, match="no IB4-positive pixels"):
        quantify_2d_union(
            np.ones((2, 2), np.uint16),
            np.zeros((2, 2), bool),
            np.ones((2, 2), bool),
            PhysicalCalibration(1, None, None),
        )

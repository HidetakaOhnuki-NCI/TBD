from __future__ import annotations

import numpy as np
import pytest

from ib4mask.foxo1 import Foxo1Config, quantify_foxo1_stack
from ib4mask.stack_manifest import PhysicalCalibration


def _masks():
    nuclei = np.zeros((2, 8, 8), np.int32)
    nuclei[:, 3:5, 3:5] = 1
    ib4 = np.zeros_like(nuclei, bool)
    ib4[:, 2:6, 2:6] = True
    return nuclei, ib4


def test_compartments_are_disjoint_and_combined_is_union_with_correct_metrics():
    nuclei, ib4 = _masks()
    foxo1 = np.full(nuclei.shape, 100, np.uint16)
    foxo1[nuclei > 0] = 1000
    foxo1[ib4 & (nuclei == 0)] = 500
    result = quantify_foxo1_stack(
        foxo1, nuclei, ib4, PhysicalCalibration(0.5, 1.5, 0.0), Foxo1Config(background_percentile=50)
    )
    assert not np.any(result.nuclear_mask & result.cytoplasmic_mask)
    assert np.array_equal(result.combined_mask, result.nuclear_mask | result.cytoplasmic_mask)
    assert result.summary["nuclear_raw_mean"] == pytest.approx(1000)
    assert result.summary["cytoplasmic_raw_mean"] == pytest.approx(500)
    assert result.summary["background_intensity"] == pytest.approx(100)
    assert result.summary["nuclear_corrected_mean"] == pytest.approx(900)


def test_uint8_is_canonically_equivalent_to_uint16_times_257():
    nuclei, ib4 = _masks()
    image8 = np.full(nuclei.shape, 3, np.uint8)
    image16 = image8.astype(np.uint16) * 257
    a = quantify_foxo1_stack(image8, nuclei, ib4, PhysicalCalibration(1, 2, 0))
    b = quantify_foxo1_stack(image16, nuclei, ib4, PhysicalCalibration(1, 2, 0))
    assert a.summary["combined_raw_integrated"] == b.summary["combined_raw_integrated"]


def test_3d_volume_and_unassigned_ib4_are_preserved():
    nuclei = np.zeros((2, 20, 20), np.int32)
    nuclei[:, 2:4, 2:4] = 1
    ib4 = np.ones_like(nuclei, bool)
    foxo1 = np.full_like(nuclei, 10, np.uint16)
    result = quantify_foxo1_stack(
        foxo1,
        nuclei,
        ib4,
        PhysicalCalibration(0.5, 2.0, 0.0),
        Foxo1Config(max_cell_assignment_um=2.0),
    )
    assert result.summary["nuclear_volume_um3"] == pytest.approx(8 * 0.5 * 0.5 * 2.0)
    assert result.unassigned_ib4_count > 0
    assert result.estimated_cells[0]["estimated_cell_boundary"] is True


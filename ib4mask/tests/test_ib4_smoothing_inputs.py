from __future__ import annotations

import csv

import numpy as np
import pytest

from ib4mask.ib4_smoothing import posterior_from_gmm
from ib4mask.ib4_smoothing_inputs import (
    SavedIb4Gmm,
    load_saved_ib4_gmms,
    write_ib4_positive_probability,
)
from ib4mask.normalize import normalize_values


def _row(name: str) -> dict[str, str]:
    return {
        "input_name": name,
        "clip_low": "0",
        "clip_high": "4",
        "background_location": "1",
        "background_scale": "0.5",
        "valid_pixel_count": "30",
        "fit_sample_count": "20",
        "background_mean": "-1",
        "weak_ib4_positive_mean": "1",
        "strong_ib4_positive_mean": "3",
        "background_variance": "1",
        "weak_ib4_positive_variance": "1.5",
        "strong_ib4_positive_variance": "2",
        "background_weight": "0.5",
        "weak_ib4_positive_weight": "0.3",
        "strong_ib4_positive_weight": "0.2",
    }


def test_saved_gmm_adapter_writes_weak_plus_strong_probability_in_tiles():
    saved = SavedIb4Gmm.from_csv_row(_row("R_z00_ch02.tif"))
    values = np.arange(30, dtype=np.uint16).reshape(5, 6)
    actual = np.empty(values.shape, np.float32)

    returned = write_ib4_positive_probability(values, saved, actual, tile_size=3)

    normalized = normalize_values(values, saved.normalization)
    expected = posterior_from_gmm(
        normalized,
        {"center": 0.0, "scale": 1.0},
        saved.components,
    )[..., 1:].sum(axis=-1)
    assert returned is actual
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_probability_writer_reports_each_completed_tile():
    saved = SavedIb4Gmm.from_csv_row(_row("R_z00_ch02.tif"))
    values = np.arange(30, dtype=np.uint16).reshape(5, 6)
    actual = np.empty(values.shape, np.float32)
    events = []

    write_ib4_positive_probability(
        values,
        saved,
        actual,
        tile_size=3,
        progress_callback=lambda completed, total: events.append((completed, total)),
    )

    assert events == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_saved_gmm_loader_rejects_duplicate_input_names(tmp_path):
    path = tmp_path / "per_retina_GMM_summary.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_row("x").keys()))
        writer.writeheader()
        writer.writerows([_row("R_z00_ch02.tif"), _row("R_z00_ch02.tif")])

    with pytest.raises(ValueError, match="duplicate saved GMM"):
        load_saved_ib4_gmms(path)


def test_saved_gmm_rejects_nonpositive_background_scale():
    row = _row("R_z00_ch02.tif")
    row["background_scale"] = "0"
    with pytest.raises(ValueError, match="background scale"):
        SavedIb4Gmm.from_csv_row(row)

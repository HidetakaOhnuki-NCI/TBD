from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from ib4mask.foxo1_gmm import (
    fit_foxo1_gmm,
    quantify_foxo1_positive,
    quantify_with_threshold,
    write_foxo1_histogram_artifacts,
)
from ib4mask.stack_manifest import PhysicalCalibration


def _three_component_values() -> np.ndarray:
    rng = np.random.default_rng(17)
    return np.expm1(
        np.concatenate(
            [rng.normal(1, 0.08, 4000), rng.normal(2, 0.08, 3000), rng.normal(3, 0.08, 2000)]
        )
    ).astype(np.float32)


def test_gmm_orders_components_and_uses_middle_strong_boundary():
    result = fit_foxo1_gmm(_three_component_values(), "R")
    assert result.log_means[0] < result.log_means[1] < result.log_means[2]
    assert result.log_means[1] < result.log_threshold < result.log_means[2]
    assert result.linear_threshold == pytest.approx(np.expm1(result.log_threshold))
    assert result.converged is True


def test_gmm_is_deterministic_for_same_retina():
    values = _three_component_values()
    first = fit_foxo1_gmm(values, "R", sample_cap=500)
    second = fit_foxo1_gmm(values, "R", sample_cap=500)
    assert first.to_dict() == second.to_dict()


def test_positive_metrics_use_only_thresholded_ib4_territory():
    image = np.array([[0, 2, 8], [1, 9, 10]], np.float32)
    territory = np.array([[0, 1, 1], [0, 1, 1]], bool)
    metrics, mask = quantify_with_threshold(image, territory, xy_um=0.5, threshold=8.5)
    assert metrics.foxo1_positive_pixel_count == 2
    assert metrics.foxo1_positive_area_um2 == pytest.approx(0.5)
    assert metrics.foxo1_positive_integrated_intensity == pytest.approx(19.0)
    assert metrics.foxo1_positive_ib4_fraction == pytest.approx(0.5)
    np.testing.assert_array_equal(mask, np.array([[0, 0, 0], [0, 1, 1]], bool))


def test_quantification_uses_fitted_linear_threshold():
    values = _three_component_values()
    image = values[:100].reshape(10, 10)
    fitted = fit_foxo1_gmm(values, "R")
    metrics, mask = quantify_foxo1_positive(
        image,
        np.ones_like(image, bool),
        PhysicalCalibration(0.5, 1.0, None),
        fitted,
    )
    assert metrics.foxo1_threshold == pytest.approx(fitted.linear_threshold)
    assert np.array_equal(mask, image >= fitted.linear_threshold)


def test_histogram_png_csv_json_share_threshold_and_bins(tmp_path):
    values = _three_component_values()
    fitted = fit_foxo1_gmm(values, "R")
    artifacts = write_foxo1_histogram_artifacts(values, fitted, tmp_path, "R", bins=32)
    assert artifacts.png_path.is_file()
    with artifacts.csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    assert len(rows) == 32
    assert len(payload["bins"]) == 32
    assert payload["linear_threshold"] == pytest.approx(fitted.linear_threshold)
    assert payload["plot_panels"] == ["linear_intensity", "log1p_gmm"]
    assert float(rows[0]["linear_threshold"]) == pytest.approx(fitted.linear_threshold)
    assert sum(int(row["count"]) for row in rows) == values.size

import json
from pathlib import Path

import numpy as np
import tifffile

from ib4mask.artifacts import DEBRIS, IRIS, UNCERTAIN
from ib4mask.config import MaskConfig
from ib4mask.qc import (
    DEBRIS_RED,
    IRIS_YELLOW,
    UNCERTAIN_BLUE,
    VESSEL_GREEN,
    build_qc_row,
    make_overlay,
    write_artifact_tiff,
    write_gmm_json,
    write_mask_tiff,
    write_qc_overlay,
    write_run_config,
)


def test_mask_output_is_imagej_compatible_uint8(tmp_path: Path) -> None:
    path = tmp_path / "mask.tif"

    write_mask_tiff(path, np.array([[False, True]], dtype=bool))

    image = tifffile.imread(path)
    assert image.dtype == np.uint8
    assert set(np.unique(image)) == {0, 255}


def test_artifact_output_preserves_labels(tmp_path: Path) -> None:
    path = tmp_path / "artifact.tif"
    labels = np.array([[0, DEBRIS, IRIS, UNCERTAIN]], dtype=np.uint8)

    write_artifact_tiff(path, labels)

    assert np.array_equal(tifffile.imread(path), labels)


def test_overlay_color_code() -> None:
    source = np.zeros((2, 2), np.uint16)
    mask = np.array([[True, False], [False, False]])
    artifacts = np.array([[0, DEBRIS], [IRIS, UNCERTAIN]], np.uint8)

    overlay = make_overlay(source, mask, artifacts)

    assert tuple(overlay[0, 0]) == VESSEL_GREEN
    assert tuple(overlay[0, 1]) == DEBRIS_RED
    assert tuple(overlay[1, 0]) == IRIS_YELLOW
    assert tuple(overlay[1, 1]) == UNCERTAIN_BLUE


def test_qc_overlay_writer_preserves_shape_and_colors(tmp_path: Path) -> None:
    path = tmp_path / "overlay.tif"
    source = np.zeros((4, 5), np.uint16)
    mask = np.zeros(source.shape, bool)
    mask[1, 1] = True
    artifacts = np.zeros(source.shape, np.uint8)
    artifacts[2, 3] = DEBRIS

    write_qc_overlay(path, source, mask, artifacts, tile_size=2)

    overlay = tifffile.imread(path)
    assert overlay.shape == (4, 5, 3)
    assert tuple(overlay[1, 1]) == VESSEL_GREEN
    assert tuple(overlay[2, 3]) == DEBRIS_RED


def test_qc_row_flags_uncertain_and_bad_gmm_weight() -> None:
    row = build_qc_row(
        input_name="sample_ch02.tif",
        shape=(100, 100),
        pixel_size_um=0.361103,
        metrics={"mask_pixels": 1000, "uncertain_pixels": 10, "low_confidence_pixels": 0},
        gmm_diagnostics={"converged": True, "background_has_largest_weight": False},
        elapsed_seconds=1.25,
        error="",
    )

    assert row["needs_review"] == 1
    assert row["ib4_fraction"] == 0.1


def test_json_writers_are_reproducible_records(tmp_path: Path) -> None:
    gmm_path = tmp_path / "sample_GMM.json"
    run_path = tmp_path / "run_config.json"

    write_gmm_json(gmm_path, {"clip_low": 1.0, "clip_high": 100.0})
    write_run_config(run_path, MaskConfig(), ["--workers", "1"], tmp_path, tmp_path / "out")

    assert json.loads(gmm_path.read_text(encoding="utf-8"))["clip_high"] == 100.0
    run = json.loads(run_path.read_text(encoding="utf-8"))
    assert run["config"]["gmm_random_state"] == 17
    assert run["arguments"] == ["--workers", "1"]

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from ib4mask.io import load_analysis_image, to_analysis_uint16
from ib4mask.project import (
    all_selected_complete,
    create_or_load_project,
    save_project,
    set_annotation_status,
    set_selection,
    validate_project_inputs,
)


def test_uint8_is_expanded_across_full_uint16_range():
    image = np.array([[0, 1, 128, 255]], dtype=np.uint8)
    converted = to_analysis_uint16(image)
    assert converted.dtype == np.uint16
    assert converted.tolist() == [[0, 257, 32896, 65535]]


def test_native_uint16_values_are_preserved_without_copy():
    image = np.array([[0, 257, 32896, 65535]], dtype=np.uint16)
    converted = to_analysis_uint16(image)
    assert converted is image
    assert np.array_equal(converted, image)


def test_unsupported_image_dtype_is_rejected():
    with pytest.raises(TypeError, match="uint8 or uint16"):
        to_analysis_uint16(np.zeros((2, 2), dtype=np.float32))


def test_load_analysis_image_applies_canonical_conversion(tmp_path):
    path = tmp_path / "sample_ch02.tif"
    tifffile.imwrite(path, np.array([[0, 255]], dtype=np.uint8))
    loaded = load_analysis_image(path)
    assert loaded.dtype == np.uint16
    assert loaded.tolist() == [[0, 65535]]


def _write_inputs(root: Path) -> None:
    tifffile.imwrite(root / "b_ch02.tif", np.zeros((4, 5), dtype=np.uint8))
    tifffile.imwrite(root / "a_ch02.tif", np.zeros((3, 6), dtype=np.uint16))


def test_project_manifest_persists_selection_and_annotation_state(tmp_path):
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "project"
    inputs.mkdir()
    _write_inputs(inputs)

    project = create_or_load_project(inputs, outputs)
    assert [item.name for item in project.images] == ["a_ch02.tif", "b_ch02.tif"]
    assert [item.source_dtype for item in project.images] == ["uint16", "uint8"]
    assert all(item.selected for item in project.images)

    first = project.images[0].image_id
    second = project.images[1].image_id
    set_selection(project, second, False)
    set_annotation_status(project, first, "complete")
    save_project(project)

    reloaded = create_or_load_project(inputs, outputs)
    assert reloaded.image(first).annotation_status == "complete"
    assert not reloaded.image(second).selected
    assert all_selected_complete(reloaded)


def test_project_manifest_is_valid_json_after_atomic_save(tmp_path):
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "project"
    inputs.mkdir()
    _write_inputs(inputs)
    project = create_or_load_project(inputs, outputs)
    save_project(project)
    payload = json.loads((outputs / "project.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert len(payload["images"]) == 2


def test_changed_input_is_detected_before_annotation_reuse(tmp_path):
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "project"
    inputs.mkdir()
    _write_inputs(inputs)
    project = create_or_load_project(inputs, outputs)
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((7, 7), dtype=np.uint16))
    with pytest.raises(ValueError, match="changed since project creation"):
        validate_project_inputs(project)


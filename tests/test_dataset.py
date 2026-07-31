import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retina_vessel_density.dataset import analyze_dataset, load_annotations, validate_pairs


def write_image(path):
    array = np.zeros((12, 12, 4), dtype=np.uint8)
    array[:, :, 3] = 255
    array[2:10, 2:10, 2] = 120
    array[4:8, 4:8, 0] = 200
    Image.fromarray(array, "RGBA").save(path)


def write_annotation(path, image="example.png", documentation_only=False):
    path.write_text(
        json.dumps(
            {
                "image": image,
                "center_x": 6,
                "center_y": 6,
                "retina_r": 5,
                "px_per_mm": 10,
                "group": "Example A",
                "documentation_only": documentation_only,
            }
        ),
        encoding="utf-8",
    )


def test_validate_pairs_accepts_one_clean_pair(tmp_path):
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    write_image(images / "example.png")
    write_annotation(annotations / "example.json")

    pairs = validate_pairs(images, annotations)

    assert [(p[0].name, p[1].image) for p in pairs] == [("example.png", "example.png")]


def test_validate_pairs_rejects_documentation_only_image(tmp_path):
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    write_image(images / "example.png")
    write_annotation(annotations / "example.json", documentation_only=True)

    with pytest.raises(ValueError, match="Documentation-only"):
        validate_pairs(images, annotations)


def test_load_annotations_rejects_duplicate_targets(tmp_path):
    write_annotation(tmp_path / "one.json")
    write_annotation(tmp_path / "two.json")

    with pytest.raises(ValueError, match="Duplicate"):
        load_annotations(tmp_path)


def test_analyze_dataset_writes_ten_rows(tmp_path):
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    write_image(images / "example.png")
    write_annotation(annotations / "example.json")
    output = tmp_path / "results.csv"

    frame = analyze_dataset(images, annotations, output)

    assert len(frame) == 10
    assert output.exists()
    saved = pd.read_csv(output)
    assert saved["group"].unique().tolist() == ["Example A"]


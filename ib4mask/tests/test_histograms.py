from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import tifffile

from ib4mask.annotations import annotation_paths
from ib4mask.config import MaskConfig
from ib4mask.gmm import fit_per_image_gmm
from ib4mask.normalize import fit_normalization, normalize_values
from ib4mask.project import create_or_load_project


def test_histogram_artifacts_are_written_individually_with_per_image_gmms(tmp_path):
    from ib4mask.histograms import write_per_image_histograms

    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    image8 = np.tile(np.arange(16, dtype=np.uint8), (16, 1))
    image16 = image8.astype(np.uint16) * 257
    tifffile.imwrite(inputs / "retina8_ch02.tif", image8)
    tifffile.imwrite(inputs / "retina16_ch02.tif", image16)
    project = create_or_load_project(inputs, project_dir)
    valid = np.ones((16, 16), dtype=np.uint8) * 255
    valid[:, :2] = 0
    stats_by_name = {}
    normalized_samples = {}
    for item in project.images:
        paths = annotation_paths(item.name, project_dir / "annotations")
        paths.valid_roi.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(paths.valid_roi, valid)
        source = tifffile.imread(item.path)
        stats_by_name[item.name] = fit_normalization(source, valid != 0)
        normalized_samples[item.name] = normalize_values(
            source,
            stats_by_name[item.name],
        )[valid != 0]
    models = {
        name: fit_per_image_gmm(sample, name, sample_cap=1000)
        for name, sample in normalized_samples.items()
    }

    artifacts = write_per_image_histograms(
        project,
        stats_by_name,
        models,
        MaskConfig(tile_size=64, overlap=8),
        bins=16,
    )

    assert len(artifacts) == 2
    assert {artifact.input_name for artifact in artifacts} == {
        "retina8_ch02.tif",
        "retina16_ch02.tif",
    }
    raw_by_image = {}
    for artifact in artifacts:
        assert artifact.png_path.parent == project_dir / "results" / "histograms"
        assert artifact.png_path.exists()
        assert artifact.csv_path.exists()
        assert artifact.json_path.exists()
        metadata = json.loads(artifact.json_path.read_text(encoding="utf-8"))
        assert metadata["input_name"] == artifact.input_name
        assert metadata["x_scale"] == "linear"
        assert metadata["y_scale"] == "linear"
        assert metadata["y_measure"] == "relative_frequency"
        assert metadata["raw_range"] == [0.0, 65536.0]
        assert metadata["horizontal_grid"] is False
        assert [component["role"] for component in metadata["gmm_components"]] == [
            "background",
            "weak_ib4_positive",
            "strong_ib4_positive",
        ]
        assert metadata["ib4_positive_threshold"] == pytest.approx(artifact.threshold)
        with artifact.csv_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        assert {row["input_name"] for row in rows} == {artifact.input_name}
        for scale in ["raw", "normalized"]:
            frequencies = [
                float(row["relative_frequency"])
                for row in rows
                if row["scale"] == scale
            ]
            assert sum(frequencies) == pytest.approx(1.0)
        raw_by_image[artifact.input_name] = [
            float(row["relative_frequency"])
            for row in rows
            if row["scale"] == "raw"
        ]
    assert raw_by_image["retina8_ch02.tif"] == pytest.approx(
        raw_by_image["retina16_ch02.tif"]
    )

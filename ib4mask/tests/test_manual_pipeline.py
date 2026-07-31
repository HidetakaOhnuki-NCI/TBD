from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from ib4mask.annotations import AnnotationDocument, Stroke, annotation_paths, rasterize_annotation, save_annotation
from ib4mask.config import MaskConfig
from ib4mask.manual_pipeline import run_per_retina_analysis
from ib4mask.project import create_or_load_project, save_project


def _synthetic_uint8() -> np.ndarray:
    rng = np.random.default_rng(23)
    image = np.clip(rng.normal(20, 3, (80, 100)), 1, 250).astype(np.uint8)
    image[20:60, 45:52] = np.clip(rng.normal(100, 5, (40, 7)), 1, 250).astype(np.uint8)
    image[35:42, 20:80] = np.clip(rng.normal(210, 5, (7, 60)), 1, 250).astype(np.uint8)
    return image


def _complete_annotations(project) -> None:
    annotation_dir = Path(project.project_dir) / "annotations"
    for item in project.images:
        document = AnnotationDocument(
            image_id=item.image_id,
            image_width=item.width,
            image_height=item.height,
            input_size=item.size,
            input_mtime_ns=item.mtime_ns,
            strokes=[
                Stroke(layer="retina", mode="paint", width=70, points=[[15, 40], [85, 40]]),
                Stroke(layer="exclude", mode="paint", width=10, points=[[50, 35], [50, 45]]),
            ],
            complete=True,
        )
        paths = annotation_paths(item.name, annotation_dir)
        save_annotation(paths.annotation_json, document)
        rasterize_annotation(document, annotation_dir, item.name, tile_size=32)
        item.annotation_status = "complete"
    save_project(project)


def test_per_retina_analysis_generates_equal_masks_and_individual_outputs_for_equivalent_inputs(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    image8 = _synthetic_uint8()
    tifffile.imwrite(inputs / "a8_ch02.tif", image8)
    tifffile.imwrite(inputs / "b16_ch02.tif", image8.astype(np.uint16) * 257)
    project = create_or_load_project(inputs, project_dir)
    _complete_annotations(project)

    result = run_per_retina_analysis(
        project,
        MaskConfig(
            max_workers=1,
            tile_size=64,
            overlap=8,
            normalization_fit_sample_size=3000,
            global_samples_per_image=2000,
        ),
        overwrite=False,
    )

    assert result.gmm_summary_path.exists()
    assert result.histogram_dir == project_dir / "results" / "histograms"
    assert result.normalization_summary_path.exists()
    assert result.qc_summary_path.exists()
    assert len(list(result.histogram_dir.glob("*_IB4_intensity_histogram.png"))) == 2
    assert len(list(result.histogram_dir.glob("*_IB4_intensity_histogram.csv"))) == 2
    assert len(list(result.histogram_dir.glob("*_IB4_intensity_histogram.json"))) == 2
    mask8 = tifffile.imread(project_dir / "results" / "a8_IB4_mask.tif")
    mask16 = tifffile.imread(project_dir / "results" / "b16_IB4_mask.tif")
    assert np.array_equal(mask8, mask16)
    assert mask8.dtype == np.uint8
    assert set(np.unique(mask8)) <= {0, 255}
    assert (project_dir / "results" / "a8_QC_overlay.png").exists()
    assert (project_dir / "results" / "b16_QC_overlay.png").exists()
    original_mtime = (project_dir / "results" / "a8_IB4_mask.tif").stat().st_mtime_ns
    resumed = run_per_retina_analysis(
        project,
        MaskConfig(max_workers=1, tile_size=64, overlap=8, normalization_fit_sample_size=3000, global_samples_per_image=2000),
        overwrite=False,
    )
    assert resumed.successful_images == 2
    assert resumed.failed_images == 0
    assert (project_dir / "results" / "a8_IB4_mask.tif").stat().st_mtime_ns == original_mtime


def test_per_retina_analysis_reports_named_monotonic_progress(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", _synthetic_uint8())
    project = create_or_load_project(inputs, project_dir)
    _complete_annotations(project)
    events = []

    run_per_retina_analysis(
        project,
        MaskConfig(
            max_workers=1,
            tile_size=64,
            overlap=8,
            normalization_fit_sample_size=3000,
            global_samples_per_image=2000,
        ),
        progress_callback=lambda stage, completed, total, detail: events.append(
            (stage, completed, total, detail)
        ),
    )

    assert {event[0] for event in events} >= {
        "Normalizing images",
        "Fitting per-retina GMMs",
        "Building per-retina histograms",
        "Generating masks",
        "Finalizing results",
    }
    percentages = [completed / total for _, completed, total, _ in events]
    assert percentages == sorted(percentages)
    assert events[-1][1] == events[-1][2]


def test_manual_exclusion_and_roi_outside_are_hard_zero(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", _synthetic_uint8())
    project = create_or_load_project(inputs, project_dir)
    _complete_annotations(project)
    run_per_retina_analysis(
        project,
        MaskConfig(max_workers=1, tile_size=64, overlap=8, normalization_fit_sample_size=3000, global_samples_per_image=2000),
    )
    mask = tifffile.imread(project_dir / "results" / "sample_IB4_mask.tif")
    paths = annotation_paths("sample_ch02.tif", project_dir / "annotations")
    valid = tifffile.imread(paths.valid_roi) != 0
    excluded = tifffile.imread(paths.manual_exclude) != 0
    assert not mask[~valid].any()
    assert not mask[excluded].any()


def test_parallel_global_analysis_matches_equivalent_8_and_16_bit_inputs(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    image8 = _synthetic_uint8()
    tifffile.imwrite(inputs / "parallel8_ch02.tif", image8)
    tifffile.imwrite(inputs / "parallel16_ch02.tif", image8.astype(np.uint16) * 257)
    project = create_or_load_project(inputs, project_dir)
    _complete_annotations(project)
    result = run_per_retina_analysis(
        project,
        MaskConfig(max_workers=2, tile_size=64, overlap=8, normalization_fit_sample_size=3000, global_samples_per_image=2000),
    )
    assert result.successful_images == 2
    assert result.failed_images == 0
    mask8 = tifffile.imread(project_dir / "results" / "parallel8_IB4_mask.tif")
    mask16 = tifffile.imread(project_dir / "results" / "parallel16_IB4_mask.tif")
    assert np.array_equal(mask8, mask16)


def test_per_retina_analysis_removes_legacy_shared_artifacts_after_success(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", _synthetic_uint8())
    project = create_or_load_project(inputs, project_dir)
    _complete_annotations(project)
    legacy = [
        project_dir / "global_GMM.json",
        project_dir / "global_GMM_QC.png",
        project_dir / "IB4_intensity_histograms.png",
        project_dir / "IB4_intensity_histograms.csv",
        project_dir / "IB4_intensity_histograms.json",
    ]
    for path in legacy:
        path.write_bytes(b"legacy")

    run_per_retina_analysis(
        project,
        MaskConfig(max_workers=1, tile_size=64, overlap=8, normalization_fit_sample_size=3000, global_samples_per_image=2000),
    )

    assert all(not path.exists() for path in legacy)

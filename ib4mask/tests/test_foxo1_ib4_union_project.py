from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from ib4mask.annotations import annotation_paths
from ib4mask.foxo1_ib4_union_project import (
    Foxo1Ib4UnionConfig,
    config_hash,
    input_hash,
    inspect_foxo1_union_run,
    process_retina_union,
    resolve_retina_union_inputs,
    run_foxo1_ib4_union_project,
    validate_retina_output,
)
from ib4mask.foxo1_rolling_ball_project import (
    Foxo1RollingBallProjectConfig,
    inspect_foxo1_rolling_ball_run,
    process_rolling_ball_retina,
    run_foxo1_rolling_ball_project,
    validate_rolling_ball_retina_output,
)
from ib4mask.io import output_paths
from ib4mask.project import create_or_load_project, save_project


def _gmm_row(name: str) -> dict[str, str]:
    return {
        "input_name": name,
        "clip_low": "0",
        "clip_high": "10",
        "background_location": "0",
        "background_scale": "1",
        "valid_pixel_count": "24",
        "fit_sample_count": "24",
        "background_mean": "1.5",
        "weak_ib4_positive_mean": "8",
        "strong_ib4_positive_mean": "12",
        "background_variance": "1",
        "weak_ib4_positive_variance": "1",
        "strong_ib4_positive_variance": "1",
        "background_weight": "0.34",
        "weak_ib4_positive_weight": "0.33",
        "strong_ib4_positive_weight": "0.33",
    }


@pytest.fixture
def union_project(tmp_path):
    source = tmp_path / "source"
    project_dir = tmp_path / "project"
    metadata = source / "MetaData"
    annotations = project_dir / "annotations"
    results = project_dir / "results"
    for path in (source, metadata, annotations, results):
        path.mkdir(parents=True, exist_ok=True)
    shape = (4, 6)
    names = []
    for z in (0, 2, 4):
        for channel in ("00", "01", "02"):
            image = np.full(shape, z + int(channel) + 1, np.uint16)
            tifffile.imwrite(source / f"R_z{z:02d}_ch{channel}.tif", image)
        name = f"R_z{z:02d}_ch02.tif"
        names.append(name)
        tifffile.imwrite(annotation_paths(name, annotations).valid_roi, np.ones(shape, np.uint8) * 255)
        mask = np.zeros(shape, np.uint8)
        mask[1:3, z // 2 : z // 2 + 2] = 255
        tifffile.imwrite(output_paths(source / name, results).mask, mask)
    (metadata / "R_Properties.xml").write_text(
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Z" Voxel="1.0" Unit="um" Origin="0" /></Root>',
        encoding="utf-8",
    )
    with (project_dir / "per_retina_GMM_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_gmm_row(names[0])))
        writer.writeheader()
        writer.writerows([_gmm_row(name) for name in names])
    project = create_or_load_project(source, project_dir)
    return {"source": source, "project_dir": project_dir, "metadata": metadata, "project": project}


def test_resolver_orders_z_and_requires_matching_inputs(union_project):
    resolved = resolve_retina_union_inputs(
        union_project["project"],
        union_project["source"],
        union_project["metadata"],
        Foxo1Ib4UnionConfig(),
    )
    assert len(resolved) == 1
    assert resolved[0].retina_id == "R"
    assert [plane.z_index for plane in resolved[0].planes] == [0, 2, 4]
    assert [plane.ch01.name for plane in resolved[0].planes] == [
        "R_z00_ch01.tif",
        "R_z02_ch01.tif",
        "R_z04_ch01.tif",
    ]
    assert all(plane.ib4_mask.is_file() and plane.valid_roi.is_file() for plane in resolved[0].planes)


def test_resolver_reports_missing_original_ib4_mask(union_project):
    output_paths(
        union_project["source"] / "R_z02_ch02.tif",
        union_project["project_dir"] / "results",
    ).mask.unlink()
    with pytest.raises(FileNotFoundError, match="missing original IB4 mask"):
        resolve_retina_union_inputs(
            union_project["project"], union_project["source"], union_project["metadata"]
        )


def test_resolver_uses_mip_artifacts_when_raw_plane_masks_are_missing(tmp_path):
    source = tmp_path / "source"
    project_dir = tmp_path / "project"
    metadata = source / "MetaData"
    annotations = project_dir / "annotations"
    results = project_dir / "results"
    for path in (source, metadata, annotations, results):
        path.mkdir(parents=True, exist_ok=True)
    shape = (4, 6)
    raw_names = []
    for z in (0, 2, 4):
        for channel in ("00", "01", "02"):
            tifffile.imwrite(source / f"R_z{z:02d}_ch{channel}.tif", np.full(shape, z + int(channel) + 1, np.uint16))
        raw_names.append(f"R_z{z:02d}_ch02.tif")
        tifffile.imwrite(annotation_paths(raw_names[-1], annotations).valid_roi, np.ones(shape, np.uint8) * 255)
    mip_name = "R_mip_ch02.tif"
    tifffile.imwrite(annotation_paths(mip_name, annotations).valid_roi, np.ones(shape, np.uint8) * 255)
    tifffile.imwrite(output_paths(source / mip_name, results).mask, np.ones(shape, np.uint8) * 255)
    (metadata / "R_Properties.xml").write_text(
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Z" Voxel="1.0" Unit="um" Origin="0" /></Root>',
        encoding="utf-8",
    )
    with (project_dir / "per_retina_GMM_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_gmm_row(raw_names[0])))
        writer.writeheader()
        writer.writerows([_gmm_row(name) for name in raw_names])
    project = create_or_load_project(source, project_dir)
    project.images = [project.images[0]]
    project.images[0].name = mip_name
    project.images[0].path = str((project_dir / "mip_inputs" / mip_name).resolve())
    project.images[0].retina_group = "R_Merged"
    project.images[0].source_names = raw_names
    save_project(project)
    resolved = resolve_retina_union_inputs(project, source, metadata)
    assert [plane.z_index for plane in resolved[0].planes] == [0, 2, 4]
    assert all(plane.ib4_mask == output_paths(source / mip_name, results).mask for plane in resolved[0].planes)
    assert all(plane.valid_roi == annotation_paths(mip_name, annotations).valid_roi for plane in resolved[0].planes)


def test_resolver_accepts_per_plane_roi_differences_for_conservative_intersection(union_project):
    path = annotation_paths("R_z04_ch02.tif", union_project["project_dir"] / "annotations").valid_roi
    changed = tifffile.imread(path)
    changed[0, 0] = 0
    tifffile.imwrite(path, changed)
    resolved = resolve_retina_union_inputs(
        union_project["project"], union_project["source"], union_project["metadata"]
    )
    assert len(resolved[0].planes) == 3


def test_input_hash_is_stable_but_changes_with_source_fingerprint(union_project):
    first = resolve_retina_union_inputs(
        union_project["project"], union_project["source"], union_project["metadata"]
    )[0]
    assert input_hash(first) == input_hash(first)
    path = union_project["source"] / "R_z02_ch01.tif"
    tifffile.imwrite(path, tifffile.imread(path) + 1)
    second = resolve_retina_union_inputs(
        union_project["project"], union_project["source"], union_project["metadata"]
    )[0]
    assert input_hash(first) != input_hash(second)


def test_config_hash_changes_with_smoothing_parameter():
    first = Foxo1Ib4UnionConfig()
    second = replace(
        first,
        ib4=replace(first.ib4, smoothing_band_um=first.ib4.smoothing_band_um + 0.1),
    )
    assert config_hash(first) != config_hash(second)


def _resolved(union_project):
    return resolve_retina_union_inputs(
        union_project["project"], union_project["source"], union_project["metadata"]
    )[0]


def _tree_hash(root: Path, excluded: set[str]) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file() and not any(part in excluded for part in path.relative_to(root).parts)
    }


def test_process_retina_writes_valid_atomic_artifacts(union_project, tmp_path):
    output = tmp_path / "foxo1_ib4_union_quantification"
    result = process_retina_union(
        _resolved(union_project),
        output,
        Foxo1Ib4UnionConfig(probability_tile_size=2),
    )
    retina = result.output_dir
    assert result.status == "complete"
    mask = tifffile.imread(retina / "R_smooth_IB4_union_2D_mask.tif")
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    assert tifffile.imread(retina / "R_FOXO1_max_projection.tif").dtype == np.uint16
    assert tifffile.imread(retina / "R_FOXO1_background_corrected.tif").dtype == np.float32
    for name in (
        "R_FOXO1_IB4_union_QC.png",
        "R_quantification.json",
        "checksums.sha256",
        "SUCCESS",
    ):
        assert (retina / name).is_file()
    validated = validate_retina_output(retina, input_hash(_resolved(union_project)), config_hash(Foxo1Ib4UnionConfig(probability_tile_size=2)))
    assert validated["retina_id"] == "R"
    assert not (output / ".work" / "R").exists()


def test_process_retina_reports_detailed_monotonic_stages(union_project, tmp_path):
    events = []
    process_retina_union(
        _resolved(union_project),
        tmp_path / "out",
        Foxo1Ib4UnionConfig(probability_tile_size=2),
        progress_callback=lambda *event: events.append(event),
    )

    stages = [event[0] for event in events]
    for expected in (
        "Preparing Retina workspace",
        "Reading IB4 z plane",
        "Computing IB4 GMM probability tiles",
        "Smoothing IB4 mask",
        "Updating FOXO1 maximum projection",
        "Quantifying FOXO1",
        "Writing TIFF outputs",
        "Rendering QC image",
        "Validating Retina outputs",
        "Publishing Retina result",
    ):
        assert expected in stages
    assert [event[1] for event in events] == sorted(event[1] for event in events)
    assert events[-1][1:3] == (100, 100)


def test_measurement_roi_is_intersection_of_all_plane_rois(union_project, tmp_path):
    path = annotation_paths("R_z04_ch02.tif", union_project["project_dir"] / "annotations").valid_roi
    changed = tifffile.imread(path)
    changed[0, 0] = 0
    tifffile.imwrite(path, changed)
    result = process_retina_union(
        _resolved(union_project),
        tmp_path / "out",
        Foxo1Ib4UnionConfig(probability_tile_size=2),
    )
    assert result.quantification["valid_roi_pixel_count"] == 23
    assert result.quantification["measurement_roi_rule"] == "intersection of all per-z valid Retina ROIs"


def test_matching_output_is_skipped_and_changed_input_requires_overwrite(union_project, tmp_path):
    output = tmp_path / "out"
    config = Foxo1Ib4UnionConfig(probability_tile_size=2)
    first = process_retina_union(_resolved(union_project), output, config)
    second = process_retina_union(_resolved(union_project), output, config)
    assert first.status == "complete"
    assert second.status == "skipped"
    ch01 = union_project["source"] / "R_z02_ch01.tif"
    tifffile.imwrite(ch01, tifffile.imread(ch01) + 2)
    with pytest.raises(FileExistsError, match="overwrite"):
        process_retina_union(_resolved(union_project), output, config)
    replaced = process_retina_union(_resolved(union_project), output, config, overwrite=True)
    assert replaced.status == "complete"


def test_checksum_tampering_invalidates_retina_output(union_project, tmp_path):
    result = process_retina_union(_resolved(union_project), tmp_path / "out", Foxo1Ib4UnionConfig(probability_tile_size=2))
    (result.output_dir / "R_quantification.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_retina_output(result.output_dir)


def test_project_runner_rebuilds_aggregates_and_preserves_existing_artifacts(union_project):
    before = _tree_hash(union_project["project_dir"], {"foxo1_ib4_union_quantification"})
    progress = []
    result = run_foxo1_ib4_union_project(
        union_project["project"],
        union_project["source"],
        union_project["metadata"],
        config=Foxo1Ib4UnionConfig(probability_tile_size=2),
        progress_callback=lambda *args: progress.append(args),
    )
    assert result.retina_count == 1
    assert progress[0][0] == "Discovering Retina inputs"
    assert progress[0][1] == 0
    assert any(event[0] == "Computing IB4 GMM probability tiles" for event in progress)
    assert [event[1] for event in progress] == sorted(event[1] for event in progress)
    assert progress[-1][1:3] == (100, 100)
    assert (result.output_dir / "retina_summary.csv").is_file()
    assert (result.output_dir / "run_config.json").is_file()
    assert (result.output_dir / "input_checksums.csv").is_file()
    assert (result.output_dir / "SHA256SUMS.txt").is_file()
    state = json.loads((result.output_dir / "run_state.json").read_text(encoding="utf-8"))
    assert state["state"] == "complete"
    assert _tree_hash(union_project["project_dir"], {"foxo1_ib4_union_quantification"}) == before


def test_qc_failure_never_publishes_success(union_project, tmp_path, monkeypatch):
    import ib4mask.foxo1_ib4_union_project as module

    monkeypatch.setattr(module, "_write_qc_png", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("stop")))
    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="stop"):
        process_retina_union(_resolved(union_project), output, Foxo1Ib4UnionConfig(probability_tile_size=2))
    assert not (output / "retinas" / "R" / "SUCCESS").exists()


def test_insufficient_disk_space_fails_before_publication(union_project, tmp_path, monkeypatch):
    import ib4mask.foxo1_ib4_union_project as module

    disk_usage = type("DiskUsage", (), {"free": 1})()
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _path: disk_usage)
    output = tmp_path / "out"
    with pytest.raises(OSError, match="insufficient disk space"):
        process_retina_union(_resolved(union_project), output, Foxo1Ib4UnionConfig(probability_tile_size=2))
    assert not (output / "retinas" / "R" / "SUCCESS").exists()


def test_persisted_running_state_becomes_resumable_interrupted_state(tmp_path):
    output = tmp_path / "project" / "foxo1_ib4_union_quantification"
    output.mkdir(parents=True)
    (output / "run_state.json").write_text(
        json.dumps({"state": "running", "total_retinas": 3, "completed_retinas": ["R1"]}),
        encoding="utf-8",
    )
    status = inspect_foxo1_union_run(tmp_path / "project")
    assert status["state"] == "interrupted"
    assert status["progress"] == 33
    assert "resume" in status["detail"].lower()


def test_rolling_ball_project_writes_new_atomic_gmm_outputs_without_touching_old_root(
    union_project, monkeypatch
):
    import ib4mask.foxo1_rolling_ball_project as module

    def synthetic_correct(image, valid_roi, xy_um, config, workers=1, progress_callback=None):
        rows, columns = image.shape
        levels = np.resize(np.array([1, 5, 20], np.float32), columns)
        return np.broadcast_to(levels, (rows, columns)).copy()

    monkeypatch.setattr(module, "correct_foxo1_plane_cpu", synthetic_correct)
    old_root = union_project["project_dir"] / "foxo1_ib4_union_quantification"
    old_root.mkdir()
    sentinel = old_root / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    result = run_foxo1_rolling_ball_project(
        union_project["project"],
        union_project["source"],
        union_project["metadata"],
        config=Foxo1RollingBallProjectConfig(probability_tile_size=2, requested_workers=1),
    )
    retina = result.output_dir / "retinas" / "R"
    payload = validate_rolling_ball_retina_output(retina)
    assert payload["primary_metrics"] == [
        "foxo1_positive_area_um2",
        "foxo1_positive_integrated_intensity",
    ]
    for name in (
        "R_smooth_IB4_union_2D_mask.tif",
        "R_FOXO1_rolling_ball_normalized_max_projection.tif",
        "R_FOXO1_positive_mask.tif",
        "R_FOXO1_GMM_histogram.png",
        "R_FOXO1_GMM_histogram.csv",
        "R_FOXO1_GMM_histogram.json",
        "R_FOXO1_IB4_union_QC.png",
        "R_quantification.json",
        "checksums.sha256",
        "SUCCESS",
    ):
        assert (retina / name).is_file()
    assert (result.output_dir / "retina_summary.csv").is_file()
    assert sentinel.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("z_count", [1, 3, 5])
def test_rolling_ball_retina_accepts_representative_z_counts(
    union_project, tmp_path, monkeypatch, z_count
):
    import ib4mask.foxo1_rolling_ball_project as module

    def synthetic_correct(image, valid_roi, xy_um, config, workers=1, progress_callback=None):
        labels = np.indices(image.shape).sum(axis=0) % 3
        return np.choose(labels, np.array([1, 5, 20], np.float32)).astype(np.float32)

    monkeypatch.setattr(module, "correct_foxo1_plane_cpu", synthetic_correct)
    base = _resolved(union_project)
    inputs = replace(base, planes=tuple(base.planes[index % len(base.planes)] for index in range(z_count)))
    result = process_rolling_ball_retina(
        inputs,
        tmp_path / f"out-{z_count}",
        Foxo1RollingBallProjectConfig(probability_tile_size=2, requested_workers=1),
    )
    payload = validate_rolling_ball_retina_output(result.output_dir)
    assert payload["z_plane_count"] == z_count
    assert payload["projection"] == "maximum intensity after per-Z rolling-ball subtraction"


def test_rolling_ball_running_state_is_reported_as_interrupted(tmp_path):
    root = tmp_path / "project" / "foxo1_rolling_ball_gmm_quantification"
    root.mkdir(parents=True)
    (root / "run_state.json").write_text(
        json.dumps({"state": "running", "total_retinas": 2, "completed_retinas": ["R1"]}),
        encoding="utf-8",
    )
    status = inspect_foxo1_rolling_ball_run(tmp_path / "project")
    assert status["state"] == "interrupted"
    assert status["progress"] == 50


def test_complete_state_is_not_ready_without_valid_success_outputs(tmp_path):
    output = tmp_path / "project" / "foxo1_ib4_union_quantification"
    output.mkdir(parents=True)
    (output / "run_state.json").write_text(
        json.dumps({"state": "complete", "total_retinas": 1, "completed_retinas": ["R"]}),
        encoding="utf-8",
    )
    status = inspect_foxo1_union_run(tmp_path / "project")
    assert status["state"] == "incomplete"
    assert "invalid" in status["detail"].lower()

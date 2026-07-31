from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, fields
from pathlib import Path

import numpy as np
import pytest
import tifffile

import ib4mask.nucleus_pipeline as pipeline
from ib4mask.nucleus_pipeline import CandidatePipelineConfig
from ib4mask.project import AnnotationProject, ProjectImage
from ib4mask.stack_manifest import RetinaStack, discover_retina_stacks


@dataclass(frozen=True)
class SyntheticStack:
    stack: RetinaStack
    annotations: Path
    results: Path
    gmm_rows: dict[str, dict[str, str]]


def _write_metadata(path: Path) -> None:
    path.write_text(
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" /></Root>',
        encoding="utf-8",
    )


@pytest.fixture
def synthetic_stack(tmp_path: Path) -> SyntheticStack:
    source = tmp_path / "source"
    metadata = tmp_path / "metadata"
    annotations = tmp_path / "annotations"
    results = tmp_path / "results"
    for directory in (source, metadata, annotations, results):
        directory.mkdir()

    shape = (24, 24)
    dapi = np.empty(shape, np.uint16)
    dapi[:8] = 100
    dapi[8:16] = 800
    dapi[16:] = 2500
    ib4 = np.tile(np.linspace(0, 4095, shape[1], dtype=np.uint16), (shape[0], 1))
    for channel, image in (("00", dapi), ("01", np.zeros(shape, np.uint16)), ("02", ib4)):
        tifffile.imwrite(source / f"retina_test_z00_ch{channel}.tif", image)
    _write_metadata(metadata / "retina_test_Properties.xml")
    tifffile.imwrite(
        annotations / "retina_test_z00_valid_roi_mask.tif",
        np.ones(shape, np.uint8) * 255,
    )
    strong = np.zeros(shape, np.uint8)
    strong[:, 12] = 255
    tifffile.imwrite(results / "retina_test_z00_IB4_mask.tif", strong)
    stack = discover_retina_stacks(source, metadata)[0]
    name = stack.planes[0].ch02.name
    row = {
        "clip_low": "0",
        "clip_high": "4095",
        "background_location": "0",
        "background_scale": "1",
        "valid_pixel_count": str(np.prod(shape)),
        "fit_sample_count": str(np.prod(shape)),
        "background_mean": "-1",
        "weak_ib4_positive_mean": "0",
        "strong_ib4_positive_mean": "1",
        "background_variance": "1",
        "weak_ib4_positive_variance": "1",
        "strong_ib4_positive_variance": "1",
        "background_weight": "0.34",
        "weak_ib4_positive_weight": "0.33",
        "strong_ib4_positive_weight": "0.33",
    }
    return SyntheticStack(stack, annotations, results, {name: row})


def test_process_retina_stack_writes_only_retina_outputs(
    synthetic_stack: SyntheticStack, tmp_path: Path
) -> None:
    assert hasattr(pipeline, "process_retina_stack"), "one-Retina public API is missing"
    output = tmp_path / "task"
    result = pipeline.process_retina_stack(
        synthetic_stack.stack,
        synthetic_stack.annotations,
        synthetic_stack.results,
        synthetic_stack.gmm_rows,
        CandidatePipelineConfig(),
        output,
    )

    assert result.retina_id == synthetic_stack.stack.stack_id
    assert tuple(field.name for field in fields(result)) == (
        "retina_id",
        "feature_rows",
        "retina_state",
        "artifact_paths",
    )
    assert isinstance(result.feature_rows, tuple)
    assert isinstance(result.artifact_paths, tuple)
    with pytest.raises(FrozenInstanceError):
        result.retina_id = "changed"  # type: ignore[misc]
    assert not (output / "candidates" / "nuclei_features.csv").exists()
    assert not (output / "project.json").exists()
    assert sorted(path.name for path in (output / "masks").iterdir()) == [
        "retina_test_DAPI_nuclear_support.tif",
        "retina_test_nuclei_labels.tif",
        "retina_test_smooth_IB4_cytoplasm_mask.tif",
    ]
    assert set(result.artifact_paths) == {
        output / "masks" / "retina_test_smooth_IB4_cytoplasm_mask.tif",
        output / "masks" / "retina_test_nuclei_labels.tif",
        output / "masks" / "retina_test_DAPI_nuclear_support.tif",
        output / "qc" / "retina_test_nuclei_projection.png",
        output / "qc" / "retina_test_nuclei_z00.png",
    }
    assert all(path.is_file() for path in result.artifact_paths)
    assert not (output / ".work" / synthetic_stack.stack.stack_id).exists()


def test_process_retina_stack_reports_granular_stages(
    synthetic_stack: SyntheticStack, tmp_path: Path
) -> None:
    assert hasattr(pipeline, "process_retina_stack"), "one-Retina public API is missing"
    events: list[tuple[str, int, int, str]] = []
    pipeline.process_retina_stack(
        synthetic_stack.stack,
        synthetic_stack.annotations,
        synthetic_stack.results,
        synthetic_stack.gmm_rows,
        CandidatePipelineConfig(),
        tmp_path / "task-progress",
        lambda stage, completed, total, detail: events.append(
            (stage, completed, total, detail)
        ),
    )
    assert [stage for stage, _, _, _ in events] == [
        "IB4 probability",
        "IB4 smoothing",
        "DAPI GMM",
        "Watershed",
        "Z linking",
        "Skeleton",
        "Features",
        "QC",
        "Publish preparation",
    ]
    assert all(completed == total == 1 for _, completed, total, _ in events)
    assert all(detail == synthetic_stack.stack.stack_id for _, _, _, detail in events)


def test_process_retina_stack_retains_failed_work(
    synthetic_stack: SyntheticStack, tmp_path: Path
) -> None:
    assert hasattr(pipeline, "process_retina_stack"), "one-Retina public API is missing"
    synthetic_stack.results.joinpath("retina_test_z00_IB4_mask.tif").unlink()
    output = tmp_path / "task-failed"

    with pytest.raises(FileNotFoundError, match="missing original strong IB4 mask"):
        pipeline.process_retina_stack(
            synthetic_stack.stack,
            synthetic_stack.annotations,
            synthetic_stack.results,
            synthetic_stack.gmm_rows,
            CandidatePipelineConfig(),
            output,
        )

    assert (output / ".work" / synthetic_stack.stack.stack_id).is_dir()


def test_process_retina_stack_closes_dapi_when_next_source_open_fails(
    synthetic_stack: SyntheticStack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dapi = np.zeros((24, 24), np.uint16)
    closed: list[np.ndarray] = []
    call_count = 0

    def fail_after_dapi(path: Path) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return dapi
        raise OSError("source open failed")

    original_close = pipeline._close_memmap

    def track_close(array: np.ndarray) -> None:
        closed.append(array)
        original_close(array)

    monkeypatch.setattr(pipeline, "_open_tiff", fail_after_dapi)
    monkeypatch.setattr(pipeline, "_close_memmap", track_close)

    with pytest.raises(OSError, match="source open failed"):
        pipeline.process_retina_stack(
            synthetic_stack.stack,
            synthetic_stack.annotations,
            synthetic_stack.results,
            synthetic_stack.gmm_rows,
            CandidatePipelineConfig(),
            tmp_path / "task-source-failure",
        )

    assert any(array is dapi for array in closed)


@pytest.mark.parametrize("failure_at", [2, 3])
def test_process_retina_stack_closes_partial_work_allocations(
    synthetic_stack: SyntheticStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_at: int,
) -> None:
    original_work_memmap = pipeline._work_memmap
    created: list[np.memmap] = []
    call_count = 0

    def fail_allocation(path: Path, shape: tuple[int, ...], dtype: np.dtype | type) -> np.memmap:
        nonlocal call_count
        call_count += 1
        if call_count == failure_at:
            raise OSError("work allocation failed")
        array = original_work_memmap(path, shape, dtype)
        created.append(array)
        return array

    monkeypatch.setattr(pipeline, "_work_memmap", fail_allocation)
    output = tmp_path / f"task-allocation-{failure_at}"

    with pytest.raises(OSError, match="work allocation failed"):
        pipeline.process_retina_stack(
            synthetic_stack.stack,
            synthetic_stack.annotations,
            synthetic_stack.results,
            synthetic_stack.gmm_rows,
            CandidatePipelineConfig(),
            output,
        )

    assert created
    assert all(array._mmap.closed for array in created)
    assert (output / ".work" / synthetic_stack.stack.stack_id).is_dir()


def test_process_retina_stack_callback_failure_closes_work_and_retains_directory(
    synthetic_stack: SyntheticStack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_work_memmap = pipeline._work_memmap
    created: list[np.memmap] = []

    def track_work(path: Path, shape: tuple[int, ...], dtype: np.dtype | type) -> np.memmap:
        array = original_work_memmap(path, shape, dtype)
        created.append(array)
        return array

    def fail_progress(stage: str, completed: int, total: int, detail: str) -> None:
        raise RuntimeError("progress failed")

    monkeypatch.setattr(pipeline, "_work_memmap", track_work)
    output = tmp_path / "task-callback-failure"

    with pytest.raises(RuntimeError, match="progress failed"):
        pipeline.process_retina_stack(
            synthetic_stack.stack,
            synthetic_stack.annotations,
            synthetic_stack.results,
            synthetic_stack.gmm_rows,
            CandidatePipelineConfig(),
            output,
            fail_progress,
        )

    assert created
    assert all(array._mmap.closed for array in created)
    assert (output / ".work" / synthetic_stack.stack.stack_id).is_dir()


def test_prepare_nucleus_candidates_preserves_legacy_progress_sequence(
    synthetic_stack: SyntheticStack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "legacy-project"
    project_root.mkdir()
    plane = synthetic_stack.stack.planes[0]
    project = AnnotationProject(
        input_dir=str(plane.ch02.parent),
        project_dir=str(project_root),
        images=[
            ProjectImage(
                image_id="retina-test",
                name=plane.ch02.name,
                path=str(plane.ch02),
                height=plane.height,
                width=plane.width,
                source_dtype=plane.dtype,
                size=plane.fingerprints[2].size,
                mtime_ns=plane.fingerprints[2].mtime_ns,
                selected=True,
            )
        ],
    )
    internal_callbacks: list[object] = []

    def fake_process(
        stack: RetinaStack,
        annotation_dir: Path,
        result_dir: Path,
        gmm_rows: dict[str, dict[str, str]],
        config: CandidatePipelineConfig,
        output_dir: Path,
        progress_callback: object = None,
    ) -> pipeline.RetinaCandidateResult:
        internal_callbacks.append(progress_callback)
        if callable(progress_callback):
            progress_callback("internal stage", 1, 1, stack.stack_id)
        return pipeline.RetinaCandidateResult(stack.stack_id, (), {"stack_id": stack.stack_id}, ())

    monkeypatch.setattr(pipeline, "discover_retina_stacks", lambda *args: [synthetic_stack.stack])
    monkeypatch.setattr(pipeline, "_csv_index", lambda path: synthetic_stack.gmm_rows)
    monkeypatch.setattr(pipeline, "process_retina_stack", fake_process)
    events: list[tuple[str, int, int, str]] = []

    with pytest.warns(DeprecationWarning):
        pipeline.prepare_nucleus_candidates(
            project,
            plane.ch02.parent,
            synthetic_stack.stack.metadata_path.parent,
            progress_callback=lambda stage, completed, total, detail: events.append(
                (stage, completed, total, detail)
            ),
        )

    assert internal_callbacks == [None]
    assert events == [
        ("Preparing endothelial nuclei", 0, 1, synthetic_stack.stack.stack_id),
        ("Preparing endothelial nuclei", 1, 1, "Complete"),
    ]

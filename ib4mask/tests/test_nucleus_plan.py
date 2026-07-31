from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from ib4mask.cli import main
from ib4mask.nucleus_manifest import load_manifest
from ib4mask.nucleus_plan import (
    PlanValidationError,
    create_nucleus_plan,
    estimate_task_resources,
)
from ib4mask.stack_manifest import discover_retina_stacks


def _write_tiff(path: Path, shape: tuple[int, int] = (4, 5)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint16))


def _write_metadata(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" /></Root>',
        encoding="utf-8",
    )


class PortableProject:
    def __init__(self, root: Path) -> None:
        self.input_dir = root / "source"
        self.metadata_dir = root / "metadata"
        self.project_inputs_dir = root / "project_inputs"
        self.run_dir = root / "portable_run"
        self.names = ["retina_001_z00_ch02.tif", "retina_002_z00_ch02.tif"]
        for retina in ("retina_001", "retina_002"):
            for channel in ("00", "01", "02"):
                _write_tiff(self.input_dir / f"{retina}_z00_ch{channel}.tif")
            _write_metadata(self.metadata_dir / f"{retina}_Properties.xml")
            _write_tiff(self.project_inputs_dir / "annotations" / f"{retina}_z00_valid_roi_mask.tif")
            _write_tiff(self.project_inputs_dir / "results" / f"{retina}_z00_IB4_mask.tif")
        self._write_project(self.names)
        self._write_gmm(self.names)

    @property
    def paths(self) -> dict[str, Path]:
        return {
            "input_dir": self.input_dir,
            "metadata_dir": self.metadata_dir,
            "project_inputs_dir": self.project_inputs_dir,
            "run_dir": self.run_dir,
        }

    def _write_project(self, selected: list[str]) -> None:
        self.project_inputs_dir.mkdir(parents=True, exist_ok=True)
        images = []
        for index, name in enumerate(self.names):
            images.append(
                {
                    "image_id": f"image-{index}",
                    "name": name,
                    "path": f"Z:/ignored/private/source/{name}",
                    "height": 999,
                    "width": 999,
                    "source_dtype": "uint8",
                    "size": 1,
                    "mtime_ns": 1,
                    "selected": name in selected,
                    "annotation_status": "complete",
                }
            )
        (self.project_inputs_dir / "project.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "input_dir": "Z:/ignored/private/source",
                    "project_dir": "Z:/ignored/private/project",
                    "images": images,
                }
            ),
            encoding="utf-8",
        )

    def _write_gmm(self, names: list[str]) -> None:
        with (self.project_inputs_dir / "per_retina_GMM_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=["input_name", "clip_low"])
            writer.writeheader()
            for name in names:
                writer.writerow({"input_name": name, "clip_low": "0"})

    def remove_gmm_row(self, name: str) -> None:
        self._write_gmm([item for item in self.names if item != name])


@pytest.fixture
def portable_project(tmp_path: Path) -> PortableProject:
    return PortableProject(tmp_path)


def test_plan_selects_project_images_and_writes_relative_manifest(portable_project: PortableProject):
    path = create_nucleus_plan(**portable_project.paths)
    manifest = load_manifest(path)
    assert [task.retina_id for task in manifest.tasks] == ["retina_001", "retina_002"]
    assert all(not Path(value).is_absolute() for task in manifest.tasks for value in task.ch00)
    assert all("ignored" not in value for task in manifest.tasks for value in task.ch02)
    assert all("\\" not in value for task in manifest.tasks for value in task.ch00)
    identities = {item["path"] for item in manifest.tasks[0].input_fingerprints}
    assert "project_inputs/per_retina_GMM_summary.csv" in identities
    assert "project_inputs/project.json" not in identities


def test_plan_fails_when_saved_gmm_row_is_missing(portable_project: PortableProject):
    portable_project.remove_gmm_row("retina_002_z00_ch02.tif")
    with pytest.raises(PlanValidationError, match="GMM.*retina_002"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_rejects_duplicate_saved_gmm_rows(portable_project: PortableProject):
    duplicate = "retina_002_z00_ch02.tif"
    with (portable_project.project_inputs_dir / "per_retina_GMM_summary.csv").open(
        "a", encoding="utf-8", newline=""
    ) as stream:
        csv.writer(stream).writerow([duplicate, "0"])
    with pytest.raises(PlanValidationError, match=f"duplicate GMM.*{duplicate}"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_fails_when_channel_is_missing(portable_project: PortableProject):
    (portable_project.input_dir / "retina_002_z00_ch01.tif").unlink()
    with pytest.raises(PlanValidationError, match="missing ch01.*retina_002"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_ignores_incomplete_unselected_stack(portable_project: PortableProject):
    _write_tiff(portable_project.input_dir / "retina_unused_z00_ch00.tif")
    _write_tiff(portable_project.input_dir / "retina_unused_z00_ch02.tif")
    path = create_nucleus_plan(**portable_project.paths)
    assert [task.retina_id for task in load_manifest(path).tasks] == ["retina_001", "retina_002"]


def test_plan_fails_when_metadata_is_ambiguous(portable_project: PortableProject):
    (portable_project.metadata_dir / "retina_002_Properties.xml").rename(
        portable_project.metadata_dir / "retina_002_a_Properties.xml"
    )
    _write_metadata(portable_project.metadata_dir / "retina_002_b_Properties.xml")
    with pytest.raises(PlanValidationError, match="metadata.*retina_002|retina_002.*metadata"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_fails_when_valid_roi_is_missing(portable_project: PortableProject):
    (portable_project.project_inputs_dir / "annotations" / "retina_002_z00_valid_roi_mask.tif").unlink()
    with pytest.raises(PlanValidationError, match="valid ROI.*retina_002"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_fails_when_ib4_mask_is_missing(portable_project: PortableProject):
    (portable_project.project_inputs_dir / "results" / "retina_002_z00_IB4_mask.tif").unlink()
    with pytest.raises(PlanValidationError, match="IB4 mask.*retina_002"):
        create_nucleus_plan(**portable_project.paths)


@pytest.mark.parametrize("artifact", ["valid_roi", "ib4_mask"])
def test_plan_fails_when_artifact_dimensions_mismatch(
    portable_project: PortableProject, artifact: str
):
    relative = (
        Path("annotations/retina_002_z00_valid_roi_mask.tif")
        if artifact == "valid_roi"
        else Path("results/retina_002_z00_IB4_mask.tif")
    )
    _write_tiff(portable_project.project_inputs_dir / relative, shape=(3, 5))
    with pytest.raises(PlanValidationError, match="dimensions.*retina_002"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_fails_when_selection_is_empty(portable_project: PortableProject):
    portable_project._write_project([])
    with pytest.raises(PlanValidationError, match="no selected"):
        create_nucleus_plan(**portable_project.paths)


def test_plan_does_not_require_artifacts_for_unselected_plane(portable_project: PortableProject):
    for channel in ("00", "01", "02"):
        _write_tiff(portable_project.input_dir / f"retina_001_z01_ch{channel}.tif")
    (portable_project.metadata_dir / "retina_001_Properties.xml").write_text(
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Z" Voxel="1.0" Unit="um" /></Root>',
        encoding="utf-8",
    )
    path = create_nucleus_plan(**portable_project.paths)
    first = load_manifest(path).tasks[0]
    assert first.plane_z == (0,)
    assert first.ch02 == ("retina_001_z00_ch02.tif",)


def test_plan_writes_deterministic_task_and_resource_tables(portable_project: PortableProject):
    path = create_nucleus_plan(**portable_project.paths)
    tasks = (path.parent / "tasks.tsv").read_text(encoding="utf-8").splitlines()
    resources = (path.parent / "resource_estimates.tsv").read_text(encoding="utf-8").splitlines()
    assert tasks[1].startswith("0\tretina_001\t")
    assert tasks[2].startswith("1\tretina_002\t")
    assert resources[1].startswith("0\tretina_001\t")
    assert resources[2].startswith("1\tretina_002\t")
    assert (path.parent / "resolved_config.json").is_file()
    assert not list(path.parent.glob("*.tmp"))


def test_estimate_task_resources_uses_documented_formula(portable_project: PortableProject):
    stack = discover_retina_stacks(portable_project.input_dir, portable_project.metadata_dir)[0]
    estimate = estimate_task_resources(stack, task_index=7)
    pixels = 4 * 5
    input_bytes = sum(fp.size for plane in stack.planes for fp in plane.fingerprints)
    assert estimate.task_index == 7
    assert estimate.retina_id == "retina_001"
    assert estimate.input_bytes == input_bytes
    assert estimate.estimated_work_bytes == pixels * 19
    assert estimate.recommended_memory_gb == 12
    assert estimate.recommended_scratch_gb == 40
    assert estimate.recommended_walltime_minutes == 360


def test_plan_rejects_non_candidate_config_dataclass(portable_project: PortableProject):
    @dataclass(frozen=True)
    class UnrelatedConfig:
        value: int = 1

    with pytest.raises(TypeError, match="CandidatePipelineConfig"):
        create_nucleus_plan(**portable_project.paths, config=UnrelatedConfig())


def test_nuclei_plan_cli_prints_one_machine_readable_success_line(
    portable_project: PortableProject, capsys: pytest.CaptureFixture[str]
):
    result = main(
        [
            "nuclei-plan",
            "--input",
            str(portable_project.input_dir),
            "--metadata",
            str(portable_project.metadata_dir),
            "--project-inputs",
            str(portable_project.project_inputs_dir),
            "--run-dir",
            str(portable_project.run_dir),
        ]
    )
    manifest = (portable_project.run_dir / "manifest.json").resolve()
    assert result == 0
    assert capsys.readouterr().out == f"Nucleus plan ready: tasks=2; manifest={manifest}\n"

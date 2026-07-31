from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

import pytest

from ib4mask import __version__
from ib4mask.cli import main
from ib4mask.nucleus_finalize import (
    FinalizeIncompleteError,
    finalize_nucleus_run,
    validate_task_output,
)
from ib4mask.nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    load_manifest,
    manifest_hash,
    write_manifest,
)
from ib4mask.nucleus_pipeline import CandidatePipelineConfig
from ib4mask.nucleus_worker import _task_lock, _write_checksums


@dataclass(frozen=True)
class PlannedRun:
    manifest: Path
    tasks: Path
    final: Path


def _task(index: int, retina_id: str) -> NucleusTask:
    return NucleusTask(
        index=index,
        retina_id=retina_id,
        plane_z=(0,),
        ch00=(f"{retina_id}_z00_ch00.tif",),
        ch01=(f"{retina_id}_z00_ch01.tif",),
        ch02=(f"{retina_id}_z00_ch02.tif",),
        metadata=f"{retina_id}_Properties.xml",
        valid_roi=(f"annotations/{retina_id}_z00_valid_roi_mask.tif",),
        ib4_mask=(f"results/{retina_id}_z00_IB4_mask.tif",),
        input_fingerprints=(),
    )


@pytest.fixture
def planned_run(tmp_path: Path) -> PlannedRun:
    run = tmp_path / "run"
    config = asdict(CandidatePipelineConfig())
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = NucleusRunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        package_version=__version__,
        created_at="2026-01-01T00:00:00Z",
        input_root="../inputs",
        metadata_root="../metadata",
        project_inputs_root="../project",
        run_dir=".",
        config=config,
        config_hash=config_hash,
        tasks=(_task(0, "retina_001"), _task(1, "retina_002")),
    )
    manifest_path = run / "manifest.json"
    write_manifest(manifest_path, manifest)
    (run / "resolved_config.json").write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return PlannedRun(manifest_path, run / "tasks", run / "final")


def _complete_task(run: PlannedRun, index: int, ids: tuple[int, ...] = (1,)) -> Path:
    manifest = load_manifest(run.manifest)
    task = manifest.tasks[index]
    task_dir = run.tasks / task.retina_id
    (task_dir / "masks").mkdir(parents=True)
    (task_dir / "qc").mkdir()
    artifacts = (
        task_dir / "masks" / f"{task.retina_id}_smooth_IB4_cytoplasm_mask.tif",
        task_dir / "masks" / f"{task.retina_id}_nuclei_labels.tif",
        task_dir / "masks" / f"{task.retina_id}_DAPI_nuclear_support.tif",
        task_dir / "qc" / f"{task.retina_id}_nuclei_projection.png",
        *(task_dir / "qc" / f"{task.retina_id}_nuclei_z{z:02d}.png" for z in range(len(task.plane_z))),
    )
    for artifact in artifacts:
        artifact.write_bytes(f"artifact-{task.retina_id}-{artifact.name}".encode())
    with (task_dir / "nuclei_features.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["retina_id", "nucleus_id", "score"])
        writer.writeheader()
        for nucleus_id in ids:
            writer.writerow({"retina_id": task.retina_id, "nucleus_id": nucleus_id, "score": index})
    result = {
        "manifest_hash": manifest_hash(manifest),
        "config_hash": manifest.config_hash,
        "package_version": manifest.package_version,
        "task_index": task.index,
        "retina_id": task.retina_id,
        "input_fingerprints": list(task.input_fingerprints),
        "started_at": "2026-01-01T00:00:00Z",
        "completed_at": "2026-01-01T00:01:00Z",
        "nucleus_count": len(ids),
        "scientific_state": {
            "stack_id": task.retina_id,
            "calibration": {"xy_um": 1.0, "z_um": 1.0},
            "source_fingerprints": [
                {"path": name, "size": 1, "mtime_ns": 1}
                for channels in (task.ch00, task.ch01, task.ch02)
                for name in channels
            ],
            "metadata_fingerprint": {"path": task.metadata, "size": 1, "mtime_ns": 1},
            "nucleus_count": len(ids),
            "planes": [{"z_index": z} for z in task.plane_z],
        },
    }
    (task_dir / "retina_result.json").write_text(json.dumps(result), encoding="utf-8")
    _write_checksums(task_dir)
    (task_dir / "SUCCESS").write_text("", encoding="utf-8")
    return task_dir


@pytest.fixture
def two_completed_tasks(planned_run: PlannedRun) -> PlannedRun:
    _complete_task(planned_run, 1, (3, 1))
    _complete_task(planned_run, 0, (2, 1))
    return planned_run


def _report(run: PlannedRun) -> dict[str, object]:
    return json.loads((run.final / "finalize_report.json").read_text(encoding="utf-8"))


def test_finalize_is_independent_of_task_completion_order(two_completed_tasks: PlannedRun):
    first = finalize_nucleus_run(two_completed_tasks.manifest)
    rows = list(csv.DictReader(first.feature_csv.open(encoding="utf-8-sig")))
    assert [(r["retina_id"], int(r["nucleus_id"])) for r in rows] == sorted(
        (r["retina_id"], int(r["nucleus_id"])) for r in rows
    )
    assert first.retina_count == 2
    assert first.nucleus_count == 4


def test_finalize_refuses_missing_task_and_does_not_write_ready(planned_run: PlannedRun):
    _complete_task(planned_run, 0)
    with pytest.raises(FinalizeIncompleteError, match="retina_002"):
        finalize_nucleus_run(planned_run.manifest)
    assert not (planned_run.final / "endothelial_nuclei" / "READY").exists()
    assert (planned_run.final / "finalize_report.json").is_file()
    assert _report(planned_run)["suggested_rerun_indices"] == [1]


def test_validation_reports_failed_task_directory(planned_run: PlannedRun):
    failed = planned_run.tasks / "retina_001.failed"
    failed.mkdir(parents=True)
    (failed / "error.json").write_text('{"message":"worker boom"}', encoding="utf-8")
    manifest = load_manifest(planned_run.manifest)
    validation = validate_task_output(planned_run.tasks / "retina_001", manifest, manifest.tasks[0])
    assert validation.state == "failed"
    assert any("worker boom" in reason for reason in validation.reasons)


@pytest.mark.parametrize(
    "mutation, reason",
    [
        ("checksum", "checksum"),
        ("manifest_hash", "metadata"),
        ("config_hash", "metadata"),
        ("duplicate_id", "duplicated"),
        ("missing_mask", "mask"),
        ("missing_qc", "QC"),
        ("scientific_state", "scientific"),
    ],
)
def test_finalize_refuses_incompatible_task(
    planned_run: PlannedRun, mutation: str, reason: str
):
    task_dir = _complete_task(planned_run, 0)
    if mutation == "checksum":
        (task_dir / "masks" / "labels.tif").write_bytes(b"corrupt")
    elif mutation in {"manifest_hash", "config_hash", "scientific_state"}:
        result_path = task_dir / "retina_result.json"
        result = json.loads(result_path.read_text())
        if mutation == "scientific_state":
            result["scientific_state"]["nucleus_count"] = 99
        else:
            result[mutation] = "0" * 64
        result_path.write_text(json.dumps(result), encoding="utf-8")
        _write_checksums(task_dir)
    elif mutation == "duplicate_id":
        csv_path = task_dir / "nuclei_features.csv"
        csv_path.write_text(
            "retina_id,nucleus_id,score\nretina_001,1,0\nretina_001,1,0\n",
            encoding="utf-8",
        )
        result_path = task_dir / "retina_result.json"
        result = json.loads(result_path.read_text())
        result["nucleus_count"] = 2
        result["scientific_state"]["nucleus_count"] = 2
        result_path.write_text(json.dumps(result), encoding="utf-8")
        _write_checksums(task_dir)
    else:
        target = task_dir / ("masks" if mutation == "missing_mask" else "qc")
        for path in target.iterdir():
            path.unlink()
        target.rmdir()
        _write_checksums(task_dir)
    with pytest.raises(FinalizeIncompleteError):
        finalize_nucleus_run(planned_run.manifest)
    entry = _report(planned_run)["tasks"][0]
    assert entry["state"] == "incompatible"
    assert any(reason.lower() in item.lower() for item in entry["reasons"])


def test_finalize_writes_complete_atomic_bundle(two_completed_tasks: PlannedRun):
    result = finalize_nucleus_run(two_completed_tasks.manifest)
    bundle = result.output_dir
    assert (bundle / "project.json").is_file()
    assert (bundle / "masks" / "retina_001" / "retina_001_nuclei_labels.tif").is_file()
    assert (bundle / "qc" / "retina_002" / "retina_002_nuclei_projection.png").is_file()
    assert (bundle / "provenance" / "manifest.json").read_bytes() == two_completed_tasks.manifest.read_bytes()
    assert (bundle / "provenance" / "resolved_config.json").is_file()
    assert (bundle / "provenance" / "task_checksums.json").is_file()
    assert (bundle / "provenance" / "environment.json").is_file()
    ready = json.loads((bundle / "READY").read_text(encoding="utf-8"))
    assert ready["manifest_hash"] == result.manifest_hash
    assert ready["config_hash"] == load_manifest(two_completed_tasks.manifest).config_hash
    assert ready["task_count"] == 2
    assert ready["nucleus_count"] == 4
    assert not list((two_completed_tasks.final / ".tmp").glob("endothelial_nuclei.*"))


def test_existing_final_output_requires_force_and_force_replaces(two_completed_tasks: PlannedRun):
    first = finalize_nucleus_run(two_completed_tasks.manifest)
    sentinel = first.output_dir / "old.txt"
    sentinel.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--force"):
        finalize_nucleus_run(two_completed_tasks.manifest)
    assert sentinel.read_text(encoding="utf-8") == "old"
    second = finalize_nucleus_run(two_completed_tasks.manifest, force=True)
    assert second.output_dir == first.output_dir
    assert not sentinel.exists()


def test_force_publish_failure_rolls_back_existing_bundle(
    two_completed_tasks: PlannedRun, monkeypatch: pytest.MonkeyPatch
):
    from ib4mask import nucleus_finalize

    existing = finalize_nucleus_run(two_completed_tasks.manifest).output_dir
    sentinel = existing / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(nucleus_finalize, "_atomic_publish", lambda src, dst: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        finalize_nucleus_run(two_completed_tasks.manifest, force=True)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_nuclei_finalize_cli_success_failure_and_help(
    planned_run: PlannedRun, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit) as help_exit:
        main(["nuclei-finalize", "--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--manifest" in help_text
    assert "--force" in help_text
    assert main(["nuclei-finalize", "--manifest", str(planned_run.manifest)]) == 1
    assert "retina_001" in capsys.readouterr().err
    _complete_task(planned_run, 0)
    _complete_task(planned_run, 1)
    assert main(["nuclei-finalize", "--manifest", str(planned_run.manifest)]) == 0
    assert "Nucleus bundle ready" in capsys.readouterr().out


def _junction_or_skip(link: Path, target: Path) -> None:
    try:
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pytest.skip("junction unavailable: 'cmd' is not present on this platform")
    if completed.returncode:
        pytest.skip(f"junction unavailable: {completed.stderr or completed.stdout}")


@pytest.mark.parametrize("unsafe_component", ["tasks", "final", "tmp"])
def test_finalize_rejects_reparse_output_ancestors_without_touching_external_tree(
    two_completed_tasks: PlannedRun, tmp_path: Path, unsafe_component: str
):
    external = tmp_path / f"external-{unsafe_component}"
    if unsafe_component == "tasks":
        shutil.copytree(two_completed_tasks.tasks, external)
        shutil.rmtree(two_completed_tasks.tasks)
        _junction_or_skip(two_completed_tasks.tasks, external)
    elif unsafe_component == "final":
        external.mkdir()
        _junction_or_skip(two_completed_tasks.final, external)
    else:
        two_completed_tasks.final.mkdir()
        external.mkdir()
        _junction_or_skip(two_completed_tasks.final / ".tmp", external)
    sentinel = external / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="reparse|outside|unsafe"):
        finalize_nucleus_run(two_completed_tasks.manifest, force=True)

    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (external / "finalize_report.json").exists()
    assert not (two_completed_tasks.final / "endothelial_nuclei" / "READY").exists()


def test_validate_task_output_rejects_reparse_parent_without_reading_external_tree(
    planned_run: PlannedRun, tmp_path: Path
):
    task_dir = _complete_task(planned_run, 0)
    external = tmp_path / "external-validation"
    shutil.copytree(planned_run.tasks, external)
    shutil.rmtree(planned_run.tasks)
    _junction_or_skip(planned_run.tasks, external)
    sentinel = external / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    manifest = load_manifest(planned_run.manifest)

    validation = validate_task_output(task_dir, manifest, manifest.tasks[0])

    assert validation.state == "incompatible"
    assert any("reparse" in reason.lower() for reason in validation.reasons)
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    "relative",
    [
        "masks/retina_001_smooth_IB4_cytoplasm_mask.tif",
        "masks/retina_001_nuclei_labels.tif",
        "masks/retina_001_DAPI_nuclear_support.tif",
        "qc/retina_001_nuclei_projection.png",
        "qc/retina_001_nuclei_z00.png",
    ],
)
def test_finalize_rejects_checksum_consistent_missing_required_artifact(
    planned_run: PlannedRun, relative: str
):
    task_dir = _complete_task(planned_run, 0)
    (task_dir / relative).unlink()
    _write_checksums(task_dir)

    with pytest.raises(FinalizeIncompleteError):
        finalize_nucleus_run(planned_run.manifest)

    validation = _report(planned_run)["tasks"][0]
    assert validation["state"] == "incompatible"
    assert any(Path(relative).name in reason for reason in validation["reasons"])


def test_finalize_rejects_checksum_consistent_renamed_old_artifact(planned_run: PlannedRun):
    task_dir = _complete_task(planned_run, 0)
    required = task_dir / "masks" / "retina_001_nuclei_labels.tif"
    required.rename(task_dir / "masks" / "labels.tif")
    _write_checksums(task_dir)

    with pytest.raises(FinalizeIncompleteError):
        finalize_nucleus_run(planned_run.manifest)

    validation = _report(planned_run)["tasks"][0]
    assert validation["state"] == "incompatible"
    assert any("retina_001_nuclei_labels.tif" in reason for reason in validation["reasons"])


def test_finalize_rejects_scientific_plane_state_incompatible_with_manifest(planned_run: PlannedRun):
    task_dir = _complete_task(planned_run, 0)
    result_path = task_dir / "retina_result.json"
    result = json.loads(result_path.read_text())
    result["scientific_state"]["planes"] = []
    result_path.write_text(json.dumps(result), encoding="utf-8")
    _write_checksums(task_dir)

    with pytest.raises(FinalizeIncompleteError):
        finalize_nucleus_run(planned_run.manifest)

    validation = _report(planned_run)["tasks"][0]
    assert validation["state"] == "incompatible"
    assert any("plane" in reason.lower() for reason in validation["reasons"])


def test_finalize_snapshot_does_not_mix_with_force_rerun_generation(
    two_completed_tasks: PlannedRun, monkeypatch: pytest.MonkeyPatch
):
    from ib4mask import nucleus_finalize

    source = two_completed_tasks.tasks / "retina_001"
    original_read = nucleus_finalize._read_feature_rows
    race_started = threading.Event()
    race_finished = threading.Event()
    thread: threading.Thread | None = None

    def replace_generation() -> None:
        with _task_lock(two_completed_tasks.tasks, "retina_001"):
            csv_path = source / "nuclei_features.csv"
            rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
            rows[0]["nucleus_id"] = "99"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            _write_checksums(source)
        race_finished.set()

    def read_during_race(path: Path):
        nonlocal thread
        if thread is None:
            thread = threading.Thread(target=replace_generation)
            thread.start()
            race_started.set()
            time.sleep(0.15)
        return original_read(path)

    monkeypatch.setattr(nucleus_finalize, "_read_feature_rows", read_during_race)
    result = finalize_nucleus_run(two_completed_tasks.manifest)
    assert race_started.is_set()
    assert thread is not None
    thread.join(5)
    assert race_finished.is_set()
    rows = list(csv.DictReader(result.feature_csv.open(encoding="utf-8-sig")))
    retina_001_ids = [int(row["nucleus_id"]) for row in rows if row["retina_id"] == "retina_001"]
    assert retina_001_ids == [1, 2]

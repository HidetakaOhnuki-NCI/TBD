from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from unittest.mock import Mock

import pytest

from ib4mask import __version__
from ib4mask.cli import main
from ib4mask.nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    write_manifest,
)
from ib4mask.nucleus_pipeline import CandidatePipelineConfig, RetinaCandidateResult


@dataclass(frozen=True)
class PlannedRun:
    manifest: Path
    tasks: Path
    input_file: Path


def _fake_stack_for_roots(roots: dict[str, Path]):
    plane = Mock(
        z_index=0,
        ch00=roots["input"] / "retina_001_z00_ch00.tif",
        ch01=roots["input"] / "retina_001_z00_ch01.tif",
        ch02=roots["input"] / "retina_001_z00_ch02.tif",
    )
    return Mock(
        stack_id="retina_001",
        planes=(plane,),
        metadata_path=roots["metadata"] / "retina_001_Properties.xml",
    )


@pytest.fixture
def planned_run(tmp_path: Path) -> PlannedRun:
    run = tmp_path / "run"
    inputs = tmp_path / "inputs"
    metadata = tmp_path / "metadata"
    project = tmp_path / "project"
    paths = [
        *(inputs / f"retina_001_z00_ch{channel}.tif" for channel in ("00", "01", "02")),
        metadata / "retina_001_Properties.xml",
        project / "annotations" / "retina_001_z00_valid_roi_mask.tif",
        project / "results" / "retina_001_z00_IB4_mask.tif",
        project / "per_retina_GMM_summary.csv",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((path.name + "\n").encode())
    config = asdict(CandidatePipelineConfig())
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    roots = {"input": inputs, "metadata": metadata, "project_inputs": project}
    fingerprints = []
    identities = [
        *(f"input/{path.name}" for path in paths[:3]),
        "metadata/retina_001_Properties.xml",
        "project_inputs/annotations/retina_001_z00_valid_roi_mask.tif",
        "project_inputs/results/retina_001_z00_IB4_mask.tif",
        "project_inputs/per_retina_GMM_summary.csv",
    ]
    for identity, path in zip(identities, paths, strict=True):
        stat = path.stat()
        fingerprints.append({"path": identity, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    manifest = NucleusRunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        package_version=__version__,
        created_at="2026-01-01T00:00:00Z",
        input_root=Path("../inputs").as_posix(),
        metadata_root=Path("../metadata").as_posix(),
        project_inputs_root=Path("../project").as_posix(),
        run_dir=".",
        config=config,
        config_hash=config_hash,
        tasks=(NucleusTask(
            index=0,
            retina_id="retina_001",
            plane_z=(0,),
            ch00=(paths[0].name,),
            ch01=(paths[1].name,),
            ch02=(paths[2].name,),
            metadata=paths[3].name,
            valid_roi=("annotations/retina_001_z00_valid_roi_mask.tif",),
            ib4_mask=("results/retina_001_z00_IB4_mask.tif",),
            input_fingerprints=tuple(fingerprints),
        ),),
    )
    manifest_path = run / "manifest.json"
    write_manifest(manifest_path, manifest)
    return PlannedRun(manifest_path, run / "tasks", paths[0])


@pytest.fixture
def fake_processor(monkeypatch: pytest.MonkeyPatch):
    from ib4mask import nucleus_worker as worker

    def process(stack, annotation_dir, result_dir, gmm_rows, config, output_dir):
        artifact = Path(output_dir) / "masks" / "labels.tif"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"labels")
        return RetinaCandidateResult(
            retina_id=stack.stack_id,
            feature_rows=({"retina_id": stack.stack_id, "nucleus_id": 1},),
            retina_state={"scientific": "state", "nucleus_count": 1},
            artifact_paths=(artifact,),
        )

    monkeypatch.setattr(worker, "_load_task_stack", lambda task, roots: _fake_stack_for_roots(roots))
    monkeypatch.setattr(worker, "process_retina_stack", process)
    return worker


def test_worker_writes_success_last(monkeypatch, planned_run, fake_processor):
    observed = []
    monkeypatch.setattr(
        fake_processor,
        "_atomic_publish",
        lambda src, dst: (observed.append(sorted(p.name for p in src.iterdir())), src.replace(dst)),
    )
    fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert "SUCCESS" in observed[-1]


def test_worker_failure_never_publishes_success(monkeypatch, planned_run, fake_processor):
    def fail(*args, **kwargs):
        output = Path(args[5])
        (output / "partial.bin").write_bytes(b"partial")
        raise MemoryError("boom")

    monkeypatch.setattr(fake_processor, "process_retina_stack", fail)
    with pytest.raises(MemoryError):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert not (planned_run.tasks / "retina_001" / "SUCCESS").exists()
    error = json.loads((planned_run.tasks / "retina_001.failed" / "error.json").read_text())
    assert error["type"] == "MemoryError"
    assert error["message"] == "boom"
    assert not list((planned_run.tasks / ".tmp").glob("retina_001.*"))


def test_worker_checksums_every_published_artifact_except_success(planned_run, fake_processor):
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    files = {
        path.relative_to(result.task_dir).as_posix()
        for path in result.task_dir.rglob("*")
        if path.is_file() and path.relative_to(result.task_dir).as_posix() not in {"SUCCESS", "checksums.sha256"}
    }
    listed = {
        line.split("  ", 1)[1]
        for line in (result.task_dir / "checksums.sha256").read_text().splitlines()
    }
    assert listed == files


def _rewrite_checksums(worker, task_dir: Path) -> None:
    worker._write_checksums(task_dir)


def _mutate_manifest(path: Path, mutate) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("scratch", [False, True])
@pytest.mark.parametrize("field", ["ch00", "ch01", "ch02", "valid_roi", "ib4_mask"])
@pytest.mark.parametrize("change", ["missing", "extra"])
def test_worker_rejects_task_field_cardinality_before_fingerprints(
    planned_run, fake_processor, tmp_path, scratch, field, change
):
    payload = json.loads(planned_run.manifest.read_text())
    task = payload["tasks"][0]
    old_value = task[field][0]
    prefix = "input" if field.startswith("ch") else "project_inputs"
    if change == "missing":
        task[field] = []
        task["input_fingerprints"] = [
            item for item in task["input_fingerprints"]
            if item["path"] != f"{prefix}/{old_value}"
        ]
    else:
        extra_relative = str(Path(old_value).with_name("extra_" + Path(old_value).name)).replace("\\", "/")
        task[field].append(extra_relative)
        root = planned_run.manifest.parent.parent / ("inputs" if prefix == "input" else "project")
        extra_path = root / Path(*extra_relative.split("/"))
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_bytes(b"extra valid input")
        stat = extra_path.stat()
        task["input_fingerprints"].append({
            "path": f"{prefix}/{extra_relative}",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    planned_run.manifest.write_text(json.dumps(payload))
    fake_processor.process_retina_stack = Mock()
    kwargs = {"scratch_dir": tmp_path / "scratch"} if scratch else {}
    with pytest.raises(ValueError, match=f"task {field} length"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, **kwargs)
    fake_processor.process_retina_stack.assert_not_called()


@pytest.mark.parametrize("plane_z", [[], [0, 0]])
def test_worker_rejects_empty_or_duplicate_plane_indices(planned_run, fake_processor, plane_z):
    _mutate_manifest(
        planned_run.manifest,
        lambda payload: payload["tasks"][0].__setitem__("plane_z", plane_z),
    )
    fake_processor.process_retina_stack = Mock()
    with pytest.raises(ValueError, match="task plane_z"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    fake_processor.process_retina_stack.assert_not_called()


@pytest.mark.parametrize("scratch", [False, True])
@pytest.mark.parametrize("field", ["ch00", "ch01", "ch02", "metadata", "valid_roi", "ib4_mask"])
def test_worker_binds_task_paths_to_discovered_consumed_files(
    planned_run, fake_processor, tmp_path, monkeypatch, scratch, field
):
    manifest_root = planned_run.manifest.parent
    roots = {
        "input": manifest_root.parent / "inputs",
        "metadata": manifest_root.parent / "metadata",
        "project_inputs": manifest_root.parent / "project",
    }
    payload = json.loads(planned_run.manifest.read_text())
    task = payload["tasks"][0]
    old_relative = task[field][0] if isinstance(task[field], list) else task[field]
    alternate_relative = str(Path(old_relative).with_name("alternate_" + Path(old_relative).name)).replace("\\", "/")
    task[field] = [alternate_relative] if isinstance(task[field], list) else alternate_relative
    prefix = "input" if field.startswith("ch") else "metadata" if field == "metadata" else "project_inputs"
    old_identity = f"{prefix}/{old_relative}"
    alternate_identity = f"{prefix}/{alternate_relative}"
    alternate_path = roots[prefix] / Path(*alternate_relative.split("/"))
    alternate_path.parent.mkdir(parents=True, exist_ok=True)
    alternate_path.write_bytes(b"valid alternate input")
    stat = alternate_path.stat()
    for fingerprint in task["input_fingerprints"]:
        if fingerprint["path"] == old_identity:
            fingerprint.update(path=alternate_identity, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            break
    planned_run.manifest.write_text(json.dumps(payload))
    monkeypatch.setattr(fake_processor, "_load_task_stack", lambda task, active_roots: _fake_stack_for_roots(active_roots))
    fake_processor.process_retina_stack = Mock()
    kwargs = {"scratch_dir": tmp_path / "scratch"} if scratch else {}
    with pytest.raises(ValueError, match="task.*(channel|metadata|valid ROI|IB4 mask)|does not match"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, **kwargs)
    fake_processor.process_retina_stack.assert_not_called()


def test_worker_valid_output_skips_but_force_replaces(planned_run, fake_processor):
    first = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert first.status == "processed"
    fake_processor.process_retina_stack = Mock(side_effect=AssertionError("must skip"))
    assert fake_processor.run_nucleus_task(planned_run.manifest, 0).status == "skipped"
    fake_processor.process_retina_stack = Mock(return_value=RetinaCandidateResult(
        retina_id="retina_001", feature_rows=(),
        retina_state={"nucleus_count": 0}, artifact_paths=(),
    ))
    assert fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True).status == "processed"
    assert fake_processor.process_retina_stack.call_count == 1


def test_worker_rejects_changed_input_before_processing(planned_run, fake_processor):
    planned_run.input_file.write_bytes(b"changed")
    fake_processor.process_retina_stack = Mock()
    with pytest.raises(ValueError, match="fingerprint"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    fake_processor.process_retina_stack.assert_not_called()


@pytest.mark.parametrize("change, match", [("schema", "schema"), ("package", "package"), ("config", "config")])
def test_worker_rejects_manifest_mismatch(planned_run, fake_processor, change, match):
    payload = json.loads(planned_run.manifest.read_text())
    if change == "schema":
        payload["schema_version"] += 1
    elif change == "package":
        payload["package_version"] = "999.0"
    else:
        payload["config_hash"] = "0" * 64
    planned_run.manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=match):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


def test_worker_rejects_invalid_index(planned_run, fake_processor):
    with pytest.raises(IndexError, match="task index"):
        fake_processor.run_nucleus_task(planned_run.manifest, 1)


def test_worker_detects_corrupt_existing_output(planned_run, fake_processor):
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    (result.task_dir / "nuclei_features.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


def test_force_replaces_corrupt_existing_output(planned_run, fake_processor):
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    (result.task_dir / "nuclei_features.csv").write_text("corrupt")
    assert fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True).status == "processed"
    assert (result.task_dir / "SUCCESS").is_file()


@pytest.mark.parametrize("change", ["omit", "extra", "duplicate"])
def test_worker_rejects_inexact_fingerprint_set_before_processing(planned_run, fake_processor, change):
    def mutate(payload):
        fingerprints = payload["tasks"][0]["input_fingerprints"]
        if change == "omit":
            fingerprints.pop()
        elif change == "extra":
            fingerprints.append({"path": "project_inputs/project.json", "size": 1, "mtime_ns": 1})
        else:
            fingerprints.append(dict(fingerprints[0]))

    _mutate_manifest(planned_run.manifest, mutate)
    fake_processor.process_retina_stack = Mock()
    with pytest.raises(ValueError, match="fingerprint"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    fake_processor.process_retina_stack.assert_not_called()


def test_unsafe_retina_id_cannot_write_or_delete_outside_tasks(planned_run, fake_processor):
    sentinel = planned_run.manifest.parent / "outside"
    sentinel.mkdir()
    (sentinel / "keep.txt").write_text("keep")
    _mutate_manifest(planned_run.manifest, lambda payload: payload["tasks"][0].__setitem__("retina_id", "../outside"))
    with pytest.raises(ValueError, match="retina_id"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True)
    assert (sentinel / "keep.txt").read_text() == "keep"


def test_same_task_lock_serializes_workers_and_second_skips(planned_run, fake_processor, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = 0
    original = fake_processor.process_retina_stack

    def slow(*args, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(fake_processor, "process_retina_stack", slow)
    results = []
    errors = []

    def invoke():
        try:
            results.append(fake_processor.run_nucleus_task(planned_run.manifest, 0))
        except Exception as error:
            errors.append(error)

    first = threading.Thread(target=invoke)
    second = threading.Thread(target=invoke)
    first.start()
    assert entered.wait(5)
    second.start()
    time.sleep(0.15)
    assert calls == 1
    release.set()
    first.join(5)
    second.join(5)
    assert not errors
    assert sorted(result.status for result in results) == ["processed", "skipped"]
    assert calls == 1


def test_non_force_publish_never_replaces_destination_created_after_check(planned_run, fake_processor, monkeypatch):
    original = fake_processor._atomic_publish
    winner_bytes = b"winner"

    def race(src, dst):
        shutil.copytree(src, dst)
        (dst / "winner.bin").write_bytes(winner_bytes)
        fake_processor._write_checksums(dst)
        return original(src, dst)

    monkeypatch.setattr(fake_processor, "_atomic_publish", race)
    with pytest.raises(FileExistsError):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert (planned_run.tasks / "retina_001" / "winner.bin").read_bytes() == winner_bytes


def test_force_publish_failure_rolls_back_original(planned_run, fake_processor, monkeypatch):
    original = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    original_result = (original.task_dir / "retina_result.json").read_bytes()
    monkeypatch.setattr(fake_processor, "_atomic_publish", Mock(side_effect=OSError("publish boom")))
    with pytest.raises(OSError, match="publish boom"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True)
    assert (original.task_dir / "SUCCESS").is_file()
    assert (original.task_dir / "retina_result.json").read_bytes() == original_result
    assert not list(planned_run.tasks.glob(".retina_001.backup.*"))


def test_force_rollback_failure_preserves_diagnosable_backup(planned_run, fake_processor, monkeypatch):
    fake_processor.run_nucleus_task(planned_run.manifest, 0)
    monkeypatch.setattr(fake_processor, "_atomic_publish", Mock(side_effect=OSError("publish boom")))
    real_rename = Path.rename

    def fail_rollback(self, target):
        if ".backup." in self.name and Path(target).name == "retina_001":
            raise OSError("rollback boom")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_rollback)
    with pytest.raises(OSError, match="rollback boom") as caught:
        fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True)
    backups = list(planned_run.tasks.glob(".retina_001.backup.*"))
    assert len(backups) == 1
    assert (backups[0] / "SUCCESS").is_file()
    error_payload = json.loads((planned_run.tasks / "retina_001.failed" / "error.json").read_text())
    assert any(str(backups[0]) in note for note in error_payload["notes"])
    assert any("publication failure" in note for note in getattr(caught.value, "__notes__", ()))


def test_backup_cleanup_failure_does_not_turn_published_success_into_failure(planned_run, fake_processor, monkeypatch):
    fake_processor.run_nucleus_task(planned_run.manifest, 0)
    real_rmtree = fake_processor.shutil.rmtree

    def fail_backup_cleanup(path, *args, **kwargs):
        if ".backup." in Path(path).name:
            raise OSError("cleanup boom")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(fake_processor.shutil, "rmtree", fail_backup_cleanup)
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True)
    assert result.status == "processed"
    assert (result.task_dir / "SUCCESS").is_file()
    assert not (planned_run.tasks / "retina_001.failed").exists()
    backups = list(planned_run.tasks.glob(".retina_001.backup.*"))
    assert len(backups) == 1 and (backups[0] / "SUCCESS").is_file()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result, csv_path: result.pop("started_at"),
        lambda result, csv_path: result.pop("completed_at"),
        lambda result, csv_path: result.pop("scientific_state"),
        lambda result, csv_path: result.__setitem__("started_at", "not-a-date"),
        lambda result, csv_path: csv_path.write_text("retina_id,nucleus_id\nwrong,1\n"),
        lambda result, csv_path: csv_path.write_text("retina_id,nucleus_id\nretina_001,1\nretina_001,1\n"),
        lambda result, csv_path: result.__setitem__("nucleus_count", 2),
        lambda result, csv_path: result["scientific_state"].__setitem__("nucleus_count", 2),
    ],
)
def test_skip_rejects_inconsistent_result_metadata_and_feature_csv(planned_run, fake_processor, mutate):
    task = fake_processor.run_nucleus_task(planned_run.manifest, 0).task_dir
    result_path = task / "retina_result.json"
    result = json.loads(result_path.read_text())
    mutate(result, task / "nuclei_features.csv")
    result_path.write_text(json.dumps(result))
    _rewrite_checksums(fake_processor, task)
    with pytest.raises(ValueError, match="task|nucleus|feature|timestamp|scientific"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


@pytest.mark.parametrize("count", [True, False])
def test_skip_rejects_boolean_nucleus_counts(planned_run, fake_processor, count):
    task = fake_processor.run_nucleus_task(planned_run.manifest, 0).task_dir
    result_path = task / "retina_result.json"
    result = json.loads(result_path.read_text())
    result["nucleus_count"] = count
    result["scientific_state"]["nucleus_count"] = count
    result_path.write_text(json.dumps(result))
    rows = "retina_id,nucleus_id\nretina_001,1\n" if count else "retina_id,nucleus_id\n"
    (task / "nuclei_features.csv").write_text(rows)
    _rewrite_checksums(fake_processor, task)
    with pytest.raises(ValueError, match="nucleus count"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


@pytest.mark.parametrize("location", ["result", "scientific_state"])
def test_skip_rejects_negative_nucleus_counts(planned_run, fake_processor, location):
    task = fake_processor.run_nucleus_task(planned_run.manifest, 0).task_dir
    result_path = task / "retina_result.json"
    result = json.loads(result_path.read_text())
    if location == "result":
        result["nucleus_count"] = -1
    else:
        result["scientific_state"]["nucleus_count"] = -1
    result_path.write_text(json.dumps(result))
    _rewrite_checksums(fake_processor, task)
    with pytest.raises(ValueError, match="nucleus count"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


def _symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        pytest.skip(f"symlink unavailable: {error}")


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


def test_worker_rejects_reparse_artifact_without_touching_target(planned_run, fake_processor, tmp_path, monkeypatch):
    target = tmp_path / "outside-artifact"
    target.mkdir()
    (target / "keep.bin").write_bytes(b"keep")

    def process(stack, annotation_dir, result_dir, gmm_rows, config, output_dir):
        artifact = Path(output_dir) / "artifact-link"
        _junction_or_skip(artifact, target)
        return RetinaCandidateResult(stack.stack_id, (), {"nucleus_count": 0}, (artifact,))

    monkeypatch.setattr(fake_processor, "process_retina_stack", process)
    with pytest.raises(ValueError, match="symlink|escape|reparse"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert (target / "keep.bin").read_bytes() == b"keep"


def test_worker_rejects_reparse_existing_task_without_deleting_target(planned_run, fake_processor, tmp_path):
    outside = tmp_path / "outside-task"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    planned_run.tasks.mkdir(parents=True)
    _junction_or_skip(planned_run.tasks / "retina_001", outside)
    with pytest.raises(ValueError, match="symlink|escape|reparse"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, force=True)
    assert (outside / "keep.txt").read_text() == "keep"


def test_worker_rejects_reparse_tasks_directory_before_any_outside_write(planned_run, fake_processor, tmp_path):
    outside = tmp_path / "outside-tasks"
    outside.mkdir()
    planned_run.tasks.parent.mkdir(parents=True, exist_ok=True)
    _junction_or_skip(planned_run.tasks, outside)
    with pytest.raises(ValueError, match="tasks|reparse|escape"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert list(outside.iterdir()) == []


def test_reparse_detection_uses_windows_file_attributes_without_is_junction(monkeypatch):
    from ib4mask import nucleus_worker as worker

    class Python311Path:
        def is_symlink(self):
            return False

    stat_result = Mock(st_file_attributes=0x400)
    monkeypatch.setattr(worker.os, "lstat", lambda _path: stat_result)

    assert worker._is_reparse_point(Python311Path()) is True


def test_windows_directory_rename_retries_transient_access_denied(monkeypatch):
    from ib4mask import nucleus_worker as worker

    class Source:
        attempts = 0

        def rename(self, destination):
            self.attempts += 1
            if self.attempts == 1:
                error = PermissionError("transient scanner lock")
                error.winerror = 5
                raise error
            return destination

    source = Source()
    monkeypatch.setattr(worker.os, "name", "nt")
    monkeypatch.setattr(worker.time, "sleep", lambda _seconds: None)

    assert worker._rename_directory(source, Path("destination")) == Path("destination")
    assert source.attempts == 2


@pytest.mark.parametrize("marker_name", ["SUCCESS", "checksums.sha256"])
def test_skip_rejects_symlink_root_markers(planned_run, fake_processor, monkeypatch, marker_name):
    task = fake_processor.run_nucleus_task(planned_run.manifest, 0).task_dir
    marker = task / marker_name
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == marker or original(self))
    with pytest.raises(ValueError, match="symlink"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)


def test_nested_success_and_checksum_named_artifacts_are_hashed(planned_run, fake_processor, monkeypatch):
    original = fake_processor.process_retina_stack

    def process(*args, **kwargs):
        result = original(*args, **kwargs)
        output = Path(args[5]) / "nested"
        output.mkdir()
        (output / "SUCCESS").write_text("payload")
        (output / "checksums.sha256").write_text("payload")
        return result

    monkeypatch.setattr(fake_processor, "process_retina_stack", process)
    task = fake_processor.run_nucleus_task(planned_run.manifest, 0).task_dir
    listed = (task / "checksums.sha256").read_text()
    assert "nested/SUCCESS" in listed
    assert "nested/checksums.sha256" in listed


def test_processor_cannot_precreate_root_success_marker(planned_run, fake_processor, monkeypatch):
    original = fake_processor.process_retina_stack

    def process(*args, **kwargs):
        result = original(*args, **kwargs)
        (Path(args[5]) / "SUCCESS").write_text("premature")
        return result

    monkeypatch.setattr(fake_processor, "process_retina_stack", process)
    with pytest.raises(ValueError, match="SUCCESS"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert not (planned_run.tasks / "retina_001" / "SUCCESS").exists()


def test_scratch_copy_removes_success_then_writes_destination_success_last(planned_run, fake_processor, tmp_path, monkeypatch):
    original_write = fake_processor._write_text
    destination_observations = []

    def observe(path, text):
        path = Path(path)
        if path.name == "SUCCESS" and ".tmp" in path.parts:
            destination_observations.append(path.exists())
        return original_write(path, text)

    monkeypatch.setattr(fake_processor, "_write_text", observe)
    fake_processor.run_nucleus_task(planned_run.manifest, 0, scratch_dir=tmp_path / "scratch")
    assert destination_observations == [False]


def test_keyboard_interrupt_propagates_without_failed_output_and_releases_lock(planned_run, fake_processor, monkeypatch):
    monkeypatch.setattr(fake_processor, "process_retina_stack", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert not (planned_run.tasks / "retina_001.failed").exists()
    assert not list((planned_run.tasks / ".locks").glob("*"))


def test_keyboard_interrupt_is_not_masked_by_unsafe_partial_cleanup(planned_run, fake_processor, tmp_path, monkeypatch):
    outside = tmp_path / "outside-cancel"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")

    def cancel(*args, **kwargs):
        _junction_or_skip(Path(args[5]) / "unsafe-link", outside)
        raise KeyboardInterrupt()

    monkeypatch.setattr(fake_processor, "process_retina_stack", cancel)
    with pytest.raises(KeyboardInterrupt):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert (outside / "keep.txt").read_text() == "keep"
    assert not list((planned_run.tasks / ".locks").glob("*"))


def test_stale_failed_cleanup_error_after_publish_does_not_report_failure(planned_run, fake_processor, monkeypatch):
    failed = planned_run.tasks / "retina_001.failed"
    failed.mkdir(parents=True)
    (failed / "old-error.json").write_text("old")
    original = fake_processor._assert_safe_tree

    def fail_stale_cleanup(path):
        if Path(path) == failed:
            raise ValueError("unsafe stale failure")
        return original(path)

    monkeypatch.setattr(fake_processor, "_assert_safe_tree", fail_stale_cleanup)
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert result.status == "processed"
    assert (result.task_dir / "SUCCESS").is_file()
    assert (failed / "old-error.json").read_text() == "old"


@pytest.mark.parametrize("failure_point", ["remove", "rename_copy", "write"])
def test_failure_recording_never_masks_original_exception(
    planned_run, fake_processor, monkeypatch, failure_point
):
    failed = planned_run.tasks / "retina_001.failed"
    if failure_point == "remove":
        failed.mkdir(parents=True)
        (failed / "stale.txt").write_text("stale")
        real_rmtree = fake_processor.shutil.rmtree

        def fail_remove(path, *args, **kwargs):
            if Path(path) == failed:
                raise PermissionError("remove denied")
            return real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(fake_processor.shutil, "rmtree", fail_remove)
    elif failure_point == "rename_copy":
        real_rename = Path.rename
        real_copytree = fake_processor.shutil.copytree

        def fail_rename(self, target):
            if Path(target) == failed:
                raise OSError("cross-device")
            return real_rename(self, target)

        def fail_copy(source, destination, *args, **kwargs):
            if Path(destination) == failed:
                raise PermissionError("copy denied")
            return real_copytree(source, destination, *args, **kwargs)

        monkeypatch.setattr(Path, "rename", fail_rename)
        monkeypatch.setattr(fake_processor.shutil, "copytree", fail_copy)
    else:
        real_write_error = fake_processor._write_error

        def fail_primary_write(path, error, *args, **kwargs):
            if Path(path) == failed / "error.json":
                raise PermissionError("error write denied")
            return real_write_error(path, error, *args, **kwargs)

        monkeypatch.setattr(fake_processor, "_write_error", fail_primary_write)
    monkeypatch.setattr(fake_processor, "process_retina_stack", Mock(side_effect=MemoryError("original boom")))
    with pytest.raises(MemoryError, match="original boom") as caught:
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    error_path = Path(getattr(caught.value, "error_path"))
    assert error_path.parent == planned_run.tasks / ".errors"
    payload = json.loads(error_path.read_text())
    assert payload["type"] == "MemoryError"
    assert payload["message"] == "original boom"
    assert payload["recording_errors"]


def test_total_failure_recording_preserves_original_with_notes(planned_run, fake_processor, monkeypatch):
    monkeypatch.setattr(fake_processor, "process_retina_stack", Mock(side_effect=MemoryError("original boom")))
    monkeypatch.setattr(fake_processor, "_write_error", Mock(side_effect=PermissionError("all writes denied")))
    with pytest.raises(MemoryError, match="original boom") as caught:
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    assert any("failure recording" in note for note in getattr(caught.value, "__notes__", ()))


@pytest.mark.parametrize("cleanup_point", ["close", "unlink"])
@pytest.mark.parametrize("processing_fails", [False, True])
def test_lock_cleanup_failure_never_masks_task_outcome(
    planned_run, fake_processor, monkeypatch, processing_fails, cleanup_point
):
    if cleanup_point == "unlink":
        real_unlink = Path.unlink

        def unlink_then_fail(self, *args, **kwargs):
            result = real_unlink(self, *args, **kwargs)
            if self.suffix == ".lock":
                raise PermissionError("lock unlink reported failure")
            return result

        monkeypatch.setattr(Path, "unlink", unlink_then_fail)
    else:
        real_close = fake_processor.os.close

        def close_then_fail(descriptor):
            real_close(descriptor)
            raise PermissionError("lock close reported failure")

        monkeypatch.setattr(fake_processor.os, "close", close_then_fail)
    if processing_fails:
        monkeypatch.setattr(fake_processor, "process_retina_stack", Mock(side_effect=MemoryError("process boom")))
        with pytest.raises(MemoryError, match="process boom"):
            fake_processor.run_nucleus_task(planned_run.manifest, 0)
    else:
        result = fake_processor.run_nucleus_task(planned_run.manifest, 0)
        assert result.status == "processed"
        assert (result.task_dir / "SUCCESS").is_file()
    lock_errors = list((planned_run.tasks / ".errors").glob("*lock*.json"))
    assert len(lock_errors) == 1


def test_error_json_serializes_exception_notes(planned_run, fake_processor, monkeypatch):
    error = RuntimeError("noted failure")
    error.add_note("original output preserved at: private-backup")
    monkeypatch.setattr(fake_processor, "process_retina_stack", Mock(side_effect=error))
    with pytest.raises(RuntimeError):
        fake_processor.run_nucleus_task(planned_run.manifest, 0)
    payload = json.loads((planned_run.tasks / "retina_001.failed" / "error.json").read_text())
    assert payload["notes"] == ["original output preserved at: private-backup"]


def test_worker_scratch_copies_only_required_inputs_and_publishes(planned_run, fake_processor, tmp_path):
    extra = planned_run.input_file.parent / "shared-not-required.bin"
    extra.write_bytes(b"keep")
    scratch = tmp_path / "scratch"
    result = fake_processor.run_nucleus_task(planned_run.manifest, 0, scratch_dir=scratch)
    assert result.task_dir == planned_run.tasks / "retina_001"
    assert result.task_dir.joinpath("SUCCESS").is_file()
    assert extra.read_bytes() == b"keep"
    assert not any(path.name == extra.name for path in scratch.rglob("*"))


def test_worker_scratch_failure_copies_partial_output_to_failed(planned_run, fake_processor, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        output = Path(args[5])
        (output / "partial.bin").write_bytes(b"partial")
        raise MemoryError("scratch boom")

    monkeypatch.setattr(fake_processor, "process_retina_stack", fail)
    real_replace = Path.replace

    def cross_volume_replace(self, target):
        if "scratch" in self.parts and str(target).endswith(".failed"):
            raise OSError("different volume")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", cross_volume_replace)
    with pytest.raises(MemoryError, match="scratch boom"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, scratch_dir=tmp_path / "scratch")
    failed = planned_run.tasks / "retina_001.failed"
    assert (failed / "partial.bin").read_bytes() == b"partial"
    assert not (failed / "SUCCESS").exists()


def test_worker_validates_staged_scratch_inputs_before_processing(planned_run, fake_processor, tmp_path, monkeypatch):
    real_copy2 = fake_processor.shutil.copy2
    corrupted = False

    def corrupt_one_copy(source, destination):
        nonlocal corrupted
        result = real_copy2(source, destination)
        if not corrupted:
            Path(destination).write_bytes(b"corrupt staged copy")
            corrupted = True
        return result

    monkeypatch.setattr(fake_processor.shutil, "copy2", corrupt_one_copy)
    fake_processor.process_retina_stack = Mock()
    with pytest.raises(ValueError, match="fingerprint"):
        fake_processor.run_nucleus_task(planned_run.manifest, 0, scratch_dir=tmp_path / "scratch")
    fake_processor.process_retina_stack.assert_not_called()


def test_nuclei_worker_cli_status_and_structured_failure_path(planned_run, fake_processor, capsys):
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Nucleus task complete: index=0; retina=retina_001; status=processed\n"
    assert captured.err == ""
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Nucleus task complete: index=0; retina=retina_001; status=skipped\n"
    assert captured.err == ""
    (planned_run.tasks / "retina_001" / "nuclei_features.csv").write_text("corrupt")
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) != 0
    captured = capsys.readouterr()
    error_path = planned_run.tasks / "retina_001.failed" / "error.json"
    assert captured.out == ""
    assert captured.err == (
        f"Nucleus task failed: error={error_path}; "
        "original=ValueError: task checksum mismatch: nuclei_features.csv\n"
    )


def test_nuclei_worker_cli_early_failure_uses_manifest_run_dir(planned_run, capsys):
    payload = json.loads(planned_run.manifest.read_text())
    payload["run_dir"] = "../early-run"
    payload["package_version"] = "999.0"
    planned_run.manifest.write_text(json.dumps(payload))
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 1
    expected = planned_run.manifest.parent.parent / "early-run" / "tasks" / "retina_001.failed" / "error.json"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"Nucleus task failed: error={expected.resolve()}; "
        "original=ValueError: manifest package version mismatch\n"
    )
    assert json.loads(expected.read_text())["type"] == "ValueError"


def test_nuclei_worker_cli_primary_recording_failure_uses_temp_fallback(
    planned_run, monkeypatch, tmp_path, capsys
):
    payload = json.loads(planned_run.manifest.read_text())
    payload["package_version"] = "999.0"
    planned_run.manifest.write_text(json.dumps(payload))
    primary_parent = planned_run.tasks / "retina_001.failed"
    real_mkdir = Path.mkdir

    def fail_primary_mkdir(self, *args, **kwargs):
        if self == primary_parent:
            raise PermissionError("primary mkdir denied")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_primary_mkdir)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "os-temp"))
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("Nucleus task failed: error=")
    assert captured.err.endswith("; original=ValueError: manifest package version mismatch\n")
    error_text = captured.err.split("error=", 1)[1].split("; original=", 1)[0]
    error_path = Path(error_text)
    assert error_path.is_file()
    assert error_path.is_relative_to(tmp_path / "os-temp")


def test_nuclei_worker_cli_total_recording_failure_reports_original(
    planned_run, monkeypatch, capsys
):
    payload = json.loads(planned_run.manifest.read_text())
    payload["package_version"] = "999.0"
    planned_run.manifest.write_text(json.dumps(payload))
    monkeypatch.setattr(Path, "write_text", Mock(side_effect=PermissionError("all writes denied")))
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Nucleus task failed: error=unavailable; "
        "original=ValueError: manifest package version mismatch\n"
    )


def test_nuclei_worker_cli_path_lookup_failures_report_original(
    planned_run, monkeypatch, capsys
):
    payload = json.loads(planned_run.manifest.read_text())
    payload["package_version"] = "999.0"
    planned_run.manifest.write_text(json.dumps(payload))
    from ib4mask import cli

    monkeypatch.setattr(
        cli, "_worker_fallback_error_path", Mock(side_effect=OSError("resolve denied"))
    )
    monkeypatch.setattr(tempfile, "gettempdir", Mock(side_effect=OSError("temp denied")))
    assert main(["nuclei-worker", str(planned_run.manifest), "--index", "0"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Nucleus task failed: error=unavailable; "
        "original=ValueError: manifest package version mismatch\n"
    )


def test_nuclei_worker_force_help_describes_all_replacement_states(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["nuclei-worker", "--help"])
    assert caught.value.code == 0
    assert "valid, corrupt, or incomplete" in capsys.readouterr().out

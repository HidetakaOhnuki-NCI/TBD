from __future__ import annotations

import csv
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
from typing import Literal
from uuid import uuid4

from . import __version__
from .nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    load_manifest,
    manifest_hash,
)
from .nucleus_worker import (
    _assert_safe_tree,
    _canonical_json,
    _config,
    _is_reparse_point,
    _rename_directory,
    _task_lock,
    _validate_task_shape,
    _validate_output,
)


FINAL_BUNDLE_SCHEMA_VERSION = 1


class FinalizeIncompleteError(RuntimeError):
    """Raised when one or more expected worker tasks cannot be aggregated."""


@dataclass(frozen=True)
class TaskValidation:
    task_index: int
    retina_id: str
    state: Literal["valid", "missing", "failed", "incompatible"]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FinalizeResult:
    output_dir: Path
    feature_csv: Path
    retina_count: int
    nucleus_count: int
    manifest_hash: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _failed_reason(failed_dir: Path) -> str:
    error_path = failed_dir / "error.json"
    try:
        payload = json.loads(error_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return f"worker failure output exists: {failed_dir.name}"
    message = payload.get("message")
    return f"worker failed: {message}" if isinstance(message, str) and message else "worker failed"


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _assert_non_reparse_ancestors(path: Path) -> None:
    candidate = _absolute(path)
    for ancestor in (candidate, *candidate.parents):
        if _is_reparse_point(ancestor):
            raise ValueError(f"reparse path component is unsafe: {ancestor}")


def _assert_safe_child(path: Path, root: Path, *, label: str) -> Path:
    root_absolute = _absolute(root)
    path_absolute = _absolute(path)
    try:
        path_absolute.relative_to(root_absolute)
    except ValueError as error:
        raise ValueError(f"{label} is outside run directory") from error
    _assert_non_reparse_ancestors(root_absolute)
    _assert_non_reparse_ancestors(path_absolute)
    root_resolved = root_absolute.resolve(strict=True)
    existing = path_absolute
    while not existing.exists() and not _is_reparse_point(existing):
        if existing == root_absolute:
            break
        existing = existing.parent
    try:
        existing.resolve(strict=True).relative_to(root_resolved)
    except (OSError, ValueError) as error:
        raise ValueError(f"{label} resolves outside run directory") from error
    return path_absolute


def _safe_mkdir(path: Path, root: Path, *, label: str) -> Path:
    destination = _assert_safe_child(path, root, label=label)
    destination.mkdir(parents=True, exist_ok=True)
    _assert_safe_child(destination, root, label=label)
    if not destination.is_dir():
        raise ValueError(f"{label} is not a directory")
    return destination


def _required_artifacts(task: NucleusTask) -> set[str]:
    return {
        f"masks/{task.retina_id}_smooth_IB4_cytoplasm_mask.tif",
        f"masks/{task.retina_id}_nuclei_labels.tif",
        f"masks/{task.retina_id}_DAPI_nuclear_support.tif",
        f"qc/{task.retina_id}_nuclei_projection.png",
        *(f"qc/{task.retina_id}_nuclei_z{plane:02d}.png" for plane in range(len(task.plane_z))),
    }


def _validate_artifact_contract(task_dir: Path, task: NucleusTask) -> None:
    expected = _required_artifacts(task)
    actual: set[str] = set()
    for directory_name in ("masks", "qc"):
        root = task_dir / directory_name
        if not root.is_dir() or _is_reparse_point(root):
            raise ValueError(f"required {directory_name} directory is missing or unsafe")
        actual.update(
            path.relative_to(task_dir).as_posix()
            for path in root.rglob("*")
            if path.is_file()
        )
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if unexpected:
            details.append("unexpected=" + ",".join(unexpected))
        raise ValueError("task artifact contract mismatch; " + "; ".join(details))


def _validate_scientific_state(result: dict[str, object], task: NucleusTask) -> None:
    state = result.get("scientific_state")
    if not isinstance(state, dict):
        raise ValueError("task scientific state is invalid")
    if state.get("stack_id") != task.retina_id:
        raise ValueError("task scientific-state stack ID does not match manifest")
    if not isinstance(state.get("calibration"), dict):
        raise ValueError("task scientific-state calibration is invalid")
    fingerprints = state.get("source_fingerprints")
    if not isinstance(fingerprints, list) or len(fingerprints) != 3 * len(task.plane_z):
        raise ValueError("task scientific-state source fingerprints are invalid")
    if any(not isinstance(item, dict) for item in fingerprints):
        raise ValueError("task scientific-state source fingerprints are invalid")
    if not isinstance(state.get("metadata_fingerprint"), dict):
        raise ValueError("task scientific-state metadata fingerprint is invalid")
    planes = state.get("planes")
    if not isinstance(planes, list) or len(planes) != len(task.plane_z):
        raise ValueError("task scientific-state plane count does not match manifest")
    if any(not isinstance(item, dict) for item in planes):
        raise ValueError("task scientific-state plane metadata is invalid")
    if tuple(item.get("z_index") for item in planes) != task.plane_z:
        raise ValueError("task scientific-state plane Z indices do not match manifest")


def _validate_local_ids(path: Path) -> None:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError("task feature CSV header is missing")
            rows = list(reader)
    except OSError as error:
        raise ValueError("task feature CSV is unavailable") from error
    ids: list[int] = []
    for row in rows:
        raw = row.get("nucleus_id", "")
        try:
            value = int(raw)
        except (TypeError, ValueError) as error:
            raise ValueError("task feature CSV nucleus IDs must be positive integers") from error
        if value <= 0 or str(value) != raw.strip():
            raise ValueError("task feature CSV nucleus IDs must be canonical positive integers")
        ids.append(value)
    if len(ids) != len(set(ids)):
        raise ValueError("task feature CSV nucleus IDs are duplicated")


def validate_task_output(
    task_dir: Path | str, manifest: NucleusRunManifest, task: NucleusTask
) -> TaskValidation:
    directory = Path(task_dir)
    failed_dir = directory.with_name(f"{task.retina_id}.failed")
    try:
        _assert_non_reparse_ancestors(directory)
        _assert_non_reparse_ancestors(failed_dir)
    except ValueError as error:
        return TaskValidation(task.index, task.retina_id, "incompatible", (str(error),))
    if not directory.exists() and not _is_reparse_point(directory):
        if failed_dir.exists() or _is_reparse_point(failed_dir):
            return TaskValidation(task.index, task.retina_id, "failed", (_failed_reason(failed_dir),))
        return TaskValidation(task.index, task.retina_id, "missing", ("task output directory is missing",))
    reasons: list[str] = []
    try:
        _validate_task_shape(task)
        _assert_safe_tree(directory)
        result = _validate_output(
            directory,
            manifest,
            task,
            manifest_hash(manifest),
            require_success=True,
        )
        _validate_local_ids(directory / "nuclei_features.csv")
        _validate_artifact_contract(directory, task)
        _validate_scientific_state(result, task)
    except (OSError, ValueError) as error:
        reasons.append(str(error))
    if reasons:
        return TaskValidation(task.index, task.retina_id, "incompatible", tuple(reasons))
    return TaskValidation(task.index, task.retina_id, "valid", ())


def _read_feature_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("task feature CSV header is missing")
        return list(reader.fieldnames), list(reader)


def _write_feature_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _task_checksums(task_dirs: list[tuple[NucleusTask, Path]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for task, task_dir in task_dirs:
        entries: dict[str, str] = {}
        for line in (task_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            digest, relative = line.split("  ", 1)
            entries[relative] = digest
        result[task.retina_id] = {
            "task_index": task.index,
            "checksums": dict(sorted(entries.items())),
        }
    return result


def _environment() -> dict[str, object]:
    dependencies: dict[str, str] = {}
    for name in ("numpy", "scipy", "scikit-image", "tifffile"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "package_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependencies,
    }


def _generation_token(task_dir: Path) -> tuple[bytes, bytes, bool]:
    return (
        (task_dir / "checksums.sha256").read_bytes(),
        (task_dir / "retina_result.json").read_bytes(),
        (task_dir / "SUCCESS").is_file() and not _is_reparse_point(task_dir / "SUCCESS"),
    )


def _snapshot_tasks(
    tasks_dir: Path,
    snapshot_root: Path,
    manifest: NucleusRunManifest,
) -> tuple[tuple[TaskValidation, ...], dict[str, Path]]:
    ordered = sorted(manifest.tasks, key=lambda item: item.retina_id)
    validations: list[TaskValidation] = []
    snapshots: dict[str, Path] = {}
    with ExitStack() as locks:
        for task in ordered:
            locks.enter_context(_task_lock(tasks_dir, task.retina_id))
        _assert_safe_child(tasks_dir / ".locks", tasks_dir, label="task lock directory")
        for task in ordered:
            source = tasks_dir / task.retina_id
            validation = validate_task_output(source, manifest, task)
            if validation.state != "valid":
                validations.append(validation)
                continue
            snapshot = snapshot_root / task.retina_id
            try:
                before = _generation_token(source)
                _assert_safe_tree(source)
                shutil.copytree(source, snapshot)
                _assert_safe_tree(snapshot)
                snapshot_validation = validate_task_output(snapshot, manifest, task)
                source_validation = validate_task_output(source, manifest, task)
                after = _generation_token(source)
                if snapshot_validation.state != "valid":
                    raise ValueError("task snapshot is incompatible: " + ", ".join(snapshot_validation.reasons))
                if source_validation.state != "valid" or before != after:
                    raise ValueError("task output generation changed while snapshotting")
            except (OSError, ValueError) as error:
                if snapshot.exists() and not _is_reparse_point(snapshot):
                    _assert_safe_tree(snapshot)
                    shutil.rmtree(snapshot)
                validations.append(
                    TaskValidation(task.index, task.retina_id, "incompatible", (str(error),))
                )
                continue
            validations.append(validation)
            snapshots[task.retina_id] = snapshot
    by_index = {item.task_index: item for item in validations}
    return tuple(by_index[task.index] for task in sorted(manifest.tasks, key=lambda item: item.index)), snapshots


def _atomic_publish(src: Path, dst: Path) -> None:
    if dst.exists() or _is_reparse_point(dst):
        raise FileExistsError(f"final destination already exists: {dst}")
    _rename_directory(src, dst)


def _publish_bundle(src: Path, dst: Path, *, force: bool) -> None:
    final_dir = dst.parent
    _assert_safe_child(src, final_dir, label="temporary final bundle")
    _assert_safe_child(dst, final_dir, label="final bundle")
    _assert_safe_tree(src)
    backup: Path | None = None
    if dst.exists() or _is_reparse_point(dst):
        if _is_reparse_point(dst):
            raise ValueError("final destination is a symlink or reparse point")
        _assert_safe_tree(dst)
        if not force:
            raise FileExistsError(f"final output already exists; use --force to replace: {dst}")
        backup = dst.with_name(f".{dst.name}.backup.{uuid4().hex}")
        _assert_safe_child(backup, final_dir, label="final bundle backup")
        _rename_directory(dst, backup)
    try:
        _atomic_publish(src, dst)
    except Exception as publish_error:
        if backup is not None:
            try:
                _rename_directory(backup, dst)
            except Exception as rollback_error:
                rollback_error.add_note(f"original publication failure: {publish_error}")
                rollback_error.add_note(f"original bundle preserved at: {backup}")
                raise rollback_error from publish_error
        raise
    if backup is not None:
        try:
            _assert_safe_child(backup, final_dir, label="final bundle backup")
            _assert_safe_tree(backup)
            shutil.rmtree(backup)
        except OSError:
            pass


def _write_report(
    run_dir: Path,
    final_dir: Path,
    validations: tuple[TaskValidation, ...],
    current_hash: str,
    config_hash: str,
) -> Path:
    _assert_safe_child(final_dir, run_dir, label="final directory")
    report = {
        "schema_version": FINAL_BUNDLE_SCHEMA_VERSION,
        "manifest_hash": current_hash,
        "config_hash": config_hash,
        "task_count": len(validations),
        "tasks": [asdict(item) for item in validations],
        "suggested_rerun_indices": [
            item.task_index for item in validations if item.state != "valid"
        ],
        "created_at": _utc_now(),
    }
    path = final_dir / "finalize_report.json"
    _assert_safe_child(path, run_dir, label="finalize report")
    _atomic_text(path, _canonical_json(report) + "\n")
    return path


def finalize_nucleus_run(
    manifest_path: Path | str, force: bool = False
) -> FinalizeResult:
    lexical_manifest_path = _absolute(Path(manifest_path))
    _assert_non_reparse_ancestors(lexical_manifest_path)
    path = lexical_manifest_path.resolve(strict=True)
    manifest = load_manifest(path)
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError("manifest schema version mismatch")
    if manifest.package_version != __version__:
        raise ValueError("manifest package version mismatch")
    _config(manifest)
    run_dir_lexical = _absolute(
        path.parent / Path(*PurePosixPath(manifest.run_dir).parts)
    )
    _assert_non_reparse_ancestors(run_dir_lexical)
    run_dir = run_dir_lexical.resolve(strict=True)
    if not run_dir.is_dir():
        raise ValueError("run directory is unavailable")
    tasks_dir = _safe_mkdir(run_dir / "tasks", run_dir, label="tasks directory")
    final_dir = _safe_mkdir(run_dir / "final", run_dir, label="final directory")
    temp_root = run_dir / "final" / ".tmp"
    _assert_safe_child(temp_root, run_dir, label="final temporary directory")
    current_hash = manifest_hash(manifest)
    resolved_path = run_dir / "resolved_config.json"
    _assert_safe_child(resolved_path, run_dir, label="resolved configuration")
    try:
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("resolved_config.json is missing or invalid") from error
    if resolved != manifest.config:
        raise ValueError("resolved_config.json does not match manifest config")

    destination = final_dir / "endothelial_nuclei"
    _assert_safe_child(destination, run_dir, label="final bundle")
    if (destination.exists() or _is_reparse_point(destination)) and not force:
        raise FileExistsError(f"final output already exists; use --force to replace: {destination}")
    temp_root = _safe_mkdir(temp_root, run_dir, label="final temporary directory")
    temporary = temp_root / f"endothelial_nuclei.{uuid4().hex}"
    _assert_safe_child(temporary, run_dir, label="temporary final bundle")
    rows: list[dict[str, str]] = []
    try:
        temporary.mkdir()
        _assert_safe_child(temporary, run_dir, label="temporary final bundle")
        snapshot_root = temporary / ".task-snapshots"
        snapshot_root.mkdir()
        _assert_safe_child(snapshot_root, run_dir, label="task snapshot directory")
        validations, snapshots = _snapshot_tasks(tasks_dir, snapshot_root, manifest)
        _write_report(run_dir, final_dir, validations, current_hash, manifest.config_hash)
        invalid = [item for item in validations if item.state != "valid"]
        if invalid:
            detail = "; ".join(
                f"{item.retina_id} ({item.state}: {', '.join(item.reasons)})"
                for item in invalid
            )
            raise FinalizeIncompleteError(f"nucleus run is incomplete: {detail}")

        (temporary / "candidates").mkdir()
        (temporary / "masks").mkdir()
        (temporary / "qc").mkdir()
        (temporary / "provenance").mkdir()
        fields: list[str] | None = None
        snapshot_tasks = [
            (task, snapshots[task.retina_id])
            for task in sorted(manifest.tasks, key=lambda item: item.retina_id)
        ]
        for task, task_dir in snapshot_tasks:
            task_fields, task_rows = _read_feature_rows(task_dir / "nuclei_features.csv")
            if fields is None:
                fields = task_fields
            elif task_fields != fields:
                raise ValueError(f"task feature CSV columns differ for {task.retina_id}")
            rows.extend(task_rows)
            shutil.copytree(task_dir / "masks", temporary / "masks" / task.retina_id)
            shutil.copytree(task_dir / "qc", temporary / "qc" / task.retina_id)
        rows.sort(key=lambda row: (row["retina_id"], int(row["nucleus_id"])))
        feature_csv = temporary / "candidates" / "nuclei_features.csv"
        _write_feature_rows(feature_csv, fields or ["retina_id", "nucleus_id"], rows)
        project = {
            "schema_version": FINAL_BUNDLE_SCHEMA_VERSION,
            "manifest_hash": current_hash,
            "config_hash": manifest.config_hash,
            "candidates": "candidates/nuclei_features.csv",
            "masks": "masks",
            "qc": "qc",
            "retinas": [task.retina_id for task in sorted(manifest.tasks, key=lambda item: item.retina_id)],
        }
        (temporary / "project.json").write_text(_canonical_json(project) + "\n", encoding="utf-8")
        shutil.copy2(path, temporary / "provenance" / "manifest.json")
        shutil.copy2(resolved_path, temporary / "provenance" / "resolved_config.json")
        (temporary / "provenance" / "task_checksums.json").write_text(
            _canonical_json(_task_checksums(snapshot_tasks)) + "\n", encoding="utf-8"
        )
        (temporary / "provenance" / "environment.json").write_text(
            _canonical_json(_environment()) + "\n", encoding="utf-8"
        )
        _assert_safe_child(snapshot_root, run_dir, label="task snapshot directory")
        _assert_safe_tree(snapshot_root)
        shutil.rmtree(snapshot_root)
        ready = {
            "schema_version": FINAL_BUNDLE_SCHEMA_VERSION,
            "manifest_hash": current_hash,
            "config_hash": manifest.config_hash,
            "task_count": len(manifest.tasks),
            "nucleus_count": len(rows),
            "bundle_created_at": _utc_now(),
        }
        (temporary / "READY").write_text(_canonical_json(ready) + "\n", encoding="utf-8")
        _assert_safe_tree(temporary)
        _publish_bundle(temporary, destination, force=force)
    finally:
        if temporary.exists() and not _is_reparse_point(temporary):
            _assert_safe_child(temporary, run_dir, label="temporary final bundle")
            _assert_safe_tree(temporary)
            shutil.rmtree(temporary)
    return FinalizeResult(
        output_dir=destination,
        feature_csv=destination / "candidates" / "nuclei_features.csv",
        retina_count=len(manifest.tasks),
        nucleus_count=len(rows),
        manifest_hash=current_hash,
    )

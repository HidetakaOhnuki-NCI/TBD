from __future__ import annotations

import csv
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
from typing import Literal
from uuid import uuid4

from . import __version__
from .annotations import annotation_paths
from .ib4_smoothing import Ib4SmoothingConfig
from .io import output_paths
from .nuclei import NucleiConfig
from .nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    load_manifest,
    manifest_hash,
    resolve_run_path,
)
from .nucleus_pipeline import CandidatePipelineConfig, process_retina_stack
from .stack_manifest import RetinaStack, discover_retina_stacks


@dataclass(frozen=True)
class WorkerResult:
    task_index: int
    retina_id: str
    status: Literal["processed", "skipped"]
    task_dir: Path
    nucleus_count: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _task_for_index(manifest: NucleusRunManifest, index: int) -> NucleusTask:
    matches = [task for task in manifest.tasks if task.index == index]
    if len(matches) != 1:
        raise IndexError(f"task index {index} does not identify exactly one manifest task")
    return matches[0]


def _roots(manifest_path: Path, manifest: NucleusRunManifest) -> dict[str, Path]:
    return {
        "input": resolve_run_path(manifest_path, manifest.input_root),
        "metadata": resolve_run_path(manifest_path, manifest.metadata_root),
        "project_inputs": resolve_run_path(manifest_path, manifest.project_inputs_root),
    }


def _identity_path(identity: str, roots: dict[str, Path]) -> Path:
    parts = PurePosixPath(identity).parts
    if len(parts) < 2 or parts[0] not in roots or ".." in parts[1:]:
        raise ValueError(f"invalid input fingerprint identity: {identity!r}")
    path = (roots[parts[0]] / Path(*parts[1:])).resolve()
    try:
        path.relative_to(roots[parts[0]].resolve())
    except ValueError as error:
        raise ValueError(f"input fingerprint escapes its root: {identity!r}") from error
    return path


def _validate_inputs(task: NucleusTask, roots: dict[str, Path]) -> None:
    expected = _required_input_identities(task)
    actual = [str(item.get("path")) for item in task.input_fingerprints]
    if len(actual) != len(set(actual)):
        raise ValueError("task contains duplicate input fingerprint identities")
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(f"task fingerprint set mismatch; missing={missing}; extra={extra}")
    seen: set[str] = set()
    for fingerprint in task.input_fingerprints:
        identity = str(fingerprint["path"])
        if identity in seen:
            raise ValueError(f"duplicate input fingerprint: {identity}")
        seen.add(identity)
        path = _identity_path(identity, roots)
        try:
            stat = path.stat()
        except OSError as error:
            raise ValueError(f"input fingerprint target is unavailable: {identity}") from error
        if int(fingerprint["size"]) != stat.st_size or int(fingerprint["mtime_ns"]) != stat.st_mtime_ns:
            raise ValueError(f"input fingerprint changed: {identity}")


def _validate_task_shape(task: NucleusTask) -> None:
    if not task.plane_z:
        raise ValueError("task plane_z must not be empty")
    if len(task.plane_z) != len(set(task.plane_z)):
        raise ValueError("task plane_z values must be unique")
    plane_count = len(task.plane_z)
    for field in ("ch00", "ch01", "ch02", "valid_roi", "ib4_mask"):
        actual = len(getattr(task, field))
        if actual != plane_count:
            raise ValueError(
                f"task {field} length {actual} does not match plane_z length {plane_count}"
            )


def _required_input_identities(task: NucleusTask) -> set[str]:
    identities = {
        *(f"input/{value}" for value in (*task.ch00, *task.ch01, *task.ch02)),
        f"metadata/{task.metadata}",
        *(f"project_inputs/{value}" for value in task.valid_roi),
        *(f"project_inputs/{value}" for value in task.ib4_mask),
        "project_inputs/per_retina_GMM_summary.csv",
    }
    expected_count = (
        len(task.ch00) + len(task.ch01) + len(task.ch02) + 1
        + len(task.valid_roi) + len(task.ib4_mask) + 1
    )
    if len(identities) != expected_count:
        raise ValueError("task fields contain duplicate required input identities")
    return identities


def _config(manifest: NucleusRunManifest) -> CandidatePipelineConfig:
    computed = hashlib.sha256(_canonical_json(manifest.config).encode("utf-8")).hexdigest()
    if computed != manifest.config_hash:
        raise ValueError("manifest config hash mismatch")
    try:
        return CandidatePipelineConfig(
            ib4=Ib4SmoothingConfig(**dict(manifest.config["ib4"])),
            nuclei=NucleiConfig(**dict(manifest.config["nuclei"])),
        )
    except (KeyError, TypeError) as error:
        raise ValueError("manifest config is invalid") from error


def _load_task_stack(task: NucleusTask, roots: dict[str, Path]) -> RetinaStack:
    stacks = discover_retina_stacks(
        roots["input"], roots["metadata"], selected_ch02_names=task.ch02
    )
    matches = [stack for stack in stacks if stack.stack_id == task.retina_id]
    if len(matches) != 1:
        raise ValueError("manifest task does not resolve to exactly one Retina stack")
    stack = matches[0]
    if tuple(plane.z_index for plane in stack.planes) != task.plane_z:
        raise ValueError("resolved Retina stack planes do not match manifest task")
    return stack


def _validate_task_bindings(
    task: NucleusTask, roots: dict[str, Path], stack: RetinaStack
) -> None:
    if len(stack.planes) != len(task.plane_z):
        raise ValueError("discovered stack plane count does not match task")
    channel_fields = ("ch00", "ch01", "ch02")
    for plane_number, plane in enumerate(stack.planes):
        for field in channel_fields:
            task_path = (roots["input"] / Path(*PurePosixPath(getattr(task, field)[plane_number]).parts)).resolve()
            if Path(getattr(plane, field)).resolve() != task_path:
                raise ValueError(f"task {field} channel does not match discovered stack")
        derived_valid = annotation_paths(
            Path(plane.ch02).name, roots["project_inputs"] / "annotations"
        ).valid_roi.resolve()
        task_valid = (
            roots["project_inputs"]
            / Path(*PurePosixPath(task.valid_roi[plane_number]).parts)
        ).resolve()
        if derived_valid != task_valid:
            raise ValueError("task valid ROI does not match the discovered ch02 input")
        derived_mask = output_paths(
            plane.ch02, roots["project_inputs"] / "results"
        ).mask.resolve()
        task_mask = (
            roots["project_inputs"]
            / Path(*PurePosixPath(task.ib4_mask[plane_number]).parts)
        ).resolve()
        if derived_mask != task_mask:
            raise ValueError("task IB4 mask does not match the discovered ch02 input")
    task_metadata = (
        roots["metadata"] / Path(*PurePosixPath(task.metadata).parts)
    ).resolve()
    if Path(stack.metadata_path).resolve() != task_metadata:
        raise ValueError("task metadata does not match the discovered stack")


def _gmm_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["input_name"]: row for row in csv.DictReader(stream)}


def _write_features(path: Path, rows: tuple[dict[str, object], ...]) -> None:
    fields = list(rows[0]) if rows else ["retina_id", "nucleus_id"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _write_checksums(task_dir: Path) -> None:
    _assert_safe_tree(task_dir)
    files = sorted(
        path for path in task_dir.rglob("*")
        if path.is_file()
        and path.relative_to(task_dir).as_posix() not in {"checksums.sha256", "SUCCESS"}
    )
    lines = [f"{_sha256(path)}  {path.relative_to(task_dir).as_posix()}" for path in files]
    _write_text(task_dir / "checksums.sha256", "\n".join(lines) + "\n")


def _verify_checksums(task_dir: Path) -> None:
    _assert_safe_tree(task_dir)
    checksum_path = task_dir / "checksums.sha256"
    if not checksum_path.is_file():
        raise ValueError("task checksum manifest is missing")
    expected: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError("task checksum manifest is malformed") from error
        if len(digest) != 64 or relative in expected:
            raise ValueError("task checksum manifest is malformed")
        expected[relative] = digest
    actual = {
        path.relative_to(task_dir).as_posix(): path
        for path in task_dir.rglob("*")
        if path.is_file()
        and path.relative_to(task_dir).as_posix() not in {"checksums.sha256", "SUCCESS"}
    }
    if set(expected) != set(actual):
        raise ValueError("task checksum file set mismatch")
    for relative, path in actual.items():
        if _sha256(path) != expected[relative]:
            raise ValueError(f"task checksum mismatch: {relative}")


def _validate_output(
    task_dir: Path,
    manifest: NucleusRunManifest,
    task: NucleusTask,
    current_manifest_hash: str,
    *,
    require_success: bool,
) -> dict[str, object]:
    if require_success and not (task_dir / "SUCCESS").is_file():
        raise ValueError("task SUCCESS marker is missing")
    _verify_checksums(task_dir)
    try:
        result = json.loads((task_dir / "retina_result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("task result metadata is invalid") from error
    expected = {
        "manifest_hash": current_manifest_hash,
        "config_hash": manifest.config_hash,
        "package_version": manifest.package_version,
        "task_index": task.index,
        "retina_id": task.retina_id,
        "input_fingerprints": list(task.input_fingerprints),
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("task result metadata does not match manifest")
    if type(result.get("nucleus_count")) is not int or result["nucleus_count"] < 0:
        raise ValueError("task result nucleus count is invalid")
    for field in ("started_at", "completed_at"):
        value = result.get(field)
        if not isinstance(value, str):
            raise ValueError(f"task {field} timestamp is missing")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"task {field} timestamp is invalid") from error
        if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise ValueError(f"task {field} timestamp must be UTC")
    scientific_state = result.get("scientific_state")
    if not isinstance(scientific_state, dict):
        raise ValueError("task scientific state is invalid")
    scientific_count = scientific_state.get("nucleus_count")
    if type(scientific_count) is not int or scientific_count < 0:
        raise ValueError("task scientific-state nucleus count is invalid")
    if scientific_count != result["nucleus_count"]:
        raise ValueError("task scientific-state nucleus count mismatch")
    _validate_features(task_dir / "nuclei_features.csv", task, int(result["nucleus_count"]))
    return result


def _validate_features(path: Path, task: NucleusTask, nucleus_count: int) -> None:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not {"retina_id", "nucleus_id"}.issubset(reader.fieldnames):
                raise ValueError("task feature CSV columns are invalid")
            rows = list(reader)
    except OSError as error:
        raise ValueError("task feature CSV is unavailable") from error
    ids = [row.get("nucleus_id", "") for row in rows]
    if any(row.get("retina_id") != task.retina_id for row in rows):
        raise ValueError("task feature CSV Retina ID mismatch")
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("task feature CSV nucleus IDs are invalid or duplicated")
    if len(rows) != nucleus_count:
        raise ValueError("task feature CSV nucleus count mismatch")


def _assert_safe_tree(root: Path) -> None:
    if _is_reparse_point(root):
        raise ValueError(f"symlink or reparse point is not allowed in task output: {root.name}")
    if not root.exists():
        return
    resolved_root = root.resolve()
    for directory, names, files in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in (*names, *files):
            path = directory_path / name
            if _is_reparse_point(path):
                raise ValueError(
                    "symlink or reparse point is not allowed in task output: "
                    f"{path.relative_to(root).as_posix()}"
                )
            try:
                path.resolve().relative_to(resolved_root)
            except ValueError as error:
                raise ValueError("task output path escapes task directory") from error


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction) and is_junction():
        return True
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except (OSError, TypeError):
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _ensure_safe_directory(path: Path, parent: Path) -> None:
    if _is_reparse_point(path):
        raise ValueError(f"reparse directory is not allowed: {path.name}")
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError as error:
        raise ValueError(f"directory escapes its parent: {path.name}") from error


def _rename_directory(src: Path, dst: Path) -> Path:
    for attempt in range(3):
        try:
            return src.rename(dst)
        except PermissionError as error:
            transient = os.name == "nt" and getattr(error, "winerror", None) == 5
            if not transient or attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))
    raise AssertionError("unreachable")


def _atomic_publish(src: Path, dst: Path) -> None:
    if dst.exists() or _is_reparse_point(dst):
        raise FileExistsError(f"task destination already exists: {dst.name}")
    _rename_directory(src, dst)


def _publish_task(src: Path, dst: Path, *, force: bool) -> Path | None:
    backup: Path | None = None
    if dst.exists() or _is_reparse_point(dst):
        if _is_reparse_point(dst):
            raise ValueError("symlink task destination cannot be replaced")
        if not force:
            raise FileExistsError(f"task destination already exists: {dst.name}")
        backup = dst.with_name(f".{dst.name}.backup.{uuid4().hex}")
        _rename_directory(dst, backup)
    try:
        _atomic_publish(src, dst)
    except Exception as publish_error:
        if backup is not None:
            try:
                _rename_directory(backup, dst)
            except Exception as rollback_error:
                rollback_error.add_note(f"original publication failure: {publish_error}")
                rollback_error.add_note(f"original output preserved at: {backup}")
                raise rollback_error from publish_error
        raise
    if backup is not None:
        try:
            shutil.rmtree(backup)
        except Exception:
            # Publication is already complete. Preserve the backup for diagnosis.
            return backup
    return None


@contextmanager
def _task_lock(tasks_dir: Path, retina_id: str, timeout_seconds: float = 300.0):
    lock_dir = tasks_dir / ".locks"
    _ensure_safe_directory(lock_dir, tasks_dir)
    lock_path = lock_dir / f"{retina_id}.lock"
    deadline = time.monotonic() + timeout_seconds
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for nucleus task lock: {retina_id}")
            time.sleep(0.05)
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        yield
    finally:
        cleanup_errors: list[Exception] = []
        try:
            os.close(descriptor)
        except Exception as error:
            cleanup_errors.append(error)
        try:
            lock_path.unlink(missing_ok=True)
        except Exception as error:
            cleanup_errors.append(error)
        if cleanup_errors:
            _record_lock_cleanup(tasks_dir, retina_id, cleanup_errors)


def _record_lock_cleanup(
    tasks_dir: Path, retina_id: str, cleanup_errors: list[Exception]
) -> None:
    try:
        error_dir = tasks_dir / ".errors"
        _ensure_safe_directory(error_dir, tasks_dir)
        path = error_dir / f"{retina_id}.lock.{uuid4().hex}.json"
        _write_error(path, cleanup_errors[0], cleanup_errors[1:])
    except Exception:
        pass


def _record_failure(
    source: Path | None, failed: Path, error: Exception
) -> Path | None:
    recording_errors: list[Exception] = []
    try:
        if _is_reparse_point(failed):
            raise ValueError("failed task path is a reparse point")
        if failed.exists():
            _assert_safe_tree(failed)
            shutil.rmtree(failed)
        if source is not None and source.exists():
            try:
                source.rename(failed)
            except OSError as rename_error:
                recording_errors.append(rename_error)
                shutil.copytree(source, failed)
                shutil.rmtree(source)
        else:
            failed.mkdir(parents=True)
        success = failed / "SUCCESS"
        if success.exists() or _is_reparse_point(success):
            success.unlink()
        error_path = failed / "error.json"
        _write_error(error_path, error, recording_errors)
        setattr(error, "error_path", error_path)
        return error_path
    except Exception as recording_error:
        recording_errors.append(recording_error)
    try:
        error_dir = failed.parent / ".errors"
        _ensure_safe_directory(error_dir, failed.parent)
        fallback = error_dir / f"{failed.name}.{uuid4().hex}.error.json"
        _write_error(fallback, error, recording_errors)
        setattr(error, "error_path", fallback)
        return fallback
    except Exception as fallback_error:
        recording_errors.append(fallback_error)
        for item in recording_errors:
            try:
                error.add_note(
                    f"failure recording error: {type(item).__name__}: {item}"
                )
            except Exception:
                pass
        return None


def _write_error(
    error_path: Path,
    error: Exception,
    recording_errors: list[Exception] | tuple[Exception, ...] = (),
) -> None:
    _write_text(error_path, _canonical_json({
        "type": type(error).__name__,
        "message": str(error),
        "notes": list(getattr(error, "__notes__", ())),
        "recording_errors": [
            {"type": type(item).__name__, "message": str(item)}
            for item in recording_errors
        ],
        "failed_at": _utc_now(),
    }) + "\n")


def _stage_inputs(task: NucleusTask, roots: dict[str, Path], stage: Path) -> dict[str, Path]:
    staged = {name: stage / name for name in roots}
    for fingerprint in task.input_fingerprints:
        identity = str(fingerprint["path"])
        source = _identity_path(identity, roots)
        parts = PurePosixPath(identity).parts
        destination = staged[parts[0]] / Path(*parts[1:])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return staged


def run_nucleus_task(
    manifest_path: Path | str,
    index: int,
    force: bool = False,
    scratch_dir: Path | str | None = None,
) -> WorkerResult:
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError("manifest schema version mismatch")
    if manifest.package_version != __version__:
        raise ValueError("manifest package version mismatch")
    task = _task_for_index(manifest, index)
    run_dir = resolve_run_path(manifest_path, manifest.run_dir)
    tasks_dir = run_dir / "tasks"
    _ensure_safe_directory(tasks_dir, run_dir)
    with _task_lock(tasks_dir, task.retina_id):
        return _run_locked_task(
            manifest_path, manifest, task, index, force, scratch_dir, tasks_dir
        )


def _run_locked_task(
    manifest_path: Path,
    manifest: NucleusRunManifest,
    task: NucleusTask,
    index: int,
    force: bool,
    scratch_dir: Path | str | None,
    tasks_dir: Path,
) -> WorkerResult:
    final = tasks_dir / task.retina_id
    failed = tasks_dir / f"{task.retina_id}.failed"
    current_hash = manifest_hash(manifest)
    source_for_failure: Path | None = None
    scratch_stage: Path | None = None
    try:
        _validate_task_shape(task)
        config = _config(manifest)
        roots = _roots(manifest_path, manifest)
        _validate_inputs(task, roots)
        if final.exists() or final.is_symlink():
            _assert_safe_tree(final)
            try:
                existing = _validate_output(final, manifest, task, current_hash, require_success=True)
            except ValueError:
                if not force:
                    raise
            else:
                if not force:
                    return WorkerResult(index, task.retina_id, "skipped", final, int(existing["nucleus_count"]))

        temp_root = tasks_dir / ".tmp"
        _ensure_safe_directory(temp_root, tasks_dir)
        publish_temp = temp_root / f"{task.retina_id}.{uuid4().hex}"
        processing_dir = publish_temp
        processing_roots = roots
        if scratch_dir is not None:
            scratch_root = Path(scratch_dir).absolute()
            _ensure_safe_directory(scratch_root, scratch_root.parent)
            scratch_stage = scratch_root / f"{task.retina_id}.{uuid4().hex}"
            _ensure_safe_directory(scratch_stage, scratch_root)
            processing_roots = _stage_inputs(task, roots, scratch_stage)
            _validate_inputs(task, processing_roots)
            processing_dir = scratch_stage / "task-output"
        _ensure_safe_directory(processing_dir, processing_dir.parent)
        source_for_failure = processing_dir
        started_at = _utc_now()
        stack = _load_task_stack(task, processing_roots)
        _validate_task_bindings(task, processing_roots, stack)
        result = process_retina_stack(
            stack,
            processing_roots["project_inputs"] / "annotations",
            processing_roots["project_inputs"] / "results",
            _gmm_rows(processing_roots["project_inputs"] / "per_retina_GMM_summary.csv"),
            config,
            processing_dir,
        )
        _assert_safe_tree(processing_dir)
        if result.retina_id != task.retina_id:
            raise ValueError("processor returned the wrong Retina ID")
        for artifact in result.artifact_paths:
            try:
                Path(artifact).resolve().relative_to(processing_dir.resolve())
            except ValueError as error:
                raise ValueError("processor artifact escapes task output") from error
        nucleus_count = len(result.feature_rows)
        _write_features(processing_dir / "nuclei_features.csv", result.feature_rows)
        metadata = {
            "manifest_hash": current_hash,
            "config_hash": manifest.config_hash,
            "package_version": manifest.package_version,
            "task_index": task.index,
            "retina_id": task.retina_id,
            "input_fingerprints": list(task.input_fingerprints),
            "started_at": started_at,
            "completed_at": _utc_now(),
            "nucleus_count": nucleus_count,
            "scientific_state": result.retina_state,
        }
        _write_text(processing_dir / "retina_result.json", _canonical_json(metadata) + "\n")
        premature_success = processing_dir / "SUCCESS"
        if premature_success.exists() or _is_reparse_point(premature_success):
            raise ValueError("processor must not create the root SUCCESS marker")
        _write_checksums(processing_dir)
        _validate_output(processing_dir, manifest, task, current_hash, require_success=False)
        _write_text(processing_dir / "SUCCESS", "")
        if scratch_stage is not None:
            shutil.copytree(processing_dir, publish_temp)
            copied_success = publish_temp / "SUCCESS"
            if _is_reparse_point(copied_success):
                raise ValueError("symlink SUCCESS marker is not allowed")
            copied_success.unlink()
            source_for_failure = publish_temp
            _validate_output(publish_temp, manifest, task, current_hash, require_success=False)
            _write_text(publish_temp / "SUCCESS", "")
        _publish_task(publish_temp, final, force=force)
        source_for_failure = None
        if failed.exists() and not _is_reparse_point(failed):
            try:
                _assert_safe_tree(failed)
                shutil.rmtree(failed)
            except Exception:
                pass
        return WorkerResult(index, task.retina_id, "processed", final, nucleus_count)
    except Exception as error:
        _record_failure(source_for_failure, failed, error)
        raise
    finally:
        if scratch_stage is not None and scratch_stage.exists():
            _cleanup_private_tree(scratch_stage)
        elif source_for_failure is not None and source_for_failure.exists():
            _cleanup_private_tree(source_for_failure)


def _cleanup_private_tree(path: Path) -> None:
    try:
        _assert_safe_tree(path)
        shutil.rmtree(path)
    except Exception:
        # Never mask the processing result or a cancellation signal during cleanup.
        pass

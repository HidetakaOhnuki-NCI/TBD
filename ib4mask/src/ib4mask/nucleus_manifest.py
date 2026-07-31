from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


MANIFEST_SCHEMA_VERSION = 1
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL", "CLOCK$",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


class ManifestValidationError(ValueError):
    """Raised when a run manifest is not portable or internally consistent."""


@dataclass(frozen=True)
class NucleusTask:
    index: int
    retina_id: str
    plane_z: tuple[int, ...]
    ch00: tuple[str, ...]
    ch01: tuple[str, ...]
    ch02: tuple[str, ...]
    metadata: str
    valid_roi: tuple[str, ...]
    ib4_mask: tuple[str, ...]
    input_fingerprints: tuple[dict[str, int | str], ...]


@dataclass(frozen=True)
class ResourceEstimate:
    task_index: int
    retina_id: str
    input_bytes: int
    estimated_work_bytes: int
    recommended_memory_gb: int
    recommended_scratch_gb: int
    recommended_walltime_minutes: int


@dataclass(frozen=True)
class NucleusRunManifest:
    schema_version: int
    package_version: str
    created_at: str
    input_root: str
    metadata_root: str
    project_inputs_root: str
    run_dir: str
    config: dict[str, object]
    config_hash: str
    tasks: tuple[NucleusTask, ...]


def _portable_relative_path(value: str, field: str, *, allow_parent: bool) -> None:
    if not value:
        raise ManifestValidationError(f"{field} must not be empty")
    windows_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value)
    if "\\" in value or windows_path.is_absolute() or windows_path.drive or posix_path.is_absolute():
        raise ManifestValidationError(f"{field} must be a relative POSIX path")
    if not allow_parent and ".." in posix_path.parts:
        raise ManifestValidationError(f"{field} must not escape its allowed root")


def _safe_filename_component(value: str, field: str) -> None:
    if not isinstance(value, str):
        raise ManifestValidationError(f"{field} must be a string")
    windows_path = PureWindowsPath(value)
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or any(ord(character) < 32 or character in '<>:"|?*' for character in value)
        or value.endswith((".", " "))
        or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise ManifestValidationError(f"{field} must be a safe cross-platform filename component")


def _validate_manifest(manifest: NucleusRunManifest) -> None:
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ManifestValidationError(
            f"schema_version {manifest.schema_version} is unsupported; expected {MANIFEST_SCHEMA_VERSION}"
        )
    for field in ("input_root", "metadata_root", "project_inputs_root", "run_dir"):
        _portable_relative_path(str(getattr(manifest, field)), field, allow_parent=True)

    indices: set[int] = set()
    retina_ids: set[str] = set()
    for task in manifest.tasks:
        if task.index in indices:
            raise ManifestValidationError(f"tasks.index contains duplicate value {task.index}")
        indices.add(task.index)
        _safe_filename_component(task.retina_id, "tasks.retina_id")
        if task.retina_id in retina_ids:
            raise ManifestValidationError(f"tasks.retina_id contains duplicate value {task.retina_id!r}")
        retina_ids.add(task.retina_id)
        for field in ("ch00", "ch01", "ch02", "valid_roi", "ib4_mask"):
            for value in getattr(task, field):
                _portable_relative_path(value, f"tasks.{field}", allow_parent=False)
        _portable_relative_path(task.metadata, "tasks.metadata", allow_parent=False)
        for fingerprint in task.input_fingerprints:
            fingerprint_path = fingerprint.get("path")
            if not isinstance(fingerprint_path, str):
                raise ManifestValidationError("tasks.input_fingerprints.path must be a string")
            _portable_relative_path(
                fingerprint_path,
                "tasks.input_fingerprints.path",
                allow_parent=False,
            )


def _json_value(value: object) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _canonical_json(payload: object) -> str:
    return json.dumps(
        _json_value(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def manifest_hash(manifest: NucleusRunManifest) -> str:
    _validate_manifest(manifest)
    payload = _json_value(manifest)
    del payload["created_at"]
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def write_manifest(path: Path | str, manifest: NucleusRunManifest) -> None:
    _validate_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(_canonical_json(manifest), encoding="utf-8")


def load_manifest(path: Path | str) -> NucleusRunManifest:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = tuple(
        NucleusTask(
            index=task["index"],
            retina_id=task["retina_id"],
            plane_z=tuple(task["plane_z"]),
            ch00=tuple(task["ch00"]),
            ch01=tuple(task["ch01"]),
            ch02=tuple(task["ch02"]),
            metadata=task["metadata"],
            valid_roi=tuple(task["valid_roi"]),
            ib4_mask=tuple(task["ib4_mask"]),
            input_fingerprints=tuple(dict(item) for item in task["input_fingerprints"]),
        )
        for task in payload["tasks"]
    )
    manifest = NucleusRunManifest(
        schema_version=payload["schema_version"],
        package_version=payload["package_version"],
        created_at=payload["created_at"],
        input_root=payload["input_root"],
        metadata_root=payload["metadata_root"],
        project_inputs_root=payload["project_inputs_root"],
        run_dir=payload["run_dir"],
        config=payload["config"],
        config_hash=payload["config_hash"],
        tasks=tasks,
    )
    _validate_manifest(manifest)
    return manifest


def resolve_run_path(manifest_path: Path | str, relative: str) -> Path:
    _portable_relative_path(relative, "relative", allow_parent=True)
    return (Path(manifest_path).resolve().parent / Path(*PurePosixPath(relative).parts)).resolve()

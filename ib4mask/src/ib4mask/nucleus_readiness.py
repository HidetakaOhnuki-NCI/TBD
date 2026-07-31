from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from typing import Literal

from .nucleus_finalize import FINAL_BUNDLE_SCHEMA_VERSION
from .nucleus_manifest import load_manifest, manifest_hash
from .nucleus_worker import _is_reparse_point
from .project import load_project


@dataclass(frozen=True)
class NucleusReadiness:
    state: Literal["not_found", "partial", "ready", "incompatible"]
    detail: str
    manifest_hash: str | None
    failed_retinas: tuple[str, ...]


def _json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _safe_file(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    if not parts or ".." in parts or PurePosixPath(relative).is_absolute():
        raise ValueError(f"unsafe bundle path: {relative}")
    path = root.joinpath(*parts)
    current = path
    while current != root:
        if _is_reparse_point(current):
            raise ValueError(f"bundle contains a reparse path: {relative}")
        current = current.parent
    if not path.is_file():
        raise FileNotFoundError(relative)
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise ValueError(f"bundle path escapes its root: {relative}") from error
    return path


def _partial(bundle: Path) -> NucleusReadiness:
    failed: list[str] = []
    report = bundle / "finalize_report.json"
    if report.is_file():
        try:
            for item in _json(report).get("tasks", []):
                if isinstance(item, dict) and item.get("state") != "valid":
                    failed.append(str(item.get("retina_id", "unknown")))
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return NucleusReadiness(
        "partial",
        "The nucleus bundle is incomplete because READY is absent.",
        None,
        tuple(sorted(set(failed))),
    )


def inspect_nucleus_bundle(bundle_dir: Path | str) -> NucleusReadiness:
    bundle = Path(bundle_dir)
    if not bundle.exists():
        return NucleusReadiness("not_found", "No finalized nucleus bundle was found.", None, ())
    if not bundle.is_dir() or _is_reparse_point(bundle):
        return NucleusReadiness("incompatible", "The nucleus bundle root is unsafe.", None, ())
    if not (bundle / "READY").is_file():
        return _partial(bundle)

    current_hash: str | None = None
    failed_retinas: list[str] = []
    try:
        ready = _json(_safe_file(bundle, "READY"))
        project = _json(_safe_file(bundle, "project.json"))
        if ready.get("schema_version") != FINAL_BUNDLE_SCHEMA_VERSION:
            raise ValueError("READY schema version is unsupported")
        if project.get("schema_version") != FINAL_BUNDLE_SCHEMA_VERSION:
            raise ValueError("project schema version is unsupported")
        current_hash = str(ready.get("manifest_hash", ""))
        config_hash = str(ready.get("config_hash", ""))
        if not current_hash or project.get("manifest_hash") != current_hash:
            raise ValueError("manifest hash disagreement")
        if not config_hash or project.get("config_hash") != config_hash:
            raise ValueError("config hash disagreement")

        manifest_path = _safe_file(bundle, "provenance/manifest.json")
        manifest = load_manifest(manifest_path)
        if manifest_hash(manifest) != current_hash:
            raise ValueError("provenance manifest hash disagreement")
        if manifest.config_hash != config_hash:
            raise ValueError("provenance config hash disagreement")
        resolved = _json(_safe_file(bundle, "provenance/resolved_config.json"))
        if resolved != manifest.config:
            raise ValueError("resolved configuration disagreement")
        _safe_file(bundle, "provenance/task_checksums.json")
        _safe_file(bundle, "provenance/environment.json")

        candidate_relative = str(project.get("candidates", ""))
        if candidate_relative != "candidates/nuclei_features.csv":
            raise ValueError("candidate feature path is unsupported")
        feature_path = _safe_file(bundle, candidate_relative)
        with feature_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if int(ready.get("nucleus_count", -1)) != len(rows):
            raise ValueError("candidate count disagrees with READY")
        tasks = tuple(manifest.tasks)
        if int(ready.get("task_count", -1)) != len(tasks):
            raise ValueError("task count disagrees with READY")
        expected_retinas = [task.retina_id for task in sorted(tasks, key=lambda item: item.retina_id)]
        if project.get("retinas") != expected_retinas:
            raise ValueError("Retina list disagrees with provenance")

        for task in tasks:
            required = (
                f"masks/{task.retina_id}/{task.retina_id}_smooth_IB4_cytoplasm_mask.tif",
                f"masks/{task.retina_id}/{task.retina_id}_nuclei_labels.tif",
                f"masks/{task.retina_id}/{task.retina_id}_DAPI_nuclear_support.tif",
                f"qc/{task.retina_id}/{task.retina_id}_nuclei_projection.png",
                *(
                    f"qc/{task.retina_id}/{task.retina_id}_nuclei_z{ordinal:02d}.png"
                    for ordinal in range(len(task.plane_z))
                ),
            )
            try:
                for relative in required:
                    _safe_file(bundle, relative)
            except (OSError, ValueError):
                failed_retinas.append(task.retina_id)
        if failed_retinas:
            raise ValueError("required mask or QC artifacts are missing")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return NucleusReadiness(
            "incompatible",
            f"The nucleus bundle is incompatible: {error}",
            current_hash,
            tuple(sorted(set(failed_retinas))),
        )
    return NucleusReadiness("ready", "The nucleus review bundle is ready.", current_hash, ())


def inspect_project_nucleus_bundle(project_dir: Path | str) -> NucleusReadiness:
    project_root = Path(project_dir)
    result = inspect_nucleus_bundle(project_root / "endothelial_nuclei")
    if result.state != "ready":
        return result
    try:
        project = load_project(project_root)
        manifest = load_manifest(
            project_root / "endothelial_nuclei" / "provenance" / "manifest.json"
        )
        expected = {Path(name).name for task in manifest.tasks for name in task.ch02}
        selected = {item.name for item in project.images if item.selected}
        if selected != expected:
            raise ValueError("selected local ch02 filenames disagree with bundle provenance")
        sizes = {
            Path(str(item["path"])).name: int(item["size"])
            for task in manifest.tasks
            for item in task.input_fingerprints
            if str(item.get("path", "")).endswith("_ch02.tif")
        }
        if any(item.name in sizes and item.size != sizes[item.name] for item in project.images if item.selected):
            raise ValueError("selected local ch02 sizes disagree with bundle provenance")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return NucleusReadiness(
            "incompatible",
            f"The local project is incompatible with the nucleus bundle: {error}",
            result.manifest_hash,
            (),
        )
    return result

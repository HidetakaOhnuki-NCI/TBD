from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import tifffile

from . import __version__
from .annotations import annotation_paths
from .io import output_paths
from .nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    ResourceEstimate,
    write_manifest,
)
from .nucleus_pipeline import CandidatePipelineConfig
from .stack_manifest import RetinaStack, discover_retina_stacks


class PlanValidationError(ValueError):
    """Raised when portable nucleus task inputs cannot be resolved safely."""


def estimate_task_resources(stack: RetinaStack, task_index: int) -> ResourceEstimate:
    pixels = sum(plane.width * plane.height for plane in stack.planes)
    input_bytes = sum(fp.size for plane in stack.planes for fp in plane.fingerprints)
    work_bytes = pixels * (1 + 4 + 1 + 4 + 4 + 4 + 1)
    memory_gb = max(
        12,
        math.ceil((max(plane.width * plane.height for plane in stack.planes) * 24) / 2**30) + 4,
    )
    scratch_gb = max(40, math.ceil((input_bytes + work_bytes) / 2**30 * 1.35))
    walltime = max(360, 90 * len(stack.planes))
    return ResourceEstimate(
        task_index=task_index,
        retina_id=stack.stack_id,
        input_bytes=input_bytes,
        estimated_work_bytes=work_bytes,
        recommended_memory_gb=memory_gb,
        recommended_scratch_gb=scratch_gb,
        recommended_walltime_minutes=walltime,
    )


def _selected_basenames(project_path: Path) -> set[str]:
    try:
        payload = json.loads(project_path.read_text(encoding="utf-8"))
        images = payload["images"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise PlanValidationError(f"cannot read project selection: {project_path}") from error
    selected: set[str] = set()
    for image in images:
        if image.get("selected", True):
            name = Path(str(image.get("name", ""))).name
            if not name:
                raise PlanValidationError("selected project image has no basename")
            selected.add(name)
    if not selected:
        raise PlanValidationError("project contains no selected images")
    return selected


def _gmm_names(path: Path) -> set[str]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or "input_name" not in reader.fieldnames:
                raise PlanValidationError(f"GMM summary has no input_name column: {path}")
            names: set[str] = set()
            for row in reader:
                name = row.get("input_name")
                if not name:
                    continue
                if name in names:
                    raise PlanValidationError(f"duplicate GMM input_name row: {name}")
                names.add(name)
            return names
    except OSError as error:
        raise PlanValidationError(f"cannot read GMM summary: {path}") from error


def _relative_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise PlanValidationError(f"required input escapes its declared root: {path}") from error


def _root_from_run(root: Path, run_dir: Path) -> str:
    try:
        return Path(os.path.relpath(root.resolve(), run_dir.resolve())).as_posix()
    except ValueError as error:
        raise PlanValidationError(f"run directory and input roots must share a filesystem: {root}") from error


def _fingerprint(path: Path, identity: str) -> dict[str, int | str]:
    stat = path.stat()
    return {"path": identity, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _shape(path: Path) -> tuple[int, ...]:
    with tifffile.TiffFile(path) as tif:
        return tuple(int(value) for value in tif.series[0].shape)


def _config_payload(config: CandidatePipelineConfig | None) -> dict[str, object]:
    resolved = config or CandidatePipelineConfig()
    if not isinstance(resolved, CandidatePipelineConfig):
        raise TypeError("config must be a CandidatePipelineConfig")
    return asdict(resolved)


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _tsv(fieldnames: list[str], rows: Iterable[dict[str, object]]) -> str:
    lines = ["\t".join(fieldnames)]
    for row in rows:
        lines.append("\t".join(str(row[field]) for field in fieldnames))
    return "\n".join(lines) + "\n"


def create_nucleus_plan(
    input_dir: Path | str,
    metadata_dir: Path | str,
    project_inputs_dir: Path | str,
    run_dir: Path | str,
    config: CandidatePipelineConfig | None = None,
) -> Path:
    input_root = Path(input_dir).resolve()
    metadata_root = Path(metadata_dir).resolve()
    project_root = Path(project_inputs_dir).resolve()
    destination = Path(run_dir).resolve()
    project_path = project_root / "project.json"
    gmm_path = project_root / "per_retina_GMM_summary.csv"

    selected = _selected_basenames(project_path)
    gmm_names = _gmm_names(gmm_path)
    try:
        discovered = discover_retina_stacks(
            input_root,
            metadata_root,
            selected_ch02_names=selected,
        )
    except (OSError, ValueError) as error:
        raise PlanValidationError(str(error)) from error

    selected_stacks = [
        replace(
            stack,
            planes=tuple(plane for plane in stack.planes if plane.ch02.name in selected),
        )
        for stack in discovered
        if any(plane.ch02.name in selected for plane in stack.planes)
    ]
    discovered_names = {plane.ch02.name for stack in selected_stacks for plane in stack.planes}
    missing_selection = sorted(selected - discovered_names, key=str.lower)
    if missing_selection:
        raise PlanValidationError(
            "selected project image was not discovered with all channels: " + ", ".join(missing_selection)
        )
    if not selected_stacks:
        raise PlanValidationError("project contains no selected Retina stacks")

    config_payload = _config_payload(config)
    config_hash = hashlib.sha256(_canonical_json(config_payload).encode("utf-8")).hexdigest()
    tasks: list[NucleusTask] = []
    estimates: list[ResourceEstimate] = []
    for task_index, stack in enumerate(selected_stacks):
        fingerprints: list[dict[str, int | str]] = []
        valid_rois: list[str] = []
        ib4_masks: list[str] = []
        for plane in stack.planes:
            if plane.ch02.name not in gmm_names:
                raise PlanValidationError(
                    f"missing saved GMM row for {stack.stack_id}: {plane.ch02.name}"
                )
            annotation = annotation_paths(plane.ch02.name, project_root / "annotations")
            mask = output_paths(plane.ch02, project_root / "results").mask
            if not annotation.valid_roi.is_file():
                raise PlanValidationError(f"missing valid ROI for {stack.stack_id}: {annotation.valid_roi.name}")
            if not mask.is_file():
                raise PlanValidationError(f"missing IB4 mask for {stack.stack_id}: {mask.name}")
            expected_shape = (plane.height, plane.width)
            if _shape(annotation.valid_roi) != expected_shape:
                raise PlanValidationError(f"valid ROI dimensions do not match for {stack.stack_id}")
            if _shape(mask) != expected_shape:
                raise PlanValidationError(f"IB4 mask dimensions do not match for {stack.stack_id}")
            valid_relative = _relative_posix(annotation.valid_roi, project_root)
            mask_relative = _relative_posix(mask, project_root)
            valid_rois.append(valid_relative)
            ib4_masks.append(mask_relative)
            for channel_path in (plane.ch00, plane.ch01, plane.ch02):
                relative = _relative_posix(channel_path, input_root)
                fingerprints.append(_fingerprint(channel_path, f"input/{relative}"))
            fingerprints.append(_fingerprint(annotation.valid_roi, f"project_inputs/{valid_relative}"))
            fingerprints.append(_fingerprint(mask, f"project_inputs/{mask_relative}"))
        metadata_relative = _relative_posix(stack.metadata_path, metadata_root)
        fingerprints.append(_fingerprint(stack.metadata_path, f"metadata/{metadata_relative}"))
        fingerprints.append(
            _fingerprint(gmm_path, "project_inputs/per_retina_GMM_summary.csv")
        )
        tasks.append(
            NucleusTask(
                index=task_index,
                retina_id=stack.stack_id,
                plane_z=tuple(plane.z_index for plane in stack.planes),
                ch00=tuple(_relative_posix(plane.ch00, input_root) for plane in stack.planes),
                ch01=tuple(_relative_posix(plane.ch01, input_root) for plane in stack.planes),
                ch02=tuple(_relative_posix(plane.ch02, input_root) for plane in stack.planes),
                metadata=metadata_relative,
                valid_roi=tuple(valid_rois),
                ib4_mask=tuple(ib4_masks),
                input_fingerprints=tuple(fingerprints),
            )
        )
        estimates.append(estimate_task_resources(stack, task_index))

    manifest = NucleusRunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        package_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        input_root=_root_from_run(input_root, destination),
        metadata_root=_root_from_run(metadata_root, destination),
        project_inputs_root=_root_from_run(project_root, destination),
        run_dir=".",
        config=config_payload,
        config_hash=config_hash,
        tasks=tuple(tasks),
    )

    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    manifest_temporary = destination / "manifest.json.tmp"
    write_manifest(manifest_temporary, manifest)
    manifest_temporary.replace(manifest_path)
    _atomic_text(destination / "resolved_config.json", _canonical_json(config_payload) + "\n")
    _atomic_text(
        destination / "tasks.tsv",
        _tsv(
            ["task_index", "retina_id", "plane_count", "manifest"],
            (
                {
                    "task_index": task.index,
                    "retina_id": task.retina_id,
                    "plane_count": len(task.plane_z),
                    "manifest": "manifest.json",
                }
                for task in tasks
            ),
        ),
    )
    resource_fields = [
        "task_index",
        "retina_id",
        "input_bytes",
        "estimated_work_bytes",
        "recommended_memory_gb",
        "recommended_scratch_gb",
        "recommended_walltime_minutes",
    ]
    _atomic_text(
        destination / "resource_estimates.tsv",
        _tsv(resource_fields, (asdict(estimate) for estimate in estimates)),
    )
    return manifest_path

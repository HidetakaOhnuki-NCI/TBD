from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import tifffile

from . import __version__
from .annotations import annotation_paths
from .hardware import UnionExecutionPlan, choose_execution_plan_union, detect_hardware
from .ib4_smoothing import Ib4SmoothingConfig
from .ib4_smoothing_inputs import SavedIb4Gmm, load_saved_ib4_gmms
from .ib4_smoothing import smooth_ib4_plane
from .ib4_smoothing_inputs import write_ib4_positive_probability
from .foxo1_ib4_union import corrected_projection, quantify_2d_union, update_union_and_maximum
from .foxo1_gpu import (
    GpuUnavailable,
    smooth_ib4_plane_gpu,
    write_ib4_positive_probability_gpu,
    _gmm_probability_on_gpu,
)
from .io import output_paths, to_analysis_uint16
from .project import AnnotationProject
from .stack_manifest import PhysicalCalibration, SourceFingerprint, discover_retina_stacks


@dataclass(frozen=True)
class Foxo1Ib4UnionConfig:
    schema_version: int = 1
    probability_tile_size: int = 2048
    qc_low_percentile: float = 1.0
    qc_high_percentile: float = 99.5
    qc_corrected_high_percentile: float = 99.0
    ib4: Ib4SmoothingConfig = field(default_factory=Ib4SmoothingConfig)


@dataclass(frozen=True)
class RetinaUnionPlaneInput:
    z_index: int
    ch01: Path
    ch02: Path
    ib4_mask: Path
    valid_roi: Path
    gmm: SavedIb4Gmm


@dataclass(frozen=True)
class RetinaUnionInputs:
    retina_id: str
    planes: tuple[RetinaUnionPlaneInput, ...]
    calibration: PhysicalCalibration
    metadata_path: Path
    fingerprints: tuple[SourceFingerprint, ...]


@dataclass(frozen=True)
class RetinaUnionResult:
    retina_id: str
    output_dir: Path
    status: str
    quantification: dict[str, Any]


@dataclass(frozen=True)
class Foxo1Ib4UnionProjectResult:
    output_dir: Path
    retina_summary_csv: Path
    retina_count: int


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fingerprint(path: Path) -> SourceFingerprint:
    stat = path.stat()
    return SourceFingerprint(str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))


def _safe_existing_file(path: Path, roots: tuple[Path, ...], label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"missing {label}: {resolved}")
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"unsafe {label} path outside project/input roots: {resolved}")
    return resolved


def resolve_retina_union_inputs(
    project: AnnotationProject,
    input_dir: Path | str,
    metadata_dir: Path | str,
    config: Foxo1Ib4UnionConfig | None = None,
) -> list[RetinaUnionInputs]:
    config = config or Foxo1Ib4UnionConfig()
    if config.probability_tile_size < 1:
        raise ValueError("probability_tile_size must be positive")
    input_root = Path(input_dir).resolve()
    project_root = Path(project.project_dir).resolve()
    metadata_root = Path(metadata_dir).resolve()
    roots = (input_root, project_root, metadata_root)
    selected: list[str] = []
    for item in project.images:
        if not item.selected:
            continue
        source_names = getattr(item, "source_names", None) or []
        selected.extend(source_names or [item.name])
    if not selected:
        raise ValueError("no selected Retina planes")
    gmms = load_saved_ib4_gmms(project_root / "per_retina_GMM_summary.csv")
    gmm_summary_path = _safe_existing_file(
        project_root / "per_retina_GMM_summary.csv", roots, "saved GMM summary"
    )
    mip_name_by_plane = {
        source_name: selected.name
        for selected in project.images
        if selected.selected
        for source_name in (getattr(selected, "source_names", None) or ())
    }
    stacks = discover_retina_stacks(input_root, metadata_root, selected_ch02_names=selected)
    resolved: list[RetinaUnionInputs] = []
    for stack in stacks:
        planes: list[RetinaUnionPlaneInput] = []
        fingerprints: list[SourceFingerprint] = [
            _fingerprint(stack.metadata_path),
            _fingerprint(gmm_summary_path),
        ]
        seen_z: set[int] = set()
        for plane in stack.planes:
            if plane.z_index in seen_z:
                raise ValueError(f"duplicated z plane for {stack.stack_id}: {plane.z_index}")
            seen_z.add(plane.z_index)
            ch01 = _safe_existing_file(plane.ch01, roots, "ch01 plane")
            ch02 = _safe_existing_file(plane.ch02, roots, "ch02 plane")
            mask_path = output_paths(ch02, project_root / "results").mask
            roi_path = annotation_paths(ch02.name, project_root / "annotations").valid_roi
            if not mask_path.is_file() or not roi_path.is_file():
                mip_name = mip_name_by_plane.get(ch02.name)
                if mip_name is not None:
                    mip_source = next((item for item in project.images if item.name == mip_name), None)
                    if mip_source is not None:
                        if not mask_path.is_file():
                            mask_path = output_paths(mip_source.name, project_root / "results").mask
                            # Keep mask and ROI from the same source for consistency: when
                            # the z-plane mask is absent we use the MIP, so use the MIP ROI
                            # too rather than mixing provenance.
                            roi_path = annotation_paths(mip_source.name, project_root / "annotations").valid_roi
                        elif not roi_path.is_file():
                            roi_path = annotation_paths(mip_source.name, project_root / "annotations").valid_roi
            mask = _safe_existing_file(mask_path, roots, "original IB4 mask")
            roi = _safe_existing_file(roi_path, roots, "valid Retina ROI")
            gmm = gmms.get(ch02.name)
            if gmm is None:
                mip_name = mip_name_by_plane.get(ch02.name)
                if mip_name is not None:
                    gmm = gmms.get(mip_name)
            if gmm is None:
                raise ValueError(f"missing saved GMM for ch02 plane: {ch02.name}")
            with tifffile.TiffFile(mask) as tif:
                mask_shape = tuple(tif.series[0].shape)
            with tifffile.TiffFile(roi) as tif:
                roi_shape = tuple(tif.series[0].shape)
            expected_shape = (plane.height, plane.width)
            if mask_shape != expected_shape or roi_shape != expected_shape:
                raise ValueError(
                    f"TIFF shape mismatch for {ch02.name}: expected {expected_shape}, "
                    f"IB4 mask {mask_shape}, valid ROI {roi_shape}"
                )
            planes.append(RetinaUnionPlaneInput(plane.z_index, ch01, ch02, mask, roi, gmm))
            fingerprints.extend(_fingerprint(path) for path in (ch01, ch02, mask, roi))
        if not planes:
            raise ValueError(f"Retina has no matched z planes: {stack.stack_id}")
        resolved.append(
            RetinaUnionInputs(
                retina_id=stack.stack_id,
                planes=tuple(planes),
                calibration=stack.calibration,
                metadata_path=stack.metadata_path.resolve(),
                fingerprints=tuple(fingerprints),
            )
        )
    return resolved


def config_hash(config: Foxo1Ib4UnionConfig) -> str:
    return _canonical_hash({"software_version": __version__, "config": asdict(config)})


def input_hash(inputs: RetinaUnionInputs) -> str:
    return _canonical_hash(
        {
            "retina_id": inputs.retina_id,
            "calibration": asdict(inputs.calibration),
            "fingerprints": [asdict(item) for item in inputs.fingerprints],
            "planes": [
                {
                    "z_index": plane.z_index,
                    "gmm": {
                        "input_name": plane.gmm.input_name,
                        "normalization": asdict(plane.gmm.normalization),
                        "components": plane.gmm.components,
                    },
                }
                for plane in inputs.planes
            ],
        }
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _close_memmap(array: np.ndarray) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        flush = getattr(array, "flush", None)
        if callable(flush):
            flush()
        mmap.close()


def _read_plane_data(plane: RetinaUnionPlaneInput) -> dict[str, np.ndarray]:
    """Read all four TIFF files for one z-plane into plain NumPy arrays.

    Runs in a background I/O thread (Case 4 prefetch) so that disk reads
    overlap with GPU computation on the previous plane.
    """
    arrays: list[np.ndarray] = []
    memmaps: list[np.ndarray] = []
    paths = (plane.ch02, plane.ib4_mask, plane.valid_roi, plane.ch01)
    for p in paths:
        try:
            m = tifffile.memmap(p)
        except (ValueError, Exception):
            m = tifffile.imread(p)  # fall back for unsupported layouts
        memmaps.append(m)
        arrays.append(np.array(m))  # force a full copy into regular RAM
    for m in memmaps:
        _close_memmap(m)
    return {
        "ib4": arrays[0],
        "strong": arrays[1] != 0,
        "roi": arrays[2] != 0,
        "ch01": arrays[3],
    }


def _write_qc_png(
    path: Path,
    maximum: np.ndarray,
    corrected: np.ndarray,
    union: np.ndarray,
    roi: np.ndarray,
    caption: str,
    config: Foxo1Ib4UnionConfig,
) -> dict[str, float]:
    roi_values = maximum[roi]
    low = float(np.percentile(roi_values, config.qc_low_percentile))
    high = float(np.percentile(roi_values, config.qc_high_percentile))
    gray = np.clip((maximum.astype(np.float32) - low) / max(high - low, 1.0), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1) * 255
    rgb[~roi] *= 0.12
    boundary = union & ~ndi.binary_erosion(union)
    rgb[union] = rgb[union] * 0.55 + np.array([0, 180, 55], np.float32) * 0.45
    rgb[boundary] = np.array([0, 255, 80], np.float32)
    positive = corrected[union]
    corrected_high = float(np.percentile(positive, config.qc_corrected_high_percentile))
    heat = np.clip(corrected / max(corrected_high, 1.0), 0, 1)
    rgb[..., 0][union] = np.maximum(rgb[..., 0][union], 255 * heat[union])
    rgb[..., 1][union] = np.maximum(rgb[..., 1][union], 210 * (1 - heat[union]))
    image = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    canvas = Image.new("RGB", (image.width, image.height + 64), "black")
    canvas.paste(image, (0, 0))
    ImageDraw.Draw(canvas).multiline_text((8, image.height + 6), caption, fill="white", spacing=3)
    canvas.save(path, optimize=True)
    return {
        "grayscale_low": low,
        "grayscale_high": high,
        "corrected_heatmap_low": 0.0,
        "corrected_heatmap_high": corrected_high,
    }


def _artifact_names(retina_id: str) -> tuple[str, ...]:
    return (
        f"{retina_id}_smooth_IB4_union_2D_mask.tif",
        f"{retina_id}_FOXO1_max_projection.tif",
        f"{retina_id}_FOXO1_background_corrected.tif",
        f"{retina_id}_FOXO1_IB4_union_QC.png",
        f"{retina_id}_quantification.json",
    )


def validate_retina_output(
    path: Path | str,
    expected_input_hash: str | None = None,
    expected_config_hash: str | None = None,
) -> dict[str, Any]:
    root = Path(path)
    success = root / "SUCCESS"
    checksums = root / "checksums.sha256"
    if not success.is_file() or not checksums.is_file():
        raise ValueError(f"incomplete Retina output: {root}")
    for line in checksums.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        artifact = root / name
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise ValueError(f"checksum mismatch: {artifact}")
    marker = json.loads(success.read_text(encoding="utf-8"))
    retina_id = str(marker["retina_id"])
    payload = json.loads((root / f"{retina_id}_quantification.json").read_text(encoding="utf-8"))
    if expected_input_hash is not None and payload.get("input_hash") != expected_input_hash:
        raise ValueError("Retina input hash mismatch")
    if expected_config_hash is not None and payload.get("config_hash") != expected_config_hash:
        raise ValueError("Retina config hash mismatch")
    shape = tuple(payload["image_shape"])
    mask = tifffile.imread(root / f"{retina_id}_smooth_IB4_union_2D_mask.tif")
    maximum = tifffile.imread(root / f"{retina_id}_FOXO1_max_projection.tif")
    corrected = tifffile.imread(root / f"{retina_id}_FOXO1_background_corrected.tif")
    if mask.shape != shape or mask.dtype != np.uint8 or not set(np.unique(mask)) <= {0, 255}:
        raise ValueError("invalid 2D IB4 union mask contract")
    if maximum.shape != shape or maximum.dtype != np.uint16:
        raise ValueError("invalid FOXO1 maximum projection contract")
    if corrected.shape != shape or corrected.dtype != np.float32:
        raise ValueError("invalid corrected FOXO1 projection contract")
    return payload


def process_retina_union(
    inputs: RetinaUnionInputs,
    output_root: Path | str,
    config: Foxo1Ib4UnionConfig,
    overwrite: bool = False,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> RetinaUnionResult:
    def report(stage: str, completed: float, detail: str) -> None:
        if progress_callback:
            progress_callback(stage, min(100, max(0, int(round(completed)))), 100, detail)

    root = Path(output_root).resolve()
    final = root / "retinas" / inputs.retina_id
    in_hash = input_hash(inputs)
    cfg_hash = config_hash(config)
    if final.exists():
        try:
            payload = validate_retina_output(final, in_hash, cfg_hash)
        except (ValueError, OSError, json.JSONDecodeError):
            if not overwrite:
                raise FileExistsError(f"Retina output exists but does not match; explicit overwrite is required: {final}")
        else:
            if not overwrite:
                report("Reusing validated Retina result", 100, f"{inputs.retina_id}: existing outputs passed validation")
                return RetinaUnionResult(inputs.retina_id, final, "skipped", payload)

    height = inputs.planes[0].valid_roi
    with tifffile.TiffFile(height) as tif:
        shape = tuple(int(v) for v in tif.series[0].shape)
    required = int(shape[0] * shape[1] * (1 + 2 + 4 + 4) * 1.2 + 64 * 1024 * 1024)
    free = int(shutil.disk_usage(root.parent if not root.exists() else root).free)
    if free < required:
        raise OSError(f"insufficient disk space: required={required} available={free}")

    report("Preparing Retina workspace", 1, f"{inputs.retina_id}: checking disk space and temporary output")
    work = root / ".work" / inputs.retina_id
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # ── Hardware detection ────────────────────────────────────────────────────
    inventory = detect_hardware()
    exec_plan: UnionExecutionPlan = choose_execution_plan_union(
        inventory, shape, len(inputs.planes)
    )
    use_gpu = exec_plan.backend == "cuda"

    # ── Persistent accumulators (Cases 1–3) ──────────────────────────────────
    union = np.zeros(shape, bool)
    maximum = np.zeros(shape, np.uint16)
    measurement_roi = np.ones(shape, bool)

    # GPU path: keep union / maximum / probability on VRAM (Case 3)
    # CPU path: use a disk-backed memmap for the probability buffer
    probability: np.ndarray | None = None
    probability_path: Path | None = None
    if use_gpu:
        try:
            import cupy as cp
            gpu_union = cp.zeros(shape, bool)
            gpu_maximum = cp.zeros(shape, cp.uint16)
            gpu_probability = cp.zeros(shape, cp.float32)
            # Non-blocking stream for Host→Device transfers (Case 5)
            _xfer_stream = cp.cuda.Stream(non_blocking=True)
        except Exception:
            # If CuPy fails at runtime, fall back gracefully to CPU
            use_gpu = False
    if not use_gpu:
        probability_path = work / "ib4_probability.float32.dat"
        probability = np.memmap(probability_path, mode="w+", dtype=np.float32, shape=shape)

    plane_qc: list[dict[str, Any]] = []

    # ── GPU H2D double-buffer state for Case 5 ───────────────────────────────
    # These hold the *next* plane's GPU arrays while the current plane is being
    # processed on the default CUDA stream.
    _nxt: dict[str, Any] = {}  # keys: gpu_ib4, gpu_strong, gpu_roi, gpu_ch01, roi_np

    def _upload_plane(data: dict[str, np.ndarray]) -> dict[str, Any]:
        """Transfer one plane's arrays to GPU on the non-blocking xfer stream."""
        with _xfer_stream:
            return {
                "gpu_ib4": cp.asarray(data["ib4"]),
                "gpu_strong": cp.asarray(data["strong"]),
                "gpu_roi": cp.asarray(data["roi"]),
                "gpu_ch01": cp.asarray(to_analysis_uint16(data["ch01"])),
                "roi_np": data["roi"],
            }

    try:
        # ── Case 4 : Submit all TIFF I/O to background threads immediately ────
        # io_futures[i].result() returns the dict for inputs.planes[i]
        with ThreadPoolExecutor(max_workers=exec_plan.prefetch_workers) as io_pool:
            io_futures = [io_pool.submit(_read_plane_data, p) for p in inputs.planes]

            # GPU: pre-upload first plane while workspace is being set up
            if use_gpu and inputs.planes:
                _first_data = io_futures[0].result()
                _nxt = _upload_plane(_first_data)

            for index, plane in enumerate(inputs.planes, 1):
                plane_start = 2 + (index - 1) * 70 / len(inputs.planes)
                plane_span = 70 / len(inputs.planes)
                plane_label = f"{inputs.retina_id}: z={plane.z_index} ({index}/{len(inputs.planes)})"
                report("Reading IB4 z plane", plane_start, f"{plane_label}; loading ch02, mask, and valid ROI")

                if use_gpu:
                    # ── GPU path ──────────────────────────────────────────────
                    # Wait for the H2D transfer of the current plane to finish
                    _xfer_stream.synchronize()
                    gpu_ib4 = _nxt["gpu_ib4"]
                    gpu_strong = _nxt["gpu_strong"]
                    gpu_roi_plane = _nxt["gpu_roi"]
                    gpu_ch01 = _nxt["gpu_ch01"]
                    current_roi_np = _nxt["roi_np"]

                    # Case 5 : pre-upload next plane while GPU computes current
                    if index < len(inputs.planes):
                        _next_data = io_futures[index].result()
                        _nxt = _upload_plane(_next_data)

                    # Update CPU intersection ROI
                    measurement_roi &= current_roi_np

                    # Case 1 : GMM probability on GPU (single kernel, no tiling)
                    report(
                        "Computing IB4 GMM probability tiles",
                        plane_start + plane_span * 0.05,
                        f"{plane_label}; GPU GMM probability (whole plane)",
                    )
                    gpu_probability[:] = _gmm_probability_on_gpu(gpu_ib4, plane.gmm)
                    report(
                        "Computing IB4 GMM probability tiles",
                        plane_start + plane_span * 0.65,
                        f"{plane_label}; probability tile 1/1",
                    )

                    # Case 2 : IB4 smoothing on GPU
                    report(
                        "Smoothing IB4 mask",
                        plane_start + plane_span * 0.70,
                        f"{plane_label}; GPU morphological smoothing",
                    )
                    smooth = smooth_ib4_plane_gpu(
                        gpu_strong, gpu_probability, gpu_roi_plane,
                        inputs.calibration.xy_um, config.ib4,
                    )

                    # Case 3 : update GPU accumulators in-place
                    report(
                        "Updating FOXO1 maximum projection",
                        plane_start + plane_span * 0.88,
                        f"{plane_label}; GPU union / maximum update",
                    )
                    cp.logical_or(gpu_union, cp.asarray(smooth.cytoplasm_mask), out=gpu_union)
                    cp.maximum(gpu_maximum, gpu_ch01, out=gpu_maximum)

                else:
                    # ── CPU path (Cases 4 only – I/O prefetch) ────────────────
                    plane_data = io_futures[index - 1].result()
                    ib4 = plane_data["ib4"]
                    strong = plane_data["strong"]
                    roi = plane_data["roi"]
                    ch01 = plane_data["ch01"]

                    measurement_roi &= roi
                    write_ib4_positive_probability(
                        ib4,
                        plane.gmm,
                        probability,
                        config.probability_tile_size,
                        progress_callback=lambda completed, total,
                            start=plane_start, span=plane_span, label=plane_label: report(
                            "Computing IB4 GMM probability tiles",
                            start + span * (0.05 + 0.60 * completed / max(total, 1)),
                            f"{label}; probability tile {completed}/{total}",
                        ),
                    )
                    report(
                        "Smoothing IB4 mask",
                        plane_start + plane_span * 0.70,
                        f"{plane_label}; smoothing cell territory",
                    )
                    smooth = smooth_ib4_plane(
                        strong, probability, roi, inputs.calibration.xy_um, config.ib4
                    )
                    report(
                        "Updating FOXO1 maximum projection",
                        plane_start + plane_span * 0.88,
                        f"{plane_label}; loading ch01 and merging z plane",
                    )
                    update_union_and_maximum(union, maximum, smooth.cytoplasm_mask, ch01)

                plane_qc.append(
                    {
                        "z_index": plane.z_index,
                        "gmm_input_name": plane.gmm.input_name,
                        "smoothing_metrics": asdict(smooth.metrics),
                        "smoothing_qc_required": smooth.qc_required,
                        "smoothing_qc_reasons": list(smooth.qc_reasons),
                    }
                )
                report("Completed z plane", plane_start + plane_span, f"{plane_label}; z plane complete")

        # ── Transfer GPU accumulators to CPU ─────────────────────────────────
        if use_gpu:
            report("Combining smoothed IB4 z masks", 73, f"{inputs.retina_id}: transferring GPU results to host")
            union = cp.asnumpy(gpu_union) & measurement_roi
            maximum = cp.asnumpy(gpu_maximum)
            # Free VRAM immediately
            del gpu_union, gpu_maximum, gpu_probability
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        else:
            report("Combining smoothed IB4 z masks", 73, f"{inputs.retina_id}: applying the common valid Retina ROI")
            union &= measurement_roi

        report("Quantifying FOXO1", 76, f"{inputs.retina_id}: measuring maximum-projection FOXO1 inside the 2D IB4 union")
        metrics = quantify_2d_union(maximum, union, measurement_roi, inputs.calibration)
        report("Correcting FOXO1 background", 79, f"{inputs.retina_id}: subtracting the outside-union Retina background")
        corrected = corrected_projection(maximum, metrics.background_intensity, measurement_roi)
        report("Writing TIFF outputs", 82, f"{inputs.retina_id}: writing 2D IB4 union mask")
        tifffile.imwrite(work / f"{inputs.retina_id}_smooth_IB4_union_2D_mask.tif", union.astype(np.uint8) * 255)
        report("Writing TIFF outputs", 85, f"{inputs.retina_id}: writing FOXO1 maximum projection")
        tifffile.imwrite(work / f"{inputs.retina_id}_FOXO1_max_projection.tif", maximum, photometric="minisblack")
        report("Writing TIFF outputs", 88, f"{inputs.retina_id}: writing background-corrected FOXO1 image")
        tifffile.imwrite(work / f"{inputs.retina_id}_FOXO1_background_corrected.tif", corrected, photometric="minisblack")
        completed = datetime.now(timezone.utc).isoformat()
        caption = (
            f"{inputs.retina_id} | z={len(inputs.planes)} | background={metrics.background_intensity:.3f}\n"
            f"corrected mean={metrics.corrected_mean:.3f} | IB4 area={metrics.ib4_positive_area_um2:.3f} um2 | "
            f"ib4mask {__version__} | config {cfg_hash[:12]}"
        )
        report("Rendering QC image", 90, f"{inputs.retina_id}: building FOXO1 and IB4 overlay PNG")
        display = _write_qc_png(
            work / f"{inputs.retina_id}_FOXO1_IB4_union_QC.png",
            maximum,
            corrected,
            union,
            measurement_roi,
            caption,
            config,
        )
        payload: dict[str, Any] = {
            "schema_version": 1,
            "retina_id": inputs.retina_id,
            "z_plane_count": len(inputs.planes),
            "z_identifiers": [plane.z_index for plane in inputs.planes],
            "image_shape": list(shape),
            **asdict(metrics),
            "primary_metric": "corrected_mean",
            "measurement_roi_rule": "intersection of all per-z valid Retina ROIs",
            "input_hash": in_hash,
            "config_hash": cfg_hash,
            "software_version": __version__,
            "completed_at": completed,
            "display": display,
            "plane_qc": plane_qc,
        }
        report("Writing quantification metadata", 94, f"{inputs.retina_id}: saving measurements and provenance")
        _atomic_json(work / f"{inputs.retina_id}_quantification.json", payload)
        report("Computing output checksums", 96, f"{inputs.retina_id}: hashing Retina artifacts")
        checksum_lines = [f"{_sha256(work / name)}  {name}" for name in _artifact_names(inputs.retina_id)]
        (work / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        _atomic_json(work / "SUCCESS", {"retina_id": inputs.retina_id, "input_hash": in_hash, "config_hash": cfg_hash})
        report("Validating Retina outputs", 98, f"{inputs.retina_id}: reopening TIFF and checking hashes")
        validate_retina_output(work, in_hash, cfg_hash)
    except Exception:
        raise
    finally:
        # CPU path: close and delete the probability memmap
        if probability is not None:
            _close_memmap(probability)
        if probability_path is not None:
            probability_path.unlink(missing_ok=True)

    report("Publishing Retina result", 99, f"{inputs.retina_id}: moving validated temporary outputs into their final location")
    final.parent.mkdir(parents=True, exist_ok=True)
    backup = root / ".work" / f"{inputs.retina_id}.previous"
    if backup.exists():
        shutil.rmtree(backup)
    if final.exists():
        os.replace(final, backup)
    try:
        try:
            os.replace(work, final)
        except PermissionError:
            # Windows may hold recently closed TIFF/memmap directory handles
            # briefly; copy the already validated result tree as a fallback.
            shutil.copytree(work, final)
            shutil.rmtree(work)
    except Exception:
        if backup.exists() and not final.exists():
            os.replace(backup, final)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    report("Retina complete", 100, f"{inputs.retina_id}: validated outputs are ready")
    return RetinaUnionResult(inputs.retina_id, final, "complete", payload)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields and not isinstance(row[key], (dict, list)):
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _root_checksums(root: Path) -> None:
    files = [root / "retina_summary.csv", root / "run_config.json", root / "input_checksums.csv", root / "run_state.json"]
    retina_root = root / "retinas"
    if retina_root.is_dir():
        for retina in sorted(retina_root.iterdir()):
            files.extend(path for path in retina.iterdir() if path.is_file())
    lines = [f"{_sha256(path)}  {path.relative_to(root).as_posix()}" for path in files]
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_foxo1_ib4_union_project(
    project: AnnotationProject,
    input_dir: Path | str,
    metadata_dir: Path | str,
    config: Foxo1Ib4UnionConfig | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> Foxo1Ib4UnionProjectResult:
    config = config or Foxo1Ib4UnionConfig()
    output = Path(project.project_dir).resolve() / "foxo1_ib4_union_quantification"
    output.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback("Discovering Retina inputs", 0, 100, "Matching selected ch01/ch02 z planes and saved GMM results")
    inputs = resolve_retina_union_inputs(project, input_dir, metadata_dir, config)
    if progress_callback:
        progress_callback("Validated Retina inputs", 1, 100, f"Found {len(inputs)} Retina stack(s); preparing resumable output")
    state: dict[str, Any] = {
        "schema_version": 1,
        "state": "running",
        "total_retinas": len(inputs),
        "completed_retinas": [],
        "failed_retinas": {},
        "output_dir": str(output),
        "config_hash": config_hash(config),
    }
    _atomic_json(output / "run_state.json", state)
    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for index, retina in enumerate(inputs, 1):
        def report_retina(stage: str, completed: int, total: int, detail: str) -> None:
            if progress_callback:
                local_fraction = completed / max(total, 1)
                project_progress = 2 + 88 * ((index - 1) + local_fraction) / len(inputs)
                progress_callback(stage, min(90, int(round(project_progress))), 100, detail)
        try:
            result = process_retina_union(
                retina,
                output,
                config,
                overwrite=overwrite,
                progress_callback=report_retina,
            )
            rows.append(result.quantification)
            state["completed_retinas"].append(retina.retina_id)
        except Exception as exc:
            failures[retina.retina_id] = f"{type(exc).__name__}: {exc}"
            state["failed_retinas"] = failures
        _atomic_json(output / "run_state.json", state)

    if progress_callback:
        progress_callback("Building aggregate Retina table", 92, 100, "Sorting Retina measurements and writing retina_summary.csv")
    rows.sort(key=lambda row: str(row["retina_id"]).lower())
    _write_csv(output / "retina_summary.csv", rows)
    _atomic_json(
        output / "run_config.json",
        {
            "schema_version": 1,
            "software_version": __version__,
            "config": asdict(config),
            "config_hash": config_hash(config),
            "selected_retinas": [item.retina_id for item in inputs],
            "projection": "maximum intensity",
            "z_mask_combination": "logical OR",
            "background": "median of valid Retina ROI outside 2D IB4 union",
            "measurement_roi": "intersection of all per-z valid Retina ROIs",
        },
    )
    if progress_callback:
        progress_callback("Recording input provenance", 95, 100, "Hashing source images, masks, ROIs, GMM table, and metadata")
    checksum_rows = []
    seen: set[str] = set()
    for retina in inputs:
        for fingerprint in retina.fingerprints:
            if fingerprint.path not in seen:
                seen.add(fingerprint.path)
                path = Path(fingerprint.path)
                checksum_rows.append({"path": fingerprint.path, "sha256": _sha256(path), "size": fingerprint.size, "mtime_ns": fingerprint.mtime_ns})
    _write_csv(output / "input_checksums.csv", checksum_rows)
    if progress_callback:
        progress_callback("Finalizing run manifest", 98, 100, "Writing run state and aggregate checksums")
    state["state"] = "failed" if failures else "complete"
    state["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(output / "run_state.json", state)
    _root_checksums(output)
    if failures:
        raise RuntimeError("FOXO1 union quantification failed for: " + ", ".join(sorted(failures)))
    if progress_callback:
        progress_callback("FOXO1 union quantification complete", 100, 100, "All selected Retina outputs and aggregate results are ready")
    return Foxo1Ib4UnionProjectResult(output, output / "retina_summary.csv", len(rows))


def inspect_foxo1_union_run(project_dir: Path | str) -> dict[str, Any]:
    root = Path(project_dir) / "foxo1_ib4_union_quantification"
    state_path = root / "run_state.json"
    if not state_path.is_file():
        return {"state": "not_started", "progress": 0, "output_dir": str(root), "failed_retinas": {}}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    total = int(state.get("total_retinas", 0))
    completed = len(state.get("completed_retinas", []))
    state["progress"] = int(round(100 * completed / total)) if total else 0
    if state.get("state") in {"running", "queued"}:
        state["state"] = "interrupted"
        state["detail"] = "The previous Browser process stopped; start the job again to resume validated Retina outputs."
    elif state.get("state") == "complete":
        required = ("retina_summary.csv", "run_config.json", "input_checksums.csv", "SHA256SUMS.txt")
        try:
            if total < 1 or completed != total or not all((root / name).is_file() for name in required):
                raise ValueError("aggregate output is missing")
            for retina_id in state.get("completed_retinas", []):
                validate_retina_output(root / "retinas" / str(retina_id))
        except Exception as exc:
            state["state"] = "incomplete"
            state["detail"] = f"A saved result is missing or invalid; start the job again to resume: {exc}"
    return state

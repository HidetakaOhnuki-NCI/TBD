from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from . import __version__
from .foxo1_background import RollingBallConfig, correct_foxo1_plane_cpu
from .foxo1_gpu import GpuUnavailable, correct_foxo1_plane_gpu, validate_gpu_backend
from .foxo1_gmm import fit_foxo1_gmm, quantify_foxo1_positive, write_foxo1_histogram_artifacts
from .foxo1_ib4_union_project import (
    Foxo1Ib4UnionConfig,
    Foxo1Ib4UnionProjectResult,
    RetinaUnionInputs,
    _atomic_json,
    _close_memmap,
    _root_checksums,
    _sha256,
    _write_csv,
    input_hash,
    resolve_retina_union_inputs,
)
from .hardware import ExecutionPlan, HardwareInventory, choose_execution_plan, detect_hardware
from .ib4_smoothing import Ib4SmoothingConfig, smooth_ib4_plane
from .ib4_smoothing_inputs import write_ib4_positive_probability
from .project import AnnotationProject


ProgressCallback = Callable[[str, int, int, str], None]


@dataclass(frozen=True)
class Foxo1RollingBallProjectConfig:
    schema_version: int = 2
    probability_tile_size: int = 2048
    histogram_bins: int = 256
    gmm_sample_cap: int = 200_000
    requested_workers: int | None = None
    rolling_ball: RollingBallConfig = field(default_factory=RollingBallConfig)
    ib4: Ib4SmoothingConfig = field(default_factory=Ib4SmoothingConfig)


@dataclass(frozen=True)
class RollingBallRetinaResult:
    retina_id: str
    output_dir: Path
    status: str
    quantification: dict[str, Any]


def _config_hash(config: Foxo1RollingBallProjectConfig) -> str:
    encoded = json.dumps(
        {"software_version": __version__, "config": asdict(config)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact_names(retina_id: str) -> tuple[str, ...]:
    return (
        f"{retina_id}_smooth_IB4_union_2D_mask.tif",
        f"{retina_id}_FOXO1_rolling_ball_normalized_max_projection.tif",
        f"{retina_id}_FOXO1_positive_mask.tif",
        f"{retina_id}_FOXO1_GMM_histogram.png",
        f"{retina_id}_FOXO1_GMM_histogram.csv",
        f"{retina_id}_FOXO1_GMM_histogram.json",
        f"{retina_id}_FOXO1_IB4_union_QC.png",
        f"{retina_id}_quantification.json",
    )


def validate_rolling_ball_retina_output(
    path: Path | str,
    expected_input_hash: str | None = None,
    expected_config_hash: str | None = None,
) -> dict[str, Any]:
    root = Path(path)
    success = root / "SUCCESS"
    checksums = root / "checksums.sha256"
    if not success.is_file() or not checksums.is_file():
        raise ValueError(f"incomplete rolling-ball Retina output: {root}")
    for line in checksums.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        artifact = root / name
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise ValueError(f"checksum mismatch: {artifact}")
    marker = json.loads(success.read_text(encoding="utf-8"))
    retina_id = str(marker["retina_id"])
    payload = json.loads((root / f"{retina_id}_quantification.json").read_text(encoding="utf-8"))
    if expected_input_hash and payload.get("input_hash") != expected_input_hash:
        raise ValueError("Retina input hash mismatch")
    if expected_config_hash and payload.get("config_hash") != expected_config_hash:
        raise ValueError("Retina config hash mismatch")
    shape = tuple(payload["image_shape"])
    union = tifffile.imread(root / f"{retina_id}_smooth_IB4_union_2D_mask.tif")
    mip = tifffile.imread(root / f"{retina_id}_FOXO1_rolling_ball_normalized_max_projection.tif")
    positive = tifffile.imread(root / f"{retina_id}_FOXO1_positive_mask.tif")
    if union.shape != shape or union.dtype != np.uint8 or not set(np.unique(union)) <= {0, 255}:
        raise ValueError("invalid rolling-ball IB4 union contract")
    if mip.shape != shape or mip.dtype != np.float32:
        raise ValueError("invalid rolling-ball normalized MIP contract")
    if positive.shape != shape or positive.dtype != np.uint8 or not set(np.unique(positive)) <= {0, 255}:
        raise ValueError("invalid FOXO1-positive mask contract")
    for name in _artifact_names(retina_id):
        if not (root / name).is_file():
            raise ValueError(f"missing rolling-ball artifact: {name}")
    return payload


def _correct_plane_worker(args: tuple[Path, Path, float, RollingBallConfig, int, Path]) -> tuple[Path, float]:
    ch01, roi_path, xy_um, config, workers, output = args
    started = time.perf_counter()
    image = tifffile.memmap(ch01)
    roi_raw = tifffile.memmap(roi_path)
    try:
        corrected = correct_foxo1_plane_cpu(image, np.asarray(roi_raw) != 0, xy_um, config, workers=workers)
        tifffile.imwrite(output, corrected, photometric="minisblack")
    finally:
        _close_memmap(image)
        _close_memmap(roi_raw)
    return output, time.perf_counter() - started


def _write_qc(path: Path, mip: np.ndarray, union: np.ndarray, positive: np.ndarray, caption: str) -> None:
    valid = union | positive
    values = mip[valid] if valid.any() else mip.reshape(-1)
    low, high = (float(value) for value in np.percentile(values, (1, 99.5)))
    gray = np.clip((mip - low) / max(high - low, 1e-6), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1) * 255
    rgb[union] = rgb[union] * 0.55 + np.array([0, 190, 60], np.float32) * 0.45
    rgb[positive] = np.array([255, 60, 40], np.float32)
    image = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    canvas = Image.new("RGB", (image.width, image.height + 58), "black")
    canvas.paste(image, (0, 0))
    ImageDraw.Draw(canvas).multiline_text((8, image.height + 5), caption, fill="white", spacing=2)
    canvas.save(path, optimize=True)


def process_rolling_ball_retina(
    inputs: RetinaUnionInputs,
    output_root: Path | str,
    config: Foxo1RollingBallProjectConfig,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> RollingBallRetinaResult:
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    final = root / "retinas" / inputs.retina_id
    in_hash, cfg_hash = input_hash(inputs), _config_hash(config)

    def report(stage: str, progress: float, detail: str) -> None:
        if progress_callback:
            progress_callback(stage, min(100, max(0, int(round(progress)))), 100, detail)

    if final.exists():
        try:
            payload = validate_rolling_ball_retina_output(final, in_hash, cfg_hash)
        except (ValueError, OSError, json.JSONDecodeError):
            if not overwrite:
                raise FileExistsError(f"Retina output differs; explicit overwrite is required: {final}")
        else:
            if not overwrite:
                report("Reusing validated Retina result", 100, f"{inputs.retina_id}: hashes match")
                return RollingBallRetinaResult(inputs.retina_id, final, "skipped", payload)

    with tifffile.TiffFile(inputs.planes[0].valid_roi) as tif:
        shape = tuple(int(value) for value in tif.series[0].shape)
    inventory = detect_hardware()
    plan = choose_execution_plan(inventory, shape, len(inputs.planes), config.requested_workers)
    report("Selecting hardware backend", 1, f"{plan.backend}: {plan.backend_reason}; z_workers={plan.z_workers}")
    work = root / ".work" / inputs.retina_id
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    union = np.zeros(shape, bool)
    measurement_roi = np.ones(shape, bool)
    probability_path = work / "ib4_probability.float32.dat"
    probability = np.memmap(probability_path, mode="w+", dtype=np.float32, shape=shape)
    plane_qc: list[dict[str, Any]] = []
    stage_timings: dict[str, float] = {}
    started = time.perf_counter()
    try:
        for index, plane in enumerate(inputs.planes, 1):
            plane_start = 3 + (index - 1) * 32 / len(inputs.planes)
            report("Smoothing IB4 z mask", plane_start, f"{inputs.retina_id}: z={plane.z_index} ({index}/{len(inputs.planes)})")
            ib4 = tifffile.memmap(plane.ch02)
            strong_raw = tifffile.memmap(plane.ib4_mask)
            roi_raw = tifffile.memmap(plane.valid_roi)
            try:
                strong = np.asarray(strong_raw) != 0
                roi = np.asarray(roi_raw) != 0
                measurement_roi &= roi
                write_ib4_positive_probability(ib4, plane.gmm, probability, config.probability_tile_size)
            finally:
                _close_memmap(ib4)
                _close_memmap(strong_raw)
                _close_memmap(roi_raw)
            smooth = smooth_ib4_plane(strong, probability, roi, inputs.calibration.xy_um, config.ib4)
            union |= smooth.cytoplasm_mask
            plane_qc.append({
                "z_index": plane.z_index,
                "gmm_input_name": plane.gmm.input_name,
                "smoothing_metrics": asdict(smooth.metrics),
                "smoothing_qc_required": smooth.qc_required,
                "smoothing_qc_reasons": list(smooth.qc_reasons),
            })
        union &= measurement_roi
        stage_timings["ib4_smoothing_seconds"] = time.perf_counter() - started

        corrected_paths = [work / f"z{plane.z_index:04d}_corrected.tif" for plane in inputs.planes]
        correction_started = time.perf_counter()
        backend_used = plan.backend
        fallback_reason = ""
        if plan.backend == "cuda":
            try:
                equivalence = validate_gpu_backend(config.rolling_ball)
                for index, (plane, destination) in enumerate(zip(inputs.planes, corrected_paths, strict=True), 1):
                    report("GPU rolling-ball correction", 35 + 35 * index / len(inputs.planes), f"{inputs.retina_id}: z={plane.z_index}")
                    image = tifffile.memmap(plane.ch01)
                    roi_raw = tifffile.memmap(plane.valid_roi)
                    try:
                        corrected = correct_foxo1_plane_gpu(image, np.asarray(roi_raw) != 0, inputs.calibration.xy_um, config.rolling_ball)
                        tifffile.imwrite(destination, corrected, photometric="minisblack")
                    finally:
                        _close_memmap(image)
                        _close_memmap(roi_raw)
            except GpuUnavailable as exc:
                backend_used = "cpu"
                fallback_reason = str(exc)
                equivalence = None
                for path in corrected_paths:
                    path.unlink(missing_ok=True)
        else:
            equivalence = None
        if backend_used == "cpu":
            tasks = [
                (plane.ch01, plane.valid_roi, inputs.calibration.xy_um, config.rolling_ball, plan.cpu_threads_per_worker, destination)
                for plane, destination in zip(inputs.planes, corrected_paths, strict=True)
            ]
            if plan.z_workers == 1:
                for index, task in enumerate(tasks, 1):
                    report("CPU rolling-ball correction", 35 + 35 * (index - 1) / len(tasks), f"{inputs.retina_id}: z={inputs.planes[index-1].z_index}")
                    _correct_plane_worker(task)
            else:
                with ProcessPoolExecutor(max_workers=plan.z_workers) as executor:
                    futures = {executor.submit(_correct_plane_worker, task): index for index, task in enumerate(tasks, 1)}
                    for completed, future in enumerate(as_completed(futures), 1):
                        future.result()
                        report("Parallel CPU rolling-ball correction", 35 + 35 * completed / len(tasks), f"{inputs.retina_id}: completed z planes {completed}/{len(tasks)}")
        stage_timings["rolling_ball_seconds"] = time.perf_counter() - correction_started

        report("Building normalized FOXO1 maximum projection", 72, f"{inputs.retina_id}: merging {len(corrected_paths)} corrected z planes")
        mip = np.zeros(shape, np.float32)
        for path in corrected_paths:
            corrected = tifffile.memmap(path)
            try:
                np.maximum(mip, corrected, out=mip)
            finally:
                _close_memmap(corrected)
        mip[~measurement_roi] = 0
        territory = union & measurement_roi
        report("Fitting per-Retina 3-component FOXO1 GMM", 77, f"{inputs.retina_id}: {np.count_nonzero(territory)} IB4-union pixels")
        fitted = fit_foxo1_gmm(mip[territory], inputs.retina_id, config.gmm_sample_cap)
        metrics, positive = quantify_foxo1_positive(mip, territory, inputs.calibration, fitted)
        report("Writing FOXO1 masks and histogram", 84, f"{inputs.retina_id}: threshold={fitted.linear_threshold:.6g}")
        tifffile.imwrite(work / f"{inputs.retina_id}_smooth_IB4_union_2D_mask.tif", union.astype(np.uint8) * 255)
        tifffile.imwrite(work / f"{inputs.retina_id}_FOXO1_rolling_ball_normalized_max_projection.tif", mip, photometric="minisblack")
        tifffile.imwrite(work / f"{inputs.retina_id}_FOXO1_positive_mask.tif", positive.astype(np.uint8) * 255)
        write_foxo1_histogram_artifacts(mip[territory], fitted, work, inputs.retina_id, config.histogram_bins)
        caption = (
            f"{inputs.retina_id} | 100 um rolling-ball per Z | {backend_used}\n"
            f"FOXO1+ threshold={fitted.linear_threshold:.4g} | area={metrics.foxo1_positive_area_um2:.4g} um2 | integrated={metrics.foxo1_positive_integrated_intensity:.4g}"
        )
        _write_qc(work / f"{inputs.retina_id}_FOXO1_IB4_union_QC.png", mip, union, positive, caption)
        stage_timings["total_seconds"] = time.perf_counter() - started
        payload: dict[str, Any] = {
            "schema_version": 2,
            "retina_id": inputs.retina_id,
            "z_plane_count": len(inputs.planes),
            "z_identifiers": [plane.z_index for plane in inputs.planes],
            "image_shape": list(shape),
            **asdict(metrics),
            "primary_metrics": ["foxo1_positive_area_um2", "foxo1_positive_integrated_intensity"],
            "rolling_ball": asdict(config.rolling_ball),
            "projection": "maximum intensity after per-Z rolling-ball subtraction",
            "gmm": fitted.to_dict(),
            "hardware": inventory.to_dict(),
            "execution_plan": plan.to_dict(),
            "backend_used": backend_used,
            "gpu_fallback_reason": fallback_reason,
            "gpu_equivalence": equivalence,
            "stage_timings": stage_timings,
            "total_seconds": stage_timings["total_seconds"],
            "measurement_roi_rule": "intersection of all per-z valid Retina ROIs",
            "input_hash": in_hash,
            "config_hash": cfg_hash,
            "software_version": __version__,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "plane_qc": plane_qc,
        }
        _atomic_json(work / f"{inputs.retina_id}_quantification.json", payload)
        checksum_lines = [f"{_sha256(work / name)}  {name}" for name in _artifact_names(inputs.retina_id)]
        (work / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        _atomic_json(work / "SUCCESS", {"retina_id": inputs.retina_id, "input_hash": in_hash, "config_hash": cfg_hash})
        validate_rolling_ball_retina_output(work, in_hash, cfg_hash)
    finally:
        _close_memmap(probability)
        probability_path.unlink(missing_ok=True)
        for path in work.glob("z*_corrected.tif") if work.exists() else ():
            path.unlink(missing_ok=True)

    report("Publishing validated Retina result", 99, inputs.retina_id)
    final.parent.mkdir(parents=True, exist_ok=True)
    backup = root / ".work" / f"{inputs.retina_id}.previous"
    if backup.exists():
        shutil.rmtree(backup)
    if final.exists():
        os.replace(final, backup)
    try:
        os.replace(work, final)
    except Exception:
        if backup.exists() and not final.exists():
            os.replace(backup, final)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    report("Retina complete", 100, inputs.retina_id)
    return RollingBallRetinaResult(inputs.retina_id, final, "complete", payload)


def run_foxo1_rolling_ball_project(
    project: AnnotationProject,
    input_dir: Path | str,
    metadata_dir: Path | str,
    config: Foxo1RollingBallProjectConfig | None = None,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> Foxo1Ib4UnionProjectResult:
    config = config or Foxo1RollingBallProjectConfig()
    output = Path(project.project_dir).resolve() / "foxo1_rolling_ball_gmm_quantification"
    output.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback("Discovering Retina inputs", 0, 100, "Matching ch01/ch02 Z planes, ROIs, masks, and GMMs")
    old_config = Foxo1Ib4UnionConfig(probability_tile_size=config.probability_tile_size, ib4=config.ib4)
    inputs = resolve_retina_union_inputs(project, input_dir, metadata_dir, old_config)
    state: dict[str, Any] = {
        "schema_version": 2,
        "state": "running",
        "total_retinas": len(inputs),
        "completed_retinas": [],
        "failed_retinas": {},
        "output_dir": str(output),
        "config_hash": _config_hash(config),
    }
    _atomic_json(output / "run_state.json", state)
    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for index, retina in enumerate(inputs, 1):
        def report_retina(stage: str, completed: int, total: int, detail: str) -> None:
            if progress_callback:
                progress = int(round(2 + 88 * ((index - 1) + completed / max(total, 1)) / len(inputs)))
                progress_callback(stage, min(90, progress), 100, detail)
        try:
            result = process_rolling_ball_retina(retina, output, config, overwrite, report_retina)
            rows.append(result.quantification)
            state["completed_retinas"].append(retina.retina_id)
        except Exception as exc:
            failures[retina.retina_id] = f"{type(exc).__name__}: {exc}"
            state["failed_retinas"] = failures
        _atomic_json(output / "run_state.json", state)
    rows.sort(key=lambda row: str(row["retina_id"]).lower())
    if progress_callback:
        progress_callback("Building aggregate FOXO1 table", 92, 100, "Writing retina_summary.csv")
    _write_csv(output / "retina_summary.csv", rows)
    _atomic_json(output / "run_config.json", {
        "schema_version": 2,
        "software_version": __version__,
        "config": asdict(config),
        "config_hash": _config_hash(config),
        "selected_retinas": [item.retina_id for item in inputs],
        "projection": "maximum intensity after per-Z rolling-ball subtraction",
        "gmm": "per-Retina three-component GaussianMixture on log1p intensity",
        "threshold": "weighted-density boundary between middle and strongest components",
        "citations": [
            "Sternberg SR. Computer. 1983;16(1):22-34. doi:10.1109/MC.1983.1654163",
            "van der Walt S et al. PeerJ. 2014;2:e453. doi:10.7717/peerj.453",
            "Pedregosa F et al. JMLR. 2011;12(85):2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html",
        ],
    })
    checksum_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for retina in inputs:
        for fingerprint in retina.fingerprints:
            if fingerprint.path not in seen:
                seen.add(fingerprint.path)
                source = Path(fingerprint.path)
                checksum_rows.append({"path": fingerprint.path, "sha256": _sha256(source), "size": fingerprint.size, "mtime_ns": fingerprint.mtime_ns})
    _write_csv(output / "input_checksums.csv", checksum_rows)
    state["state"] = "failed" if failures else "complete"
    state["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(output / "run_state.json", state)
    _root_checksums(output)
    if failures:
        raise RuntimeError("Rolling-ball FOXO1 quantification failed for: " + ", ".join(sorted(failures)))
    if progress_callback:
        progress_callback("Rolling-ball FOXO1 quantification complete", 100, 100, "All Retina outputs are validated")
    return Foxo1Ib4UnionProjectResult(output, output / "retina_summary.csv", len(rows))


def inspect_foxo1_rolling_ball_run(project_dir: Path | str) -> dict[str, Any]:
    root = Path(project_dir) / "foxo1_rolling_ball_gmm_quantification"
    state_path = root / "run_state.json"
    if not state_path.is_file():
        return {"state": "not_started", "progress": 0, "output_dir": str(root), "failed_retinas": {}}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    total = int(state.get("total_retinas", 0))
    completed = len(state.get("completed_retinas", []))
    state["progress"] = int(round(100 * completed / total)) if total else 0
    if state.get("state") in {"running", "queued"}:
        state["state"] = "interrupted"
        state["detail"] = "The previous process stopped; restart to reuse validated Retina outputs."
    elif state.get("state") == "complete":
        try:
            for retina_id in state.get("completed_retinas", []):
                validate_rolling_ball_retina_output(root / "retinas" / str(retina_id))
        except Exception as exc:
            state["state"] = "incomplete"
            state["detail"] = f"A saved Retina result is invalid: {exc}"
    return state

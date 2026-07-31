from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import time
import traceback
from typing import Any, Iterable

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import tifffile

from .artifacts import resolve_debris_candidates
from .config import MaskConfig, validate_config
from .gmm import classify_pixels_with_gmm, fit_ib4_gmm
from .io import discover_ch02_files, output_paths, read_image_info
from .preview import estimate_tissue_mask, make_preview
from .qc import (
    build_qc_row,
    write_artifact_tiff,
    write_gmm_json,
    write_mask_tiff,
    write_qc_overlay,
)
from .segment import segment_full_image


def estimate_safe_workers(
    files: Iterable[Path],
    requested: int,
    available_ram: int | None = None,
) -> int:
    sources = list(files)
    if requested < 1:
        raise ValueError("requested workers must be at least 1")
    available = int(available_ram or psutil.virtual_memory().available)
    largest_file = max((p.stat().st_size for p in sources if p.exists()), default=0)
    per_worker = max(1_500_000_000, largest_file * 5 + 512_000_000)
    ram_workers = max(1, int((available * 0.70) // per_worker))
    return max(1, min(requested, len(sources) or 1, ram_workers))


def merge_metrics(
    full_resolution: dict[str, float | int],
    preview_metrics: dict[str, float | int],
) -> dict[str, float | int]:
    merged = dict(full_resolution)
    merged.update({f"preview_{key}": value for key, value in preview_metrics.items()})
    return merged


def _close_memmap(array: np.ndarray | None) -> None:
    if isinstance(array, np.memmap):
        array.flush()
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()


def _error_row(source: Path, elapsed: float, error: str) -> dict[str, Any]:
    return build_qc_row(
        input_name=source.name,
        shape=(0, 0),
        pixel_size_um=0.0,
        metrics={},
        gmm_diagnostics={},
        elapsed_seconds=elapsed,
        error=error,
    )


def process_one(
    source: Path | str,
    output_dir: Path | str,
    config: MaskConfig,
    overwrite: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(source, output_dir)
    mask_map: np.memmap | None = None
    artifact_map: np.memmap | None = None
    mask_tmp = output_dir / f".{paths.mask.stem}.{os.getpid()}.tmp"
    artifact_tmp = output_dir / f".{paths.artifact.stem}.{os.getpid()}.tmp"
    try:
        existing = [p for p in (paths.mask, paths.overlay, paths.artifact, paths.gmm) if p.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                "outputs already exist; use --overwrite: "
                + ", ".join(p.name for p in existing)
            )

        info = read_image_info(source, config.pixel_size_um)
        try:
            image = tifffile.memmap(source)
        except ValueError:
            image = tifffile.imread(source)
        if image.ndim != 2:
            raise ValueError(f"expected a 2D grayscale TIFF, got shape {image.shape}")

        preview = make_preview(image, info.pixel_size_um, config)
        tissue = estimate_tissue_mask(preview)
        with threadpool_limits(limits=1):
            fitted = fit_ib4_gmm(preview.image, config, fit_mask=tissue)
            preview_classes, preview_confidence = classify_pixels_with_gmm(
                preview.image,
                fitted,
            )
        artifact_result = resolve_debris_candidates(
            preview,
            preview_classes,
            tissue,
            config,
        )

        mask_map = np.memmap(mask_tmp, mode="w+", dtype=np.uint8, shape=image.shape)
        artifact_map = np.memmap(
            artifact_tmp,
            mode="w+",
            dtype=np.uint8,
            shape=image.shape,
        )
        with threadpool_limits(limits=1):
            metrics = segment_full_image(
                image,
                fitted,
                artifact_result.labels,
                preview.scale,
                config,
                mask_map,
                artifact_map,
            )
        metrics = merge_metrics(metrics, artifact_result.metrics)
        metrics["preview_low_confidence_pixels"] = int(
            np.count_nonzero(preview_confidence < config.gmm_min_posterior)
        )

        write_mask_tiff(paths.mask, mask_map != 0, info.pixel_size_um)
        write_artifact_tiff(paths.artifact, artifact_map, info.pixel_size_um)
        write_qc_overlay(paths.overlay, image, mask_map != 0, artifact_map)
        gmm_record = fitted.to_dict()
        gmm_record.update(
            {
                "input_name": source.name,
                "pixel_size_um": info.pixel_size_um,
                "preview_scale": preview.scale,
                "artifact_metrics": artifact_result.metrics,
            }
        )
        write_gmm_json(paths.gmm, gmm_record)

        elapsed = time.perf_counter() - started
        return build_qc_row(
            input_name=source.name,
            shape=image.shape,
            pixel_size_um=info.pixel_size_um,
            metrics=metrics,
            gmm_diagnostics=fitted.diagnostics.to_dict(),
            elapsed_seconds=elapsed,
            error="",
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        message = f"{type(exc).__name__}: {exc}"
        details = traceback.format_exc(limit=5)
        row = _error_row(source, elapsed, message)
        row["traceback"] = details
        return row
    finally:
        _close_memmap(mask_map)
        _close_memmap(artifact_map)
        for temporary in (mask_tmp, artifact_tmp):
            try:
                temporary.unlink(missing_ok=True)
            except PermissionError:
                pass


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_batch(
    input_path: Path | str,
    output_dir: Path | str,
    config: MaskConfig,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    config = validate_config(config)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if input_path.is_file():
        files = [input_path]
    else:
        files = discover_ch02_files(input_path)
    if not files:
        return []

    workers = estimate_safe_workers(files, config.max_workers)
    if workers == 1:
        rows = [process_one(path, output_dir, config, overwrite) for path in files]
    else:
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_one, path, output_dir, config, overwrite): path
                for path in files
            }
            for future in as_completed(futures):
                try:
                    rows.append(future.result())
                except Exception as exc:
                    rows.append(_error_row(futures[future], 0.0, f"worker failure: {exc}"))
    rows.sort(key=lambda row: str(row.get("input_name", "")).lower())
    _write_summary(output_dir / "QC_summary.csv", rows)
    return rows

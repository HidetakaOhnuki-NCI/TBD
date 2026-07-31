from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import tifffile

from .artifacts import DEBRIS, IRIS, UNCERTAIN
from .config import MaskConfig

VESSEL_GREEN = (0, 255, 0)
DEBRIS_RED = (255, 0, 0)
IRIS_YELLOW = (255, 255, 0)
UNCERTAIN_BLUE = (0, 128, 255)


def write_mask_tiff(
    path: Path | str,
    mask: np.ndarray,
    pixel_size_um: float | None = None,
) -> None:
    data = np.where(mask, 255, 0).astype(np.uint8)
    metadata: dict[str, Any] = {"axes": "YX"}
    resolution = None
    if pixel_size_um is not None:
        metadata["unit"] = "um"
        resolution = (1.0 / pixel_size_um, 1.0 / pixel_size_um)
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        photometric="minisblack",
        metadata=metadata,
        resolution=resolution,
    )


def write_artifact_tiff(
    path: Path | str,
    labels: np.ndarray,
    pixel_size_um: float | None = None,
) -> None:
    data = np.asarray(labels, dtype=np.uint8)
    metadata: dict[str, Any] = {"axes": "YX"}
    resolution = None
    if pixel_size_um is not None:
        metadata["unit"] = "um"
        resolution = (1.0 / pixel_size_um, 1.0 / pixel_size_um)
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        photometric="minisblack",
        metadata=metadata,
        resolution=resolution,
    )


def _display_bounds(source: np.ndarray, max_sample_pixels: int = 2_000_000) -> tuple[float, float]:
    step = max(1, int(np.ceil(np.sqrt(source.size / max_sample_pixels))))
    sample = np.asarray(source[::step, ::step])
    return tuple(float(v) for v in np.percentile(sample, (1.0, 99.8)))


def _display_gray(
    source: np.ndarray,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    values = np.asarray(source, dtype=np.float32)
    low, high = bounds or _display_bounds(source)
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - low) * (180.0 / (high - low)), 0, 180).astype(np.uint8)


def make_overlay(
    source: np.ndarray,
    mask: np.ndarray,
    artifact_labels: np.ndarray,
) -> np.ndarray:
    if source.shape != mask.shape or source.shape != artifact_labels.shape:
        raise ValueError("source, mask, and artifact labels must have equal shapes")
    gray = _display_gray(source)
    overlay = np.repeat(gray[..., None], 3, axis=2)
    overlay[mask] = VESSEL_GREEN
    overlay[artifact_labels == DEBRIS] = DEBRIS_RED
    overlay[artifact_labels == IRIS] = IRIS_YELLOW
    overlay[artifact_labels == UNCERTAIN] = UNCERTAIN_BLUE
    return overlay


def write_qc_overlay(
    path: Path | str,
    source: np.ndarray,
    mask: np.ndarray,
    artifact_labels: np.ndarray,
    tile_size: int = 2048,
) -> None:
    if source.shape != mask.shape or source.shape != artifact_labels.shape:
        raise ValueError("source, mask, and artifact labels must have equal shapes")
    bounds = _display_bounds(source)
    overlay = tifffile.memmap(
        path,
        shape=source.shape + (3,),
        dtype=np.uint8,
        photometric="rgb",
        bigtiff=(source.size * 3 > 4_000_000_000),
    )
    try:
        for y0 in range(0, source.shape[0], tile_size):
            y1 = min(source.shape[0], y0 + tile_size)
            for x0 in range(0, source.shape[1], tile_size):
                x1 = min(source.shape[1], x0 + tile_size)
                source_tile = source[y0:y1, x0:x1]
                mask_tile = mask[y0:y1, x0:x1]
                artifact_tile = artifact_labels[y0:y1, x0:x1]
                gray = _display_gray(source_tile, bounds)
                tile = np.repeat(gray[..., None], 3, axis=2)
                tile[mask_tile] = VESSEL_GREEN
                tile[artifact_tile == DEBRIS] = DEBRIS_RED
                tile[artifact_tile == IRIS] = IRIS_YELLOW
                tile[artifact_tile == UNCERTAIN] = UNCERTAIN_BLUE
                overlay[y0:y1, x0:x1] = tile
        overlay.flush()
    finally:
        mmap = getattr(overlay, "_mmap", None)
        if mmap is not None:
            mmap.close()


def build_qc_row(
    *,
    input_name: str,
    shape: tuple[int, int],
    pixel_size_um: float,
    metrics: Mapping[str, float | int],
    gmm_diagnostics: Mapping[str, Any],
    elapsed_seconds: float,
    error: str,
) -> dict[str, Any]:
    total = max(1, int(shape[0] * shape[1]))
    mask_pixels = int(metrics.get("mask_pixels", 0))
    uncertain = int(metrics.get("uncertain_pixels", 0))
    low_confidence = int(metrics.get("low_confidence_pixels", 0))
    converged = bool(gmm_diagnostics.get("converged", False))
    background_largest = bool(
        gmm_diagnostics.get("background_has_largest_weight", False)
    )
    needs_review = bool(
        error
        or uncertain > 0
        or not converged
        or not background_largest
        or low_confidence / total > 0.01
    )
    return {
        "input_name": input_name,
        "height": int(shape[0]),
        "width": int(shape[1]),
        "pixel_size_um": float(pixel_size_um),
        "ib4_pixels": mask_pixels,
        "ib4_fraction": mask_pixels / total,
        "debris_pixels": int(metrics.get("debris_pixels", 0)),
        "iris_pixels": int(metrics.get("iris_pixels", 0)),
        "uncertain_pixels": uncertain,
        "low_confidence_pixels": low_confidence,
        "gmm_converged": int(converged),
        "background_has_largest_weight": int(background_largest),
        "elapsed_seconds": float(elapsed_seconds),
        "needs_review": int(needs_review),
        "error": error,
    }


def write_gmm_json(path: Path | str, record: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(dict(record), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_run_config(
    path: Path | str,
    config: MaskConfig,
    arguments: Sequence[str],
    input_dir: Path | str,
    output_dir: Path | str,
) -> None:
    packages = {}
    for name in ("numpy", "scipy", "scikit-image", "scikit-learn", "tifffile", "pillow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(Path(input_dir).resolve()),
        "output_dir": str(Path(output_dir).resolve()),
        "arguments": list(arguments),
        "config": config.to_dict(),
        "package_versions": packages,
    }
    Path(path).write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

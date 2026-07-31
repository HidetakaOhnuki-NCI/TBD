from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import to_analysis_uint16
from .stack_manifest import PhysicalCalibration


@dataclass(frozen=True)
class Foxo1Ib4UnionMetrics:
    valid_roi_pixel_count: int
    valid_roi_area_um2: float
    ib4_positive_pixel_count: int
    ib4_positive_area_um2: float
    ib4_positive_roi_fraction: float
    raw_mean: float
    raw_median: float
    raw_maximum: float
    raw_integrated: float
    background_intensity: float
    corrected_mean: float
    corrected_median: float
    corrected_maximum: float
    corrected_integrated: float
    saturated_pixel_count: int
    saturated_pixel_fraction: float


def _require_same_2d_shape(*arrays: np.ndarray) -> tuple[int, int]:
    shapes = {np.asarray(array).shape for array in arrays}
    if len(shapes) != 1 or not shapes or len(next(iter(shapes))) != 2:
        raise ValueError("all FOXO1 union arrays must share one 2D shape")
    return next(iter(shapes))


def update_union_and_maximum(
    union: np.ndarray,
    maximum: np.ndarray,
    smooth_mask: np.ndarray,
    foxo1_plane: np.ndarray,
) -> None:
    _require_same_2d_shape(union, maximum, smooth_mask, foxo1_plane)
    if np.dtype(union.dtype) != np.dtype(bool) or np.dtype(maximum.dtype) != np.dtype(np.uint16):
        raise ValueError("union must be Boolean and maximum must be uint16")
    np.logical_or(union, np.asarray(smooth_mask, dtype=bool), out=union)
    np.maximum(maximum, to_analysis_uint16(foxo1_plane), out=maximum)


def corrected_projection(
    maximum: np.ndarray,
    background: float,
    valid_roi: np.ndarray,
) -> np.ndarray:
    _require_same_2d_shape(maximum, valid_roi)
    corrected = np.maximum(np.asarray(maximum, dtype=np.float32) - np.float32(background), 0)
    corrected[~np.asarray(valid_roi, dtype=bool)] = 0
    return corrected


def quantify_2d_union(
    maximum: np.ndarray,
    union: np.ndarray,
    valid_roi: np.ndarray,
    calibration: PhysicalCalibration,
) -> Foxo1Ib4UnionMetrics:
    _require_same_2d_shape(maximum, union, valid_roi)
    if calibration.xy_um <= 0:
        raise ValueError("xy calibration must be positive")
    values = to_analysis_uint16(maximum)
    roi = np.asarray(valid_roi, dtype=bool)
    territory = np.asarray(union, dtype=bool) & roi
    background_mask = roi & ~territory
    if not np.any(background_mask):
        raise ValueError("no valid background pixels outside the 2D IB4 union")
    if not np.any(territory):
        raise ValueError("no IB4-positive pixels inside the valid Retina ROI")

    background = float(np.median(values[background_mask]))
    raw = values[territory].astype(np.float64)
    corrected = np.maximum(raw - background, 0)
    roi_count = int(np.count_nonzero(roi))
    ib4_count = int(raw.size)
    pixel_area = float(calibration.xy_um**2)
    saturated = int(np.count_nonzero(raw >= np.iinfo(np.uint16).max))
    return Foxo1Ib4UnionMetrics(
        valid_roi_pixel_count=roi_count,
        valid_roi_area_um2=float(roi_count * pixel_area),
        ib4_positive_pixel_count=ib4_count,
        ib4_positive_area_um2=float(ib4_count * pixel_area),
        ib4_positive_roi_fraction=float(ib4_count / roi_count),
        raw_mean=float(np.mean(raw)),
        raw_median=float(np.median(raw)),
        raw_maximum=float(np.max(raw)),
        raw_integrated=float(np.sum(raw)),
        background_intensity=background,
        corrected_mean=float(np.mean(corrected)),
        corrected_median=float(np.median(corrected)),
        corrected_maximum=float(np.max(corrected)),
        corrected_integrated=float(np.sum(corrected)),
        saturated_pixel_count=saturated,
        saturated_pixel_fraction=float(saturated / ib4_count),
    )

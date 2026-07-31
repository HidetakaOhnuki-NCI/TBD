from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import rolling_ball
from skimage.transform import resize


ProgressCallback = Callable[[str, str], None]


@dataclass(frozen=True)
class RollingBallConfig:
    radius_um: float = 100.0
    large_radius_threshold_px: float = 100.0
    shrink_factor: int = 8


def rolling_ball_radius_px(radius_um: float, xy_um: float) -> float:
    if radius_um <= 0 or xy_um <= 0:
        raise ValueError("rolling-ball radius and XY calibration must be positive")
    return float(radius_um / xy_um)


def _validate_inputs(image: np.ndarray, valid_roi: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(image)
    roi = np.asarray(valid_roi, dtype=bool)
    if values.ndim != 2 or values.shape != roi.shape:
        raise ValueError("FOXO1 image and valid ROI must share one 2D shape")
    if factor < 1:
        raise ValueError("minimum-pooling factor must be positive")
    if not roi.any():
        raise ValueError("valid Retina ROI is empty")
    return values, roi


def minimum_pool_valid(
    image: np.ndarray,
    valid_roi: np.ndarray,
    factor: int,
) -> tuple[np.ndarray, np.ndarray]:
    values, roi = _validate_inputs(image, valid_roi, factor)
    height, width = values.shape
    pooled_height = (height + factor - 1) // factor
    pooled_width = (width + factor - 1) // factor
    padded_shape = (pooled_height * factor, pooled_width * factor)
    padded = np.full(padded_shape, np.inf, np.float32)
    padded_roi = np.zeros(padded_shape, bool)
    padded[:height, :width] = np.asarray(values, dtype=np.float32)
    padded_roi[:height, :width] = roi
    padded[~padded_roi] = np.inf
    pooled = padded.reshape(pooled_height, factor, pooled_width, factor).min(axis=(1, 3))
    pooled_roi = padded_roi.reshape(pooled_height, factor, pooled_width, factor).any(axis=(1, 3))
    if not pooled_roi.all():
        indices = ndi.distance_transform_edt(~pooled_roi, return_distances=False, return_indices=True)
        pooled[~pooled_roi] = pooled[tuple(index[~pooled_roi] for index in indices)]
    return pooled.astype(np.float32, copy=False), pooled_roi


def correct_foxo1_plane_cpu(
    image: np.ndarray,
    valid_roi: np.ndarray,
    xy_um: float,
    config: RollingBallConfig | None = None,
    workers: int = 1,
    progress_callback: ProgressCallback | None = None,
) -> np.ndarray:
    config = config or RollingBallConfig()
    values, roi = _validate_inputs(image, valid_roi, 1)
    if workers < 1:
        raise ValueError("rolling-ball workers must be positive")
    radius_px = rolling_ball_radius_px(config.radius_um, xy_um)
    factor = config.shrink_factor if radius_px > config.large_radius_threshold_px else 1
    if factor < 1:
        raise ValueError("rolling-ball shrink factor must be positive")

    def report(stage: str, detail: str) -> None:
        if progress_callback:
            progress_callback(stage, detail)

    report("Minimum-pooling ch01", f"factor={factor}; physical radius={config.radius_um:g} um")
    small, _ = minimum_pool_valid(values, roi, factor)
    report("Estimating rolling-ball background", f"radius={radius_px / factor:.3f} pooled pixels")
    background_small = rolling_ball(small, radius=radius_px / factor, workers=workers)
    report("Enlarging local background", f"restoring background to {values.shape[0]}x{values.shape[1]}")
    if factor == 1:
        background = np.asarray(background_small, dtype=np.float32)
    else:
        background = resize(
            background_small,
            values.shape,
            order=1,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.float32, copy=False)
    report("Subtracting local background", "clamping negative values and clearing ROI exterior")
    corrected = np.maximum(np.asarray(values, dtype=np.float32) - background, 0).astype(np.float32, copy=False)
    corrected[~roi] = 0
    return corrected

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology

from .config import MaskConfig


@dataclass(frozen=True)
class PreviewData:
    image: np.ndarray
    display: np.ndarray
    scale: int
    clip_low: float
    clip_high: float
    pixel_size_um: float


def make_preview(
    image: np.ndarray,
    pixel_size_um: float,
    config: MaskConfig,
) -> PreviewData:
    if image.ndim != 2:
        raise ValueError("preview input must be a 2D image")
    scale = max(1, int(round(config.preview_target_um / pixel_size_um)))
    sampled = np.asarray(image[::scale, ::scale])
    values = sampled.astype(np.float32, copy=False)
    low, high = (
        float(v)
        for v in np.percentile(
            values,
            (config.gmm_clip_low_percentile, config.gmm_clip_high_percentile),
        )
    )
    if high <= low:
        high = low + 1.0
    display = np.clip((values - low) / (high - low), 0.0, 1.0).astype(
        np.float32,
        copy=False,
    )
    return PreviewData(
        image=sampled,
        display=display,
        scale=scale,
        clip_low=low,
        clip_high=high,
        pixel_size_um=pixel_size_um * scale,
    )


def estimate_tissue_mask(preview: PreviewData) -> np.ndarray:
    image = preview.display
    if not np.any(image > 0):
        return np.zeros(image.shape, dtype=bool)

    threshold = float(filters.threshold_otsu(image))
    positive = image[image > 0]
    threshold = min(threshold, float(np.percentile(positive, 35)))
    tissue = image >= max(threshold, np.finfo(np.float32).eps)
    tissue = morphology.closing(tissue, morphology.disk(3))
    tissue = ndi.binary_fill_holes(tissue)
    min_size = max(16, int(round(tissue.size * 0.005)))
    tissue = morphology.remove_small_objects(tissue, max_size=min_size - 1)
    return np.asarray(tissue, dtype=bool)

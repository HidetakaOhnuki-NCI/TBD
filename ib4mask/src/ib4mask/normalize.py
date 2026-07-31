from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .io import to_analysis_uint16


@dataclass(frozen=True)
class NormalizationStats:
    clip_low: float
    clip_high: float
    background_location: float
    background_scale: float
    valid_pixel_count: int
    fit_sample_count: int
    log_transform: str = "log1p"

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def sample_valid_values(
    image: np.ndarray,
    valid_mask: np.ndarray,
    max_samples: int,
    random_state: int,
    tile_size: int = 2048,
) -> np.ndarray:
    array = np.asarray(image)
    mask = np.asarray(valid_mask)
    if array.shape != mask.shape:
        raise ValueError("valid mask must match image shape")
    if array.ndim == 1:
        array = array.reshape(1, -1)
        mask = mask.reshape(1, -1)
    elif array.ndim != 2:
        raise ValueError("normalization expects a 1D sample or 2D image")
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    if tile_size < 16:
        raise ValueError("tile_size must be at least 16")

    rng = np.random.default_rng(random_state)
    reservoir = np.empty(0, dtype=np.uint16)
    priorities = np.empty(0, dtype=np.float64)
    for y0 in range(0, array.shape[0], tile_size):
        y1 = min(array.shape[0], y0 + tile_size)
        for x0 in range(0, array.shape[1], tile_size):
            x1 = min(array.shape[1], x0 + tile_size)
            block_mask = np.asarray(mask[y0:y1, x0:x1], dtype=bool)
            if not block_mask.any():
                continue
            block = to_analysis_uint16(array[y0:y1, x0:x1])
            values = np.asarray(block[block_mask], dtype=np.uint16)
            keys = rng.random(values.size)
            combined_values = np.concatenate((reservoir, values))
            combined_keys = np.concatenate((priorities, keys))
            if combined_values.size > max_samples:
                keep = np.argpartition(combined_keys, max_samples - 1)[:max_samples]
                reservoir = combined_values[keep]
                priorities = combined_keys[keep]
            else:
                reservoir = combined_values
                priorities = combined_keys
    if reservoir.size == 0:
        raise ValueError("valid retina ROI contains no pixels")
    return reservoir


def fit_normalization_from_sample(
    sample: np.ndarray,
    valid_pixel_count: int | None = None,
    clip_percentiles: tuple[float, float] = (0.1, 99.9),
    background_quantile: float = 50.0,
) -> NormalizationStats:
    values = to_analysis_uint16(np.asarray(sample))
    if values.size < 100:
        raise ValueError("normalization requires at least 100 valid pixels")
    transformed = np.log1p(values.astype(np.float64))
    clip_low, clip_high = (
        float(v) for v in np.percentile(transformed, clip_percentiles)
    )
    if clip_high <= clip_low:
        raise ValueError("normalization sample has insufficient intensity variation")
    clipped = np.clip(transformed, clip_low, clip_high)
    cutoff = float(np.percentile(clipped, background_quantile))
    background = clipped[clipped <= cutoff]
    location = float(np.median(background))
    mad = float(np.median(np.abs(background - location)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("background scale is degenerate")
    return NormalizationStats(
        clip_low=clip_low,
        clip_high=clip_high,
        background_location=location,
        background_scale=scale,
        valid_pixel_count=int(valid_pixel_count if valid_pixel_count is not None else values.size),
        fit_sample_count=int(values.size),
    )


def fit_normalization(
    image: np.ndarray,
    valid_mask: np.ndarray,
    max_samples: int = 500_000,
    random_state: int = 17,
    tile_size: int = 2048,
) -> NormalizationStats:
    mask = np.asarray(valid_mask)
    valid_count = int(np.count_nonzero(mask))
    sample = sample_valid_values(
        image,
        mask,
        max_samples=max_samples,
        random_state=random_state,
        tile_size=tile_size,
    )
    return fit_normalization_from_sample(sample, valid_pixel_count=valid_count)


def normalize_values(values: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    canonical = to_analysis_uint16(np.asarray(values))
    transformed = np.log1p(canonical.astype(np.float64))
    clipped = np.clip(transformed, stats.clip_low, stats.clip_high)
    return (clipped - stats.background_location) / stats.background_scale

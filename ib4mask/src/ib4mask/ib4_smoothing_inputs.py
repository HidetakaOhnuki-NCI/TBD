from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from typing import Mapping

import numpy as np

from .ib4_smoothing import posterior_from_gmm
from .normalize import NormalizationStats, normalize_values


_ROLES = ("background", "weak_ib4_positive", "strong_ib4_positive")


@dataclass(frozen=True)
class SavedIb4Gmm:
    input_name: str
    normalization: NormalizationStats
    components: dict[str, tuple[float, float, float]]

    @classmethod
    def from_csv_row(
        cls,
        row: Mapping[str, str],
        input_name: str | None = None,
    ) -> "SavedIb4Gmm":
        name = str(input_name if input_name is not None else row["input_name"])
        stats = NormalizationStats(
            clip_low=float(row["clip_low"]),
            clip_high=float(row["clip_high"]),
            background_location=float(row["background_location"]),
            background_scale=float(row["background_scale"]),
            valid_pixel_count=int(row["valid_pixel_count"]),
            fit_sample_count=int(row["fit_sample_count"]),
        )
        if not np.isfinite(stats.background_scale) or stats.background_scale <= 0:
            raise ValueError(f"saved GMM background scale must be positive: {name}")
        components = {
            "means": tuple(float(row[f"{role}_mean"]) for role in _ROLES),
            "variances": tuple(float(row[f"{role}_variance"]) for role in _ROLES),
            "weights": tuple(float(row[f"{role}_weight"]) for role in _ROLES),
        }
        return cls(name, stats, components)


def load_saved_ib4_gmms(path: Path | str) -> dict[str, SavedIb4Gmm]:
    saved: dict[str, SavedIb4Gmm] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            item = SavedIb4Gmm.from_csv_row(row)
            if item.input_name in saved:
                raise ValueError(f"duplicate saved GMM input_name: {item.input_name}")
            saved[item.input_name] = item
    if not saved:
        raise ValueError(f"saved per-Retina GMM table contains no rows: {path}")
    return saved


def write_ib4_positive_probability(
    values: np.ndarray,
    saved: SavedIb4Gmm,
    output: np.ndarray,
    tile_size: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    if values.shape != output.shape or np.dtype(output.dtype) != np.dtype(np.float32):
        raise ValueError("IB4 values and float32 probability output must share shape")
    if values.ndim != 2:
        raise ValueError("IB4 probability input must be 2D")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    rows = (values.shape[0] + tile_size - 1) // tile_size
    columns = (values.shape[1] + tile_size - 1) // tile_size
    total_tiles = rows * columns
    completed_tiles = 0
    for y0 in range(0, values.shape[0], tile_size):
        y1 = min(y0 + tile_size, values.shape[0])
        for x0 in range(0, values.shape[1], tile_size):
            x1 = min(x0 + tile_size, values.shape[1])
            normalized = normalize_values(values[y0:y1, x0:x1], saved.normalization)
            posterior = posterior_from_gmm(
                normalized,
                {"center": 0.0, "scale": 1.0},
                saved.components,
            )
            output[y0:y1, x0:x1] = posterior[..., 1] + posterior[..., 2]
            completed_tiles += 1
            if progress_callback:
                progress_callback(completed_tiles, total_tiles)
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    return output

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile

from .io import to_analysis_uint16


@dataclass(frozen=True)
class PreviewRecord:
    path: Path
    preview_width: int
    preview_height: int
    source_width: int
    source_height: int
    source_x_per_preview_pixel: float
    source_y_per_preview_pixel: float


def generate_preview(
    source: Path | str,
    destination: Path | str,
    max_dimension: int = 4096,
) -> PreviewRecord:
    if max_dimension < 64:
        raise ValueError("max_dimension must be at least 64")
    source = Path(source)
    destination = Path(destination)
    try:
        image = tifffile.memmap(source)
    except ValueError:
        image = tifffile.imread(source)
    is_color = image.ndim == 3 and image.shape[2] in (3, 4)
    if image.ndim != 2 and not is_color:
        raise ValueError(f"expected a 2D grayscale or RGB(A) TIFF, got shape {image.shape}")
    height, width = image.shape[:2]
    stride = max(1, int(math.ceil(max(height, width) / max_dimension)))
    sampled = np.asarray(image[::stride, ::stride])
    if is_color:
        display = sampled[..., :3]
        if display.dtype != np.uint8:
            display = np.clip(display, 0, 255).astype(np.uint8)
        mode = "RGB"
    else:
        sampled = to_analysis_uint16(sampled)
        finite = sampled[np.isfinite(sampled)]
        low, high = (float(v) for v in np.percentile(finite, (0.1, 99.9)))
        if high <= low:
            display = np.zeros(sampled.shape, dtype=np.uint8)
        else:
            display = np.clip((sampled.astype(np.float32) - low) / (high - low), 0, 1)
            display = np.round(display * 255).astype(np.uint8)
        mode = "L"
    target_scale = min(1.0, max_dimension / max(height, width))
    target_width = max(1, int(round(width * target_scale)))
    target_height = max(1, int(round(height * target_scale)))
    preview = Image.fromarray(display, mode=mode).resize(
        (target_width, target_height),
        resample=Image.Resampling.BILINEAR,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    preview.save(destination, format="PNG", optimize=True)
    return PreviewRecord(
        path=destination,
        preview_width=target_width,
        preview_height=target_height,
        source_width=width,
        source_height=height,
        source_x_per_preview_pixel=width / target_width,
        source_y_per_preview_pixel=height / target_height,
    )

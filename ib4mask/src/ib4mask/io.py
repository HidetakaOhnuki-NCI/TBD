from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import tifffile


@dataclass(frozen=True)
class OutputPaths:
    mask: Path
    overlay: Path
    artifact: Path
    gmm: Path


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    height: int
    width: int
    dtype: str
    pixel_size_um: float


def discover_ch02_files(input_dir: Path | str) -> list[Path]:
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(
        (p for p in root.iterdir() if p.is_file() and p.name.lower().endswith("ch02.tif")),
        key=lambda p: p.name.lower(),
    )


def output_paths(input_path: Path | str, output_dir: Path | str) -> OutputPaths:
    source = Path(input_path)
    root = Path(output_dir)
    stem = re.sub(r"_ch02$", "", source.stem, flags=re.IGNORECASE)
    if stem == source.stem:
        raise ValueError(f"input name does not end with _ch02: {source.name}")
    return OutputPaths(
        mask=root / f"{stem}_IB4_mask.tif",
        overlay=root / f"{stem}_QC_overlay.tif",
        artifact=root / f"{stem}_artifact_mask.tif",
        gmm=root / f"{stem}_GMM.json",
    )


def read_image_info(
    path: Path | str,
    fallback_pixel_size_um: float,
) -> ImageInfo:
    source = Path(path)
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        if len(series.shape) != 2:
            raise ValueError(f"expected a 2D grayscale TIFF, got shape {series.shape}")
        height, width = (int(v) for v in series.shape)
        dtype = str(series.dtype)

    return ImageInfo(
        path=source,
        height=height,
        width=width,
        dtype=dtype,
        pixel_size_um=float(fallback_pixel_size_um),
    )


def to_analysis_uint16(image: np.ndarray) -> np.ndarray:
    """Return the canonical analysis representation without changing the source."""
    array = np.asarray(image)
    if array.dtype == np.uint16:
        return array
    if array.dtype == np.uint8:
        converted = array.astype(np.uint16)
        converted *= np.uint16(257)
        return converted
    raise TypeError(f"analysis TIFF must be uint8 or uint16, got {array.dtype}")


def load_analysis_image(path: Path | str) -> np.ndarray:
    """Load one 2D TIFF and normalize its storage dtype to uint16."""
    source = Path(path)
    try:
        image = tifffile.memmap(source)
    except ValueError:
        image = tifffile.imread(source)
    if image.ndim != 2:
        raise ValueError(f"expected a 2D grayscale TIFF, got shape {image.shape}")
    return to_analysis_uint16(image)

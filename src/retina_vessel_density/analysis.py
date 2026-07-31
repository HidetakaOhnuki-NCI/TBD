"""Image-level vessel-density calculations."""

from __future__ import annotations

import numpy as np

from .annotation import Annotation


def alpha_composite_black(rgba: np.ndarray) -> np.ndarray:
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected an H x W x 4 uint8 RGBA array")
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return (rgba[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)


def otsu_threshold(channel: np.ndarray) -> int:
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError("Expected a two-dimensional uint8 channel")
    histogram = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    if total == 0:
        return 0
    probabilities = histogram / total
    omega = np.cumsum(probabilities)
    means = np.cumsum(probabilities * np.arange(256, dtype=np.float64))
    global_mean = means[-1]
    denominator = omega * (1.0 - omega)
    between = np.zeros(256, dtype=np.float64)
    valid = denominator > 0
    between[valid] = (global_mean * omega[valid] - means[valid]) ** 2 / denominator[valid]
    return int(np.argmax(between))


def annulus_masks(
    shape: tuple[int, int], annotation: Annotation, zones: int = 10
) -> list[np.ndarray]:
    if zones <= 0:
        raise ValueError("Zone count must be positive")
    height, width = shape
    annotation.validate(width, height)
    yy, xx = np.mgrid[0:height, 0:width]
    distance = np.sqrt((xx - annotation.center_x) ** 2 + (yy - annotation.center_y) ** 2)
    masks = []
    for zone in range(zones):
        inner = annotation.retina_r * zone / zones
        outer = annotation.retina_r * (zone + 1) / zones
        masks.append((distance >= inner) & (distance < outer))
    return masks


def calculate_density(
    red_count: int, blue_count: int, zone_count: int
) -> tuple[float, str]:
    if min(red_count, blue_count, zone_count) < 0:
        raise ValueError("Pixel counts cannot be negative")
    if blue_count > 0 and red_count <= blue_count:
        return red_count / blue_count * 100.0, "blue"
    if zone_count > 0:
        return red_count / zone_count * 100.0, "zone_total"
    return float("nan"), "na"


def analyze_array(
    rgba: np.ndarray, annotation: Annotation, group: str, zones: int = 10
) -> list[dict[str, object]]:
    if annotation.documentation_only:
        raise ValueError("Documentation-only images cannot be analyzed")
    rgb = alpha_composite_black(rgba)
    height, width = rgb.shape[:2]
    annotation.validate(width, height)
    red = rgb[:, :, 0]
    blue = rgb[:, :, 2]
    red_threshold = otsu_threshold(red)
    blue_threshold = otsu_threshold(blue)
    rows: list[dict[str, object]] = []
    for index, mask in enumerate(annulus_masks((height, width), annotation, zones)):
        zone_count = int(mask.sum())
        red_count = int((mask & (red > red_threshold)).sum())
        blue_count = int((mask & (blue > blue_threshold)).sum())
        density, denominator = calculate_density(red_count, blue_count, zone_count)
        area_mm2 = (
            zone_count / annotation.px_per_mm**2
            if annotation.px_per_mm is not None
            else float("nan")
        )
        rows.append(
            {
                "image": annotation.image,
                "group": group,
                "zone_index": index,
                "zone_label": f"{index * 10}-{(index + 1) * 10}%",
                "zone_pct_mid": index * 10 + 5,
                "zone_px_total": zone_count,
                "area_mm2": area_mm2,
                "red_count": red_count,
                "blue_count": blue_count,
                "vessel_density": density,
                "denom_type": denominator,
                "thr_red": red_threshold,
                "thr_blue": blue_threshold,
                "cx": annotation.center_x,
                "cy": annotation.center_y,
                "retina_r_px": annotation.retina_r,
                "px_per_mm": annotation.px_per_mm,
            }
        )
    return rows

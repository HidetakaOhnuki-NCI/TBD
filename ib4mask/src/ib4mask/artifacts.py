from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure

from .config import MaskConfig
from .gmm import BACKGROUND, DEBRIS_CANDIDATE
from .preview import PreviewData

NONE = np.uint8(0)
DEBRIS = np.uint8(1)
IRIS = np.uint8(2)
UNCERTAIN = np.uint8(3)


@dataclass(frozen=True)
class ArtifactResult:
    labels: np.ndarray
    vesselness: np.ndarray
    metrics: dict[str, float | int]


def _distance_to_array_edge(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    return np.minimum.reduce(
        [
            np.broadcast_to(yy + 1, shape),
            np.broadcast_to(height - yy, shape),
            np.broadcast_to(xx + 1, shape),
            np.broadcast_to(width - xx, shape),
        ]
    )


def resolve_debris_candidates(
    preview: PreviewData,
    gmm_classes: np.ndarray,
    tissue: np.ndarray,
    config: MaskConfig,
) -> ArtifactResult:
    if gmm_classes.shape != preview.image.shape or tissue.shape != preview.image.shape:
        raise ValueError("preview, GMM classes, and tissue mask must have equal shapes")
    positive = (gmm_classes != BACKGROUND) & tissue
    high = (gmm_classes == DEBRIS_CANDIDATE) & tissue
    labels = np.zeros(positive.shape, dtype=np.uint8)
    if not np.any(positive):
        return ArtifactResult(labels, np.zeros(positive.shape, np.float32), {})

    vesselness = filters.frangi(
        preview.display,
        sigmas=(1, 2, 3, 4),
        black_ridges=False,
    ).astype(np.float32)
    radius_px = ndi.distance_transform_edt(positive)
    thick_core = radius_px * preview.pixel_size_um >= config.debris_min_radius_um
    component_labels = measure.label(thick_core, connectivity=2)
    tissue_distance_px = ndi.distance_transform_edt(tissue)
    boundary_px = np.minimum(tissue_distance_px, _distance_to_array_edge(tissue.shape))
    boundary_um = boundary_px * preview.pixel_size_um

    coords = np.argwhere(tissue)
    center_yx = coords.mean(axis=0) if coords.size else np.array(high.shape) / 2
    optic_radius_um = min(
        config.optic_disc_protection_um,
        min(positive.shape) * preview.pixel_size_um * 0.08,
    )

    counts = {"debris_components": 0, "iris_components": 0, "uncertain_components": 0}
    tissue_pixels = max(1, int(np.count_nonzero(tissue)))
    expand_px = max(1, int(np.ceil(config.debris_min_radius_um / preview.pixel_size_um)))
    for region in measure.regionprops(component_labels):
        min_y, min_x, max_y, max_x = region.bbox
        y0 = max(0, min_y - expand_px)
        y1 = min(positive.shape[0], max_y + expand_px)
        x0 = max(0, min_x - expand_px)
        x1 = min(positive.shape[1], max_x + expand_px)
        region_slice = (slice(y0, y1), slice(x0, x1))
        core = component_labels[region_slice] == region.label
        component = ndi.binary_dilation(core, iterations=expand_px)
        component &= positive[region_slice]
        component_pixels = int(np.count_nonzero(component))
        area_um2 = float(component_pixels * preview.pixel_size_um**2)
        if area_um2 < config.debris_min_area_um2:
            continue
        max_radius_um = float(
            np.max(radius_px[region_slice][core]) * preview.pixel_size_um
        )

        cy, cx = region.centroid
        center_distance_um = float(
            np.hypot(cy - center_yx[0], cx - center_yx[1]) * preview.pixel_size_um
        )
        near_boundary_fraction = float(
            np.mean(boundary_um[region_slice][component] <= config.peripheral_band_um)
        )
        axis_ratio = float(
            region.axis_major_length / max(region.axis_minor_length, 1.0)
        )
        tubular = bool(region.eccentricity >= 0.95 and axis_ratio >= 4.0)

        output_region = labels[region_slice]
        if component_pixels / tissue_pixels > config.max_auto_artifact_fraction:
            output_region[component] = UNCERTAIN
            counts["uncertain_components"] += 1
        elif near_boundary_fraction >= 0.25:
            output_region[component] = IRIS
            counts["iris_components"] += 1
        elif center_distance_um <= optic_radius_um:
            output_region[component] = UNCERTAIN
            counts["uncertain_components"] += 1
        elif tubular:
            continue
        else:
            output_region[component] = DEBRIS
            counts["debris_components"] += 1

    metrics: dict[str, float | int] = {
        **counts,
        "debris_pixels": int(np.count_nonzero(labels == DEBRIS)),
        "iris_pixels": int(np.count_nonzero(labels == IRIS)),
        "uncertain_pixels": int(np.count_nonzero(labels == UNCERTAIN)),
        "high_class_pixels": int(np.count_nonzero(high)),
    }
    return ArtifactResult(labels=labels, vesselness=vesselness, metrics=metrics)

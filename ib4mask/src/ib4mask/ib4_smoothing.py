from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, skeletonize


@dataclass(frozen=True)
class Ib4SmoothingConfig:
    candidate_posterior_min: float = 0.50
    smoothing_band_um: float = 0.75
    microhole_max_um2: float = 0.50
    disconnected_speckle_max_um2: float = 1.0
    max_outward_displacement_um: float = 1.5
    max_area_gain_fraction: float = 0.50


@dataclass(frozen=True)
class TopologyMetrics:
    components_before: int
    components_after: int
    holes_before: int
    holes_after: int
    skeleton_length_before_um: float
    skeleton_length_after_um: float
    branch_points_before: int
    branch_points_after: int
    area_gain_um2: float
    area_gain_fraction: float
    max_outward_displacement_um: float


@dataclass(frozen=True)
class SmoothIb4Result:
    cytoplasm_mask: np.ndarray
    added_weak_support: np.ndarray
    removed_noise: np.ndarray
    metrics: TopologyMetrics
    qc_required: bool
    qc_reasons: tuple[str, ...]


def _normalise(values: np.ndarray, normalization: Mapping[str, float]) -> np.ndarray:
    center = float(normalization.get("center", normalization.get("median", 0.0)))
    scale = float(normalization.get("scale", normalization.get("mad", 1.0)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization scale must be positive")
    return (np.asarray(values, dtype=np.float64) - center) / scale


def posterior_from_gmm(
    values: np.ndarray,
    normalization: Mapping[str, float],
    components: Mapping[str, Sequence[float]],
) -> np.ndarray:
    """Return background/weak/strong posterior probabilities ordered by mean."""
    x = _normalise(values, normalization)[..., None]
    means = np.asarray(components["means"], dtype=np.float64)
    variances = np.asarray(components["variances"], dtype=np.float64)
    weights = np.asarray(components["weights"], dtype=np.float64)
    if means.shape != (3,) or variances.shape != (3,) or weights.shape != (3,):
        raise ValueError("exactly three GMM components are required")
    order = np.argsort(means)
    means, variances, weights = means[order], variances[order], weights[order]
    variances = np.maximum(variances, np.finfo(float).tiny)
    weights = np.maximum(weights, np.finfo(float).tiny)
    logp = (
        np.log(weights)
        - 0.5 * np.log(2.0 * np.pi * variances)
        - 0.5 * np.square(x - means) / variances
    )
    logp -= np.max(logp, axis=-1, keepdims=True)
    p = np.exp(logp)
    return p / np.sum(p, axis=-1, keepdims=True)


def _component_count(mask: np.ndarray) -> int:
    return int(ndi.label(mask, structure=np.ones((3, 3), bool))[1])


def _holes(mask: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, int]:
    background = roi & ~mask
    labels, count = ndi.label(background, structure=np.ones((3, 3), bool))
    if count == 0:
        return labels, 0
    border = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    hole_ids = np.setdiff1d(np.arange(1, count + 1), border, assume_unique=False)
    return np.where(np.isin(labels, hole_ids), labels, 0), int(hole_ids.size)


def _branch_points(skeleton: np.ndarray) -> int:
    neighbours = ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8))
    return int(np.count_nonzero(skeleton & (neighbours >= 4)))


def _topology(mask: np.ndarray, roi: np.ndarray, xy_um: float) -> tuple[int, int, float, int]:
    skel = skeletonize(mask)
    return (
        _component_count(mask),
        _holes(mask, roi)[1],
        float(np.count_nonzero(skel) * xy_um),
        _branch_points(skel),
    )


def smooth_ib4_plane(
    strong_mask: np.ndarray,
    posterior: np.ndarray,
    valid_roi: np.ndarray,
    xy_um: float,
    config: Ib4SmoothingConfig | None = None,
) -> SmoothIb4Result:
    config = config or Ib4SmoothingConfig()
    strong = np.asarray(strong_mask, dtype=bool)
    roi = np.asarray(valid_roi, dtype=bool)
    p = np.asarray(posterior)
    if strong.shape != roi.shape or p.shape not in {strong.shape, (*strong.shape, 3)}:
        raise ValueError("strong mask, ROI, and posterior dimensions do not match")
    if xy_um <= 0:
        raise ValueError("xy_um must be positive")
    strong &= roi

    positive_probability = p if p.ndim == 2 else p[..., 1] + p[..., 2]
    candidate = roi & (positive_probability >= config.candidate_posterior_min)
    # A weak-posterior component may be very large while still touching the
    # strong mask at only one pixel. Restrict reconstruction to the configured
    # physical distance before connected-component propagation.
    max_outward_pixels = max(
        0, int(np.floor(config.max_outward_displacement_um / xy_um + 1e-9))
    )
    if max_outward_pixels:
        within_outward_limit = ndi.binary_dilation(
            strong, structure=disk(max_outward_pixels)
        )
        candidate &= within_outward_limit
    else:
        candidate &= strong
    candidate |= strong
    labels, count = ndi.label(candidate, structure=np.ones((3, 3), bool))
    seed_ids = np.unique(labels[strong])
    seed_ids = seed_ids[seed_ids > 0]
    connected = np.isin(labels, seed_ids) if count else strong.copy()
    reconstructed = connected & roi
    added_weak = reconstructed & ~strong
    removed_noise = candidate & ~reconstructed

    # Smooth only within the reconstructed support. Closing connects subpixel-scale
    # boundary notches but cannot bridge into posterior-negative loop interiors.
    radius = max(0, int(round(config.smoothing_band_um / xy_um)))
    if radius:
        closed = ndi.binary_closing(reconstructed, structure=disk(radius))
        reconstructed |= closed & candidate

    hole_labels, _ = _holes(reconstructed, roi)
    max_hole_pixels = max(0, int(math.floor(config.microhole_max_um2 / (xy_um * xy_um))))
    if max_hole_pixels:
        ids, sizes = np.unique(hole_labels[hole_labels > 0], return_counts=True)
        fill_ids = ids[sizes <= max_hole_pixels]
        reconstructed |= np.isin(hole_labels, fill_ids)

    before = _topology(strong, roi, xy_um)
    after = _topology(reconstructed, roi, xy_um)
    added = reconstructed & ~strong
    if np.any(added) and strong.size <= 5_000_000:
        distance = ndi.distance_transform_edt(~strong) * xy_um
        max_displacement = float(np.max(distance[added]))
    elif np.any(added):
        permitted_pixels = max(1, int(np.ceil(config.max_outward_displacement_um / xy_um)))
        within_limit = ndi.binary_dilation(strong, iterations=permitted_pixels)
        max_displacement = (
            config.max_outward_displacement_um + xy_um
            if np.any(added & ~within_limit)
            else config.max_outward_displacement_um
        )
    else:
        max_displacement = 0.0
    before_area = float(np.count_nonzero(strong) * xy_um * xy_um)
    area_gain = float((np.count_nonzero(reconstructed) - np.count_nonzero(strong)) * xy_um * xy_um)
    area_gain_fraction = area_gain / before_area if before_area else (math.inf if area_gain else 0.0)
    metrics = TopologyMetrics(
        components_before=before[0],
        components_after=after[0],
        holes_before=before[1],
        holes_after=after[1],
        skeleton_length_before_um=before[2],
        skeleton_length_after_um=after[2],
        branch_points_before=before[3],
        branch_points_after=after[3],
        area_gain_um2=area_gain,
        area_gain_fraction=float(area_gain_fraction),
        max_outward_displacement_um=max_displacement,
    )
    reasons = []
    if max_displacement > config.max_outward_displacement_um:
        reasons.append("maximum outward displacement exceeded")
    if area_gain_fraction > config.max_area_gain_fraction:
        reasons.append("maximum area gain exceeded")
    if after[1] < before[1] - 1:
        reasons.append("multiple enclosed holes were removed")
    return SmoothIb4Result(
        cytoplasm_mask=reconstructed,
        added_weak_support=added_weak,
        removed_noise=removed_noise,
        metrics=metrics,
        qc_required=bool(reasons),
        qc_reasons=tuple(reasons),
    )

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import math
from typing import Any

import numpy as np
from skimage.transform import resize

from .foxo1_background import (
    RollingBallConfig,
    correct_foxo1_plane_cpu,
    minimum_pool_valid,
    rolling_ball_radius_px,
)
from .ib4_smoothing import (
    Ib4SmoothingConfig,
    SmoothIb4Result,
    TopologyMetrics,
    _topology as _topology_cpu,
)
from .ib4_smoothing_inputs import SavedIb4Gmm


class GpuUnavailable(RuntimeError):
    pass


class GpuEquivalenceError(RuntimeError):
    pass


def _dependencies_available() -> bool:
    return importlib.util.find_spec("cupy") is not None and importlib.util.find_spec("cucim") is not None


def _gpu_correct(
    image: np.ndarray,
    valid_roi: np.ndarray,
    xy_um: float,
    config: RollingBallConfig,
) -> np.ndarray:
    import cupy as cp
    from cucim.skimage.restoration import rolling_ball

    values = np.asarray(image)
    roi = np.asarray(valid_roi, dtype=bool)
    radius_px = rolling_ball_radius_px(config.radius_um, xy_um)
    factor = config.shrink_factor if radius_px > config.large_radius_threshold_px else 1
    small, _ = minimum_pool_valid(values, roi, factor)
    gpu_small = cp.asarray(small)
    gpu_background = rolling_ball(gpu_small, radius=radius_px / factor)
    background_small = cp.asnumpy(gpu_background).astype(np.float32, copy=False)
    if factor == 1:
        background = background_small
    else:
        background = resize(
            background_small,
            values.shape,
            order=1,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.float32, copy=False)
    gpu_values = cp.asarray(values, dtype=cp.float32)
    gpu_background_full = cp.asarray(background)
    gpu_roi = cp.asarray(roi)
    corrected = cp.maximum(gpu_values - gpu_background_full, 0)
    corrected = cp.where(gpu_roi, corrected, cp.float32(0))
    return cp.asnumpy(corrected).astype(np.float32, copy=False)


def correct_foxo1_plane_gpu(
    image: np.ndarray,
    valid_roi: np.ndarray,
    xy_um: float,
    config: RollingBallConfig | None = None,
) -> np.ndarray:
    if not _dependencies_available():
        raise GpuUnavailable("CuPy and cuCIM are required for the CUDA rolling-ball backend")
    try:
        return _gpu_correct(image, valid_roi, xy_um, config or RollingBallConfig())
    except GpuUnavailable:
        raise
    except Exception as exc:
        raise GpuUnavailable(f"GPU correction failed: {type(exc).__name__}: {exc}") from exc


def validate_gpu_backend(config: RollingBallConfig | None = None) -> dict[str, Any]:
    config = config or RollingBallConfig()
    y, x = np.mgrid[:64, :64]
    image = (10 + 0.2 * x + 0.1 * y).astype(np.float32)
    image[20:24, 20:24] += 80
    image[42:47, 39:44] += 120
    roi = np.ones_like(image, bool)
    cpu = correct_foxo1_plane_cpu(image, roi, 1.0, config)
    gpu = _gpu_correct(image, roi, 1.0, config)
    difference = float(np.max(np.abs(cpu - gpu)))
    threshold = float(np.percentile(cpu, 90))
    masks_equal = bool(np.array_equal(cpu >= threshold, gpu >= threshold))
    if not np.allclose(cpu, gpu, rtol=1e-5, atol=1e-4) or not masks_equal:
        raise GpuEquivalenceError(
            f"GPU rolling-ball result differs from CPU reference: max_abs={difference:.6g}; masks_equal={masks_equal}"
        )
    return {
        "equivalent": True,
        "max_absolute_difference": difference,
        "positive_masks_equal": masks_equal,
        "validated_at": datetime.now(timezone.utc).isoformat(),
    }


# ── Case 1 : IB4 GMM probability on GPU ──────────────────────────────────────


def _gmm_probability_on_gpu(
    gpu_ib4: Any,
    saved: SavedIb4Gmm,
) -> Any:
    """Compute weak+strong IB4 posterior entirely on GPU.

    Parameters
    ----------
    gpu_ib4:
        2-D CuPy array (uint8 or uint16) holding one IB4 z-plane.
    saved:
        Per-retina saved GMM parameters.

    Returns
    -------
    CuPy float32 array of shape (H, W) with weak+strong posterior probability.
    """
    import cupy as cp

    # to_analysis_uint16 on GPU
    if gpu_ib4.dtype == cp.uint8:
        canonical = gpu_ib4.astype(cp.uint16) * cp.uint16(257)
    elif gpu_ib4.dtype == cp.uint16:
        canonical = gpu_ib4
    else:
        raise TypeError(f"IB4 TIFF must be uint8 or uint16, got {gpu_ib4.dtype}")

    # normalize_values: log1p → clip → standardize
    normalized = cp.log1p(canonical.astype(cp.float64))
    normalized = cp.clip(normalized, saved.normalization.clip_low, saved.normalization.clip_high)
    normalized = (normalized - saved.normalization.background_location) / saved.normalization.background_scale

    # Sort GMM components by mean (length-3 vectors; done on CPU for clarity)
    means_np = np.asarray(list(saved.components["means"]), dtype=np.float64)
    vars_np = np.asarray(list(saved.components["variances"]), dtype=np.float64)
    wts_np = np.asarray(list(saved.components["weights"]), dtype=np.float64)
    order = np.argsort(means_np)
    means_gpu = cp.asarray(means_np[order])
    vars_gpu = cp.maximum(cp.asarray(vars_np[order]), np.finfo(float).tiny)
    wts_gpu = cp.maximum(cp.asarray(wts_np[order]), np.finfo(float).tiny)

    # Gaussian log-likelihood: [H, W, 3]
    x = normalized[..., cp.newaxis]
    logp = (
        cp.log(wts_gpu)
        - 0.5 * cp.log(2.0 * np.pi * vars_gpu)
        - 0.5 * (x - means_gpu) ** 2 / vars_gpu
    )
    logp -= logp.max(axis=-1, keepdims=True)
    p = cp.exp(logp)
    p = p / p.sum(axis=-1, keepdims=True)

    # weak = index 1, strong = index 2 (after sorting by mean)
    return (p[..., 1] + p[..., 2]).astype(cp.float32)


def write_ib4_positive_probability_gpu(
    values: np.ndarray,
    saved: SavedIb4Gmm,
    output: np.ndarray,
    tile_size: int,
    progress_callback: Any | None = None,
) -> np.ndarray:
    """GPU drop-in for :func:`write_ib4_positive_probability`.

    The *tile_size* parameter is accepted for interface compatibility but is
    not used – the whole plane is processed in a single GPU kernel launch.
    Reports a single progress event ``(1, 1)`` at completion (no per-tile
    events).

    Raises :exc:`GpuUnavailable` when CuPy/cuCIM are missing or when the GPU
    computation fails.
    """
    if not _dependencies_available():
        raise GpuUnavailable("CuPy and cuCIM are required for GPU GMM probability")
    if values.shape != output.shape or np.dtype(output.dtype) != np.dtype(np.float32):
        raise ValueError("IB4 values and float32 probability output must share shape")
    if values.ndim != 2:
        raise ValueError("IB4 probability input must be 2D")
    try:
        import cupy as cp

        gpu_ib4 = cp.asarray(values)
        output[:] = cp.asnumpy(_gmm_probability_on_gpu(gpu_ib4, saved))
    except GpuUnavailable:
        raise
    except Exception as exc:
        raise GpuUnavailable(f"GPU GMM probability failed: {type(exc).__name__}: {exc}") from exc
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    if progress_callback is not None:
        progress_callback(1, 1)
    return output


# ── Case 2 : IB4 morphological smoothing on GPU ───────────────────────────────


def _smooth_ib4_mask_on_gpu(
    gpu_strong: Any,
    gpu_probability: Any,
    gpu_roi: Any,
    xy_um: float,
    config: Ib4SmoothingConfig,
) -> tuple[Any, Any, Any]:
    """Compute the smoothed IB4 cytoplasm mask on GPU.

    All inputs must be 2-D CuPy arrays.  Returns
    ``(reconstructed, added_weak, removed_noise)`` as CuPy bool arrays.
    """
    import cupy as cp
    from cucim.skimage.measure import label as cu_label
    from cucim.skimage.morphology import binary_closing as cu_closing, disk as cu_disk

    strong = gpu_strong.astype(bool) & gpu_roi.astype(bool)
    roi = gpu_roi.astype(bool)
    p = gpu_probability.astype(cp.float32)
    positive_prob = p if p.ndim == 2 else p[..., 1] + p[..., 2]

    candidate = roi & (positive_prob >= cp.float32(config.candidate_posterior_min))
    candidate |= strong

    # 8-connected labelling (connectivity=2 in cuCIM)
    labels, count = cu_label(candidate, connectivity=2, return_num=True)

    if count > 0:
        seed_ids = cp.unique(labels[strong])
        seed_ids = seed_ids[seed_ids > 0]
        connected = cp.isin(labels, seed_ids) if seed_ids.size > 0 else strong.copy()
    else:
        connected = strong.copy()

    reconstructed = connected & roi

    # Morphological closing
    radius = max(0, int(round(config.smoothing_band_um / xy_um)))
    if radius:
        closed = cu_closing(reconstructed, cu_disk(radius))
        reconstructed |= cp.asarray(closed, dtype=bool) & candidate

    # Fill micro-holes
    max_hole_px = max(0, int(math.floor(config.microhole_max_um2 / (xy_um * xy_um))))
    if max_hole_px > 0:
        background = roi & ~reconstructed
        hole_labels, hole_count = cu_label(background, connectivity=2, return_num=True)
        if hole_count > 0:
            border = cp.unique(cp.concatenate([
                hole_labels[0, :], hole_labels[-1, :],
                hole_labels[:, 0], hole_labels[:, -1],
            ]))
            border_set = border[border > 0]
            counts = cp.bincount(hole_labels.ravel(), minlength=hole_count + 1)
            all_ids = cp.arange(1, hole_count + 1)
            fill_ids = all_ids[~cp.isin(all_ids, border_set) & (counts[all_ids] <= max_hole_px)]
            if fill_ids.size > 0:
                reconstructed |= cp.isin(hole_labels, fill_ids)

    added_weak = reconstructed & ~strong
    removed_noise = candidate & ~reconstructed
    return reconstructed, added_weak, removed_noise


def smooth_ib4_plane_gpu(
    strong_mask: np.ndarray,
    posterior: np.ndarray,
    valid_roi: np.ndarray,
    xy_um: float,
    config: Ib4SmoothingConfig | None = None,
) -> SmoothIb4Result:
    """GPU drop-in for :func:`~ib4mask.ib4_smoothing.smooth_ib4_plane`.

    Inputs may be NumPy or CuPy arrays.  The returned :class:`SmoothIb4Result`
    always holds NumPy arrays so the rest of the pipeline is unaffected.
    Topology metrics are finalised on CPU after transferring the compact bool
    masks back from the GPU.

    Raises :exc:`GpuUnavailable` when CuPy/cuCIM are missing or when the GPU
    computation fails.
    """
    if not _dependencies_available():
        raise GpuUnavailable("CuPy and cuCIM are required for GPU IB4 smoothing")
    config = config or Ib4SmoothingConfig()
    try:
        return _smooth_gpu(strong_mask, posterior, valid_roi, xy_um, config)
    except GpuUnavailable:
        raise
    except Exception as exc:
        raise GpuUnavailable(f"GPU IB4 smoothing failed: {type(exc).__name__}: {exc}") from exc


def _smooth_gpu(
    strong_mask: Any,
    posterior: Any,
    valid_roi: Any,
    xy_um: float,
    config: Ib4SmoothingConfig,
) -> SmoothIb4Result:
    import cupy as cp

    gpu_strong = cp.asarray(np.asarray(strong_mask), dtype=bool)
    gpu_roi = cp.asarray(np.asarray(valid_roi), dtype=bool)
    gpu_p = cp.asarray(np.asarray(posterior), dtype=cp.float32)

    reconstructed_gpu, added_weak_gpu, removed_noise_gpu = _smooth_ib4_mask_on_gpu(
        gpu_strong, gpu_p, gpu_roi, xy_um, config
    )

    # Transfer compact bool masks back to CPU for topology metrics
    strong_np = cp.asnumpy(gpu_strong & gpu_roi)
    reconstructed_np = cp.asnumpy(reconstructed_gpu)
    added_weak_np = cp.asnumpy(added_weak_gpu)
    removed_noise_np = cp.asnumpy(removed_noise_gpu)
    roi_np = cp.asnumpy(gpu_roi)

    # Topology metrics on CPU (skeletonisation is cheaper than GPU mask computation)
    before = _topology_cpu(strong_np, roi_np, xy_um)
    after = _topology_cpu(reconstructed_np, roi_np, xy_um)

    # Max-displacement calculation (replicates ib4_smoothing.smooth_ib4_plane)
    from scipy import ndimage as ndi

    added = reconstructed_np & ~strong_np
    if np.any(added) and strong_np.size <= 5_000_000:
        distance = ndi.distance_transform_edt(~strong_np) * xy_um
        max_displacement = float(np.max(distance[added]))
    elif np.any(added):
        permitted_px = max(1, int(np.ceil(config.max_outward_displacement_um / xy_um)))
        within_limit = ndi.binary_dilation(strong_np, iterations=permitted_px)
        max_displacement = (
            config.max_outward_displacement_um + xy_um
            if np.any(added & ~within_limit)
            else config.max_outward_displacement_um
        )
    else:
        max_displacement = 0.0

    before_area = float(np.count_nonzero(strong_np) * xy_um * xy_um)
    area_gain = float((np.count_nonzero(reconstructed_np) - np.count_nonzero(strong_np)) * xy_um * xy_um)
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
    reasons: list[str] = []
    if max_displacement > config.max_outward_displacement_um:
        reasons.append("maximum outward displacement exceeded")
    if area_gain_fraction > config.max_area_gain_fraction:
        reasons.append("maximum area gain exceeded")
    if after[1] < before[1] - 1:
        reasons.append("multiple enclosed holes were removed")

    return SmoothIb4Result(
        cytoplasm_mask=reconstructed_np,
        added_weak_support=added_weak_np,
        removed_noise=removed_noise_np,
        metrics=metrics,
        qc_required=bool(reasons),
        qc_reasons=tuple(reasons),
    )


# ── Case 3 : GPU union / maximum accumulators ─────────────────────────────────


def update_union_and_maximum_gpu(
    gpu_union: Any,
    gpu_maximum: Any,
    smooth_mask: np.ndarray,
    foxo1_plane: np.ndarray,
) -> None:
    """In-place GPU update of the 2-D IB4 union and FOXO1 maximum accumulators.

    *gpu_union* and *gpu_maximum* must be CuPy arrays (bool and uint16
    respectively).  *smooth_mask* and *foxo1_plane* may be NumPy or CuPy
    arrays; they are converted as needed.

    Raises :exc:`GpuUnavailable` when CuPy/cuCIM are missing.
    """
    if not _dependencies_available():
        raise GpuUnavailable("CuPy and cuCIM are required for GPU accumulator update")
    try:
        import cupy as cp
        from .io import to_analysis_uint16

        gpu_smooth = cp.asarray(np.asarray(smooth_mask, dtype=bool))
        foxo1_np = np.asarray(foxo1_plane)
        gpu_foxo1 = cp.asarray(to_analysis_uint16(foxo1_np))
        cp.logical_or(gpu_union, gpu_smooth, out=gpu_union)
        cp.maximum(gpu_maximum, gpu_foxo1, out=gpu_maximum)
    except GpuUnavailable:
        raise
    except Exception as exc:
        raise GpuUnavailable(f"GPU accumulator update failed: {type(exc).__name__}: {exc}") from exc

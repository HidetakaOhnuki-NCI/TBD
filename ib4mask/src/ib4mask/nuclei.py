from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .normalize import sample_valid_values
from .io import to_analysis_uint16
from .stack_manifest import PhysicalCalibration


@dataclass(frozen=True)
class NucleiConfig:
    random_state: int = 17
    fit_sample_cap: int = 200_000
    probability_sigma_um: float = 0.4
    seed_min_distance_um: float = 2.0
    min_nucleus_um2: float = 3.0
    adjacent_overlap_fraction: float = 0.15
    adjacent_centroid_distance_um: float = 4.0
    prediction_tile_size: int = 1024
    segmentation_tile_size: int = 2048
    segmentation_halo: int = 96
    link_tile_size: int = 1024


@dataclass(frozen=True)
class DapiGmmResult:
    means: tuple[float, float, float]
    variances: tuple[float, float, float]
    weights: tuple[float, float, float]
    background_to_middle_threshold: float
    posterior: np.ndarray | None
    positive_probability: np.ndarray
    support: np.ndarray
    converged: bool


@dataclass(frozen=True)
class LinkedNucleus:
    nucleus_id: int
    z_start: int
    z_end: int
    voxel_count: int
    centroid_z: float
    centroid_y: float
    centroid_x: float


@dataclass(frozen=True)
class LinkedNuclei:
    labels: np.ndarray
    objects: tuple[LinkedNucleus, ...]


def _decision_boundary(model: GaussianMixture, left: int, right: int, low: float, high: float) -> float:
    grid = np.linspace(low, high, 8193)
    posterior = model.predict_proba(grid[:, None])
    difference = posterior[:, left] - posterior[:, right]
    changes = np.flatnonzero(np.signbit(difference[:-1]) != np.signbit(difference[1:]))
    if changes.size:
        index = int(changes[np.argmin(np.abs(grid[changes] - (low + high) / 2))])
        return float((grid[index] + grid[index + 1]) / 2)
    return float((low + high) / 2)


def fit_dapi_gmm(
    image: np.ndarray,
    valid_roi: np.ndarray,
    config: NucleiConfig | None = None,
    probability_output: np.ndarray | None = None,
    support_output: np.ndarray | None = None,
) -> DapiGmmResult:
    config = config or NucleiConfig()
    array = np.asarray(image)
    roi = np.asarray(valid_roi, dtype=bool)
    if array.ndim != 2 or roi.shape != array.shape:
        raise ValueError("DAPI image and valid ROI must be matching 2D arrays")
    valid_count = int(np.count_nonzero(roi & np.isfinite(array)))
    if valid_count < 300:
        raise ValueError("DAPI GMM requires at least 300 variable ROI pixels")
    values = sample_valid_values(
        array,
        roi,
        max_samples=config.fit_sample_cap,
        random_state=config.random_state,
        tile_size=max(16, config.prediction_tile_size),
    ).astype(np.float64)
    if np.unique(values).size < 3:
        raise ValueError("DAPI GMM requires at least three distinct intensities")
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=5,
        max_iter=500,
        reg_covar=1e-6,
        random_state=config.random_state,
    ).fit(values[:, None])
    order = np.argsort(model.means_.reshape(-1))
    positive_probability = (
        probability_output
        if probability_output is not None
        else np.empty(array.shape, dtype=np.float32)
    )
    support = support_output if support_output is not None else np.empty(array.shape, dtype=bool)
    if positive_probability.shape != array.shape or support.shape != array.shape:
        raise ValueError("DAPI prediction outputs must match the image shape")
    tile_size = max(16, int(config.prediction_tile_size))
    for y0 in range(0, array.shape[0], tile_size):
        y1 = min(array.shape[0], y0 + tile_size)
        for x0 in range(0, array.shape[1], tile_size):
            x1 = min(array.shape[1], x0 + tile_size)
            block = to_analysis_uint16(np.asarray(array[y0:y1, x0:x1])).astype(np.float64)
            probabilities = model.predict_proba(block.reshape(-1, 1))[:, order]
            positive = (probabilities[:, 1] + probabilities[:, 2]).reshape(block.shape)
            block_roi = roi[y0:y1, x0:x1]
            positive_probability[y0:y1, x0:x1] = positive.astype(np.float32)
            support[y0:y1, x0:x1] = block_roi & (
                np.argmax(probabilities, axis=1).reshape(block.shape) >= 1
            )
    means = model.means_.reshape(-1)[order]
    variances = model.covariances_.reshape(-1)[order]
    threshold = _decision_boundary(model, int(order[0]), int(order[1]), means[0], means[1])
    return DapiGmmResult(
        means=tuple(float(v) for v in means),
        variances=tuple(float(v) for v in variances),
        weights=tuple(float(v) for v in model.weights_[order]),
        background_to_middle_threshold=threshold,
        posterior=None,
        positive_probability=positive_probability,
        support=support,
        converged=bool(model.converged_),
    )


def segment_nuclei_plane(
    probability: np.ndarray,
    support: np.ndarray,
    xy_um: float,
    config: NucleiConfig | None = None,
) -> np.ndarray:
    config = config or NucleiConfig()
    p = np.asarray(probability, dtype=np.float32)
    mask = np.asarray(support, dtype=bool)
    if p.ndim != 2 or mask.shape != p.shape or xy_um <= 0:
        raise ValueError("probability/support must be matching 2D arrays and xy_um positive")
    sigma = config.probability_sigma_um / xy_um
    smoothed = ndi.gaussian_filter(p, sigma=max(0.0, sigma))
    distance = ndi.distance_transform_edt(mask) * np.maximum(smoothed, 1e-6)
    min_distance = max(1, int(round(config.seed_min_distance_um / xy_um)))
    coords = peak_local_max(
        distance,
        labels=mask,
        min_distance=min_distance,
        exclude_border=False,
    )
    markers = np.zeros(mask.shape, np.int32)
    for marker_id, (row, col) in enumerate(coords, 1):
        markers[row, col] = marker_id
    if not np.any(markers) and np.any(mask):
        markers[tuple(np.unravel_index(np.argmax(distance), distance.shape))] = 1
    labels = watershed(-distance, markers, mask=mask).astype(np.int32)
    min_pixels = max(1, int(np.ceil(config.min_nucleus_um2 / (xy_um * xy_um))))
    counts = np.bincount(labels.ravel())
    remove = np.flatnonzero(counts < min_pixels)
    remove = remove[remove > 0]
    if remove.size:
        labels[np.isin(labels, remove)] = 0
    relabeled, _ = ndi.label(labels > 0, structure=np.ones((3, 3), bool))
    # Re-watershed connected remnants so touching nuclei retain their split ids.
    if np.max(labels) > np.max(relabeled):
        unique = np.unique(labels)
        mapping = {old: new for new, old in enumerate(unique[unique > 0], 1)}
        out = np.zeros_like(labels)
        for old, new in mapping.items():
            out[labels == old] = new
        return out
    return relabeled.astype(np.int32)


def segment_nuclei_plane_tiled(
    probability: np.ndarray,
    support: np.ndarray,
    xy_um: float,
    config: NucleiConfig,
    output: np.ndarray,
) -> np.ndarray:
    """Watershed large planes in haloed tiles and reconcile ids through overlap."""
    p = np.asarray(probability)
    mask = np.asarray(support)
    if p.shape != mask.shape or output.shape != p.shape:
        raise ValueError("tiled segmentation arrays must have matching shapes")
    output[...] = 0
    tile_size = max(32, int(config.segmentation_tile_size))
    halo = max(1, int(config.segmentation_halo))
    next_id = 1
    height, width = p.shape
    for y0 in range(0, height, tile_size):
        y1 = min(height, y0 + tile_size)
        for x0 in range(0, width, tile_size):
            x1 = min(width, x0 + tile_size)
            ey0, ey1 = max(0, y0 - halo), min(height, y1 + halo)
            ex0, ex1 = max(0, x0 - halo), min(width, x1 + halo)
            local = segment_nuclei_plane(
                np.asarray(p[ey0:ey1, ex0:ex1]),
                np.asarray(mask[ey0:ey1, ex0:ex1], dtype=bool),
                xy_um,
                config,
            )
            cy0, cy1 = y0 - ey0, y1 - ey0
            cx0, cx1 = x0 - ex0, x1 - ex0
            local_core = local[cy0:cy1, cx0:cx1]
            core_ids = np.unique(local_core)
            core_ids = core_ids[core_ids > 0]
            if core_ids.size == 0:
                continue
            existing = np.asarray(output[ey0:ey1, ex0:ex1])
            mapped_core = np.zeros(local_core.shape, np.int32)
            for local_id in core_ids:
                overlapping = existing[local == local_id]
                overlapping = overlapping[overlapping > 0]
                if overlapping.size:
                    global_id = int(np.bincount(overlapping).argmax())
                else:
                    global_id = next_id
                    next_id += 1
                mapped_core[local_core == local_id] = global_id
            output[y0:y1, x0:x1] = mapped_core
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    return output


class _UnionFind:
    def __init__(self, nodes: list[tuple[int, int]]):
        self.parent = {node: node for node in nodes}

    def find(self, node: tuple[int, int]) -> tuple[int, int]:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            node, self.parent[node] = self.parent[node], root
        return root

    def union(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def link_nuclei_stack(
    labels_by_z: list[np.ndarray] | tuple[np.ndarray, ...],
    calibration: PhysicalCalibration,
    config: NucleiConfig | None = None,
    output: np.ndarray | None = None,
) -> LinkedNuclei:
    config = config or NucleiConfig()
    if not labels_by_z:
        raise ValueError("at least one nuclear label plane is required")
    planes = [np.asarray(v, dtype=np.int32) for v in labels_by_z]
    if any(v.shape != planes[0].shape for v in planes):
        raise ValueError("all nuclear label planes must have matching dimensions")
    tile_size = max(32, int(config.link_tile_size))
    stats = []
    nodes = []
    for z, plane in enumerate(planes):
        maximum = int(np.max(plane))
        counts = np.zeros(maximum + 1, np.int64)
        sum_y = np.zeros(maximum + 1, np.float64)
        sum_x = np.zeros(maximum + 1, np.float64)
        for y0 in range(0, plane.shape[0], tile_size):
            y1 = min(plane.shape[0], y0 + tile_size)
            for x0 in range(0, plane.shape[1], tile_size):
                x1 = min(plane.shape[1], x0 + tile_size)
                block = np.asarray(plane[y0:y1, x0:x1], dtype=np.int32)
                flat = block.ravel()
                counts += np.bincount(flat, minlength=maximum + 1)
                yy = np.broadcast_to(np.arange(y0, y1)[:, None], block.shape).ravel()
                xx = np.broadcast_to(np.arange(x0, x1)[None, :], block.shape).ravel()
                sum_y += np.bincount(flat, weights=yy, minlength=maximum + 1)
                sum_x += np.bincount(flat, weights=xx, minlength=maximum + 1)
        present = np.flatnonzero(counts[1:] > 0) + 1
        nodes.extend((z, int(label)) for label in present)
        stats.append((counts, sum_y, sum_x, present))
    union = _UnionFind(nodes)
    for z in range(len(planes) - 1):
        right_base = int(np.max(planes[z + 1])) + 1
        overlaps: dict[int, int] = {}
        for y0 in range(0, planes[z].shape[0], tile_size):
            y1 = min(planes[z].shape[0], y0 + tile_size)
            for x0 in range(0, planes[z].shape[1], tile_size):
                x1 = min(planes[z].shape[1], x0 + tile_size)
                left = np.asarray(planes[z][y0:y1, x0:x1], dtype=np.int64).ravel()
                right = np.asarray(planes[z + 1][y0:y1, x0:x1], dtype=np.int64).ravel()
                valid = (left > 0) & (right > 0)
                if not np.any(valid):
                    continue
                encoded, overlap_counts = np.unique(left[valid] * right_base + right[valid], return_counts=True)
                for key, count in zip(encoded, overlap_counts, strict=True):
                    overlaps[int(key)] = overlaps.get(int(key), 0) + int(count)
        left_counts, left_y, left_x, left_ids = stats[z]
        right_counts, right_y, right_x, right_ids = stats[z + 1]
        for key, overlap in overlaps.items():
            left_id, right_id = divmod(key, right_base)
            fraction = overlap / min(left_counts[left_id], right_counts[right_id])
            if fraction >= config.adjacent_overlap_fraction:
                union.union((z, int(left_id)), (z + 1, int(right_id)))

        if left_ids.size and right_ids.size:
            left_centroids = np.column_stack((left_y[left_ids] / left_counts[left_ids], left_x[left_ids] / left_counts[left_ids]))
            right_centroids = np.column_stack((right_y[right_ids] / right_counts[right_ids], right_x[right_ids] / right_counts[right_ids]))
            left_tree, right_tree = cKDTree(left_centroids), cKDTree(right_centroids)
            left_distance, left_nearest = right_tree.query(left_centroids, k=1)
            _, right_nearest = left_tree.query(right_centroids, k=1)
            limit_pixels = config.adjacent_centroid_distance_um / calibration.xy_um
            for left_index, (distance, right_index) in enumerate(zip(left_distance, left_nearest, strict=True)):
                if distance <= limit_pixels and right_nearest[int(right_index)] == left_index:
                    union.union(
                        (z, int(left_ids[left_index])),
                        (z + 1, int(right_ids[int(right_index)])),
                    )
    roots = sorted({union.find(node) for node in nodes})
    root_to_id = {root: index for index, root in enumerate(roots, 1)}
    if output is None:
        output = np.zeros((len(planes), *planes[0].shape), np.int32)
    elif output.shape != (len(planes), *planes[0].shape):
        raise ValueError("linked output must match z/y/x label dimensions")
    else:
        output[...] = 0
    aggregates = {
        nucleus_id: {"count": 0, "sum_z": 0.0, "sum_y": 0.0, "sum_x": 0.0, "z_start": len(planes), "z_end": -1}
        for nucleus_id in range(1, len(roots) + 1)
    }
    for z, plane in enumerate(planes):
        counts, sum_y, sum_x, present = stats[z]
        lookup = np.zeros(int(np.max(plane)) + 1, np.int32)
        for label in present:
            nucleus_id = root_to_id[union.find((z, int(label)))]
            lookup[int(label)] = nucleus_id
            aggregate = aggregates[nucleus_id]
            count = int(counts[label])
            aggregate["count"] += count
            aggregate["sum_z"] += z * count
            aggregate["sum_y"] += float(sum_y[label])
            aggregate["sum_x"] += float(sum_x[label])
            aggregate["z_start"] = min(aggregate["z_start"], z)
            aggregate["z_end"] = max(aggregate["z_end"], z)
        for y0 in range(0, plane.shape[0], tile_size):
            y1 = min(plane.shape[0], y0 + tile_size)
            for x0 in range(0, plane.shape[1], tile_size):
                x1 = min(plane.shape[1], x0 + tile_size)
                output[z, y0:y1, x0:x1] = lookup[np.asarray(plane[y0:y1, x0:x1], dtype=np.int32)]
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    objects = tuple(
        LinkedNucleus(
            nucleus_id=nucleus_id,
            z_start=int(values["z_start"]),
            z_end=int(values["z_end"]),
            voxel_count=int(values["count"]),
            centroid_z=float(values["sum_z"] / values["count"]),
            centroid_y=float(values["sum_y"] / values["count"]),
            centroid_x=float(values["sum_x"] / values["count"]),
        )
        for nucleus_id, values in aggregates.items()
    )
    return LinkedNuclei(labels=output, objects=objects)

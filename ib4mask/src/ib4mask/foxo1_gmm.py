from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from sklearn.mixture import GaussianMixture

from .stack_manifest import PhysicalCalibration


@dataclass(frozen=True)
class Foxo1GmmResult:
    retina_id: str
    model: GaussianMixture
    ordered_components: tuple[int, int, int]
    log_means: tuple[float, float, float]
    log_variances: tuple[float, float, float]
    weights: tuple[float, float, float]
    log_threshold: float
    linear_threshold: float
    fit_sample_count: int
    bic: float
    converged: bool
    n_iter: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("model")
        return payload


@dataclass(frozen=True)
class Foxo1PositiveMetrics:
    ib4_union_pixel_count: int
    ib4_union_area_um2: float
    foxo1_threshold: float
    foxo1_positive_pixel_count: int
    foxo1_positive_area_um2: float
    foxo1_positive_ib4_fraction: float
    foxo1_positive_integrated_intensity: float
    foxo1_positive_mean_intensity: float
    foxo1_positive_median_intensity: float
    foxo1_positive_maximum_intensity: float


@dataclass(frozen=True)
class Foxo1HistogramArtifacts:
    png_path: Path
    csv_path: Path
    json_path: Path


def _stable_seed(name: str, random_state: int) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "little") + random_state) % (2**32)


def _middle_strong_boundary(model: GaussianMixture, middle: int, strong: int) -> float:
    means = model.means_.reshape(-1)
    low, high = float(means[middle]), float(means[strong])
    grid = np.linspace(low, high, 16_385)
    labels = model.predict(grid.reshape(-1, 1))
    transitions = np.flatnonzero((labels[:-1] == middle) & (labels[1:] == strong))
    if transitions.size == 0:
        raise ValueError("FOXO1 GMM has no middle-to-strong density intersection")
    left = float(grid[int(transitions[-1])])
    right = float(grid[int(transitions[-1]) + 1])
    for _ in range(60):
        midpoint = (left + right) / 2
        if int(model.predict(np.array([[midpoint]]))[0]) == strong:
            right = midpoint
        else:
            left = midpoint
    return (left + right) / 2


def fit_foxo1_gmm(
    values: np.ndarray,
    retina_id: str,
    sample_cap: int = 200_000,
    random_state: int = 17,
) -> Foxo1GmmResult:
    linear = np.asarray(values, dtype=np.float64).reshape(-1)
    linear = linear[np.isfinite(linear) & (linear >= 0)]
    if sample_cap < 3 or linear.size < 3:
        raise ValueError(f"FOXO1 GMM requires at least three valid pixels for {retina_id}")
    transformed = np.log1p(linear)
    if transformed.size > sample_cap:
        rng = np.random.default_rng(_stable_seed(retina_id, random_state))
        transformed = transformed[rng.choice(transformed.size, sample_cap, replace=False)]
    sample = transformed.reshape(-1, 1)
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=5,
        max_iter=500,
        reg_covar=1e-6,
        random_state=random_state,
    ).fit(sample)
    if not model.converged_:
        raise ValueError(f"FOXO1 GMM did not converge for {retina_id}")
    order = tuple(int(value) for value in np.argsort(model.means_.reshape(-1)))
    means = tuple(float(model.means_.reshape(-1)[component]) for component in order)
    variances = tuple(float(model.covariances_.reshape(-1)[component]) for component in order)
    weights = tuple(float(model.weights_[component]) for component in order)
    threshold = _middle_strong_boundary(model, order[1], order[2])
    return Foxo1GmmResult(
        retina_id,
        model,
        order,
        means,
        variances,
        weights,
        threshold,
        float(np.expm1(threshold)),
        int(sample.shape[0]),
        float(model.bic(sample)),
        bool(model.converged_),
        int(model.n_iter_),
    )


def quantify_with_threshold(
    image: np.ndarray,
    territory: np.ndarray,
    xy_um: float,
    threshold: float,
) -> tuple[Foxo1PositiveMetrics, np.ndarray]:
    values = np.asarray(image, dtype=np.float32)
    mask = np.asarray(territory, dtype=bool)
    if values.ndim != 2 or values.shape != mask.shape:
        raise ValueError("FOXO1 MIP and IB4 territory must share one 2D shape")
    if xy_um <= 0 or threshold < 0 or not np.isfinite(threshold):
        raise ValueError("XY calibration and FOXO1 threshold must be valid")
    territory_count = int(np.count_nonzero(mask))
    if territory_count == 0:
        raise ValueError("2D IB4 union is empty")
    positive_mask = mask & (values >= threshold)
    positive = values[positive_mask].astype(np.float64)
    positive_count = int(positive.size)
    pixel_area = float(xy_um**2)
    metrics = Foxo1PositiveMetrics(
        territory_count,
        territory_count * pixel_area,
        float(threshold),
        positive_count,
        positive_count * pixel_area,
        positive_count / territory_count,
        float(np.sum(positive)) if positive_count else 0.0,
        float(np.mean(positive)) if positive_count else 0.0,
        float(np.median(positive)) if positive_count else 0.0,
        float(np.max(positive)) if positive_count else 0.0,
    )
    return metrics, positive_mask


def quantify_foxo1_positive(
    image: np.ndarray,
    territory: np.ndarray,
    calibration: PhysicalCalibration,
    fitted: Foxo1GmmResult,
) -> tuple[Foxo1PositiveMetrics, np.ndarray]:
    return quantify_with_threshold(image, territory, calibration.xy_um, fitted.linear_threshold)


def _component_curves(fitted: Foxo1GmmResult, centers: np.ndarray, width: float) -> list[np.ndarray]:
    curves = []
    for mean, variance, weight in zip(fitted.log_means, fitted.log_variances, fitted.weights, strict=True):
        density = weight * np.exp(-0.5 * (centers - mean) ** 2 / variance) / np.sqrt(2 * np.pi * variance)
        curves.append(density * width)
    return curves


def _render_histogram(path: Path, edges: np.ndarray, relative: np.ndarray, curves: list[np.ndarray], fitted: Foxo1GmmResult) -> None:
    width, height = 1400, 700
    image = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(image)
    draw.text((30, 18), f"{fitted.retina_id} | Rolling-ball normalized FOXO1 | per-Retina 3-component GMM", fill=(20, 24, 30))
    maximum = max(float(relative.max()), *(float(curve.max()) for curve in curves), 1e-12)
    log_centers = (edges[:-1] + edges[1:]) / 2
    linear_centers = np.expm1(log_centers)
    colors = [(65, 105, 225), (20, 165, 80), (240, 135, 25)]

    def panel(
        bounds: tuple[int, int, int, int],
        x_values: np.ndarray,
        threshold: float,
        label: str,
        include_components: bool,
    ) -> None:
        left, top, right, bottom = bounds
        draw.line((left, top, left, bottom), fill=(20, 20, 20), width=2)
        draw.line((left, bottom, right, bottom), fill=(20, 20, 20), width=2)
        x_low, x_high = float(x_values[0]), float(x_values[-1])
        span = max(x_high - x_low, 1e-12)
        series = [(relative, (120, 120, 130))]
        if include_components:
            series.extend(zip(curves, colors, strict=True))
        for curve, color in series:
            points = [
                (left + int((x - x_low) / span * (right - left)), bottom - int(y / maximum * (bottom - top)))
                for x, y in zip(x_values, curve, strict=True)
            ]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
        threshold_x = left + int((threshold - x_low) / span * (right - left))
        for y in range(top, bottom, 18):
            draw.line((threshold_x, y, threshold_x, min(y + 9, bottom)), fill=(0, 0, 0), width=3)
        draw.text((left, bottom + 20), label, fill=(30, 30, 35))

    panel((70, 65, 675, 600), linear_centers, fitted.linear_threshold, "Rolling-ball normalized FOXO1 intensity (linear)", False)
    panel((750, 65, 1360, 600), log_centers, fitted.log_threshold, "log1p intensity with 3-component GMM", True)
    draw.text((70, 655), f"FOXO1+ threshold (linear) = {fitted.linear_threshold:.6g}", fill=(20, 20, 20))
    image.save(path, format="PNG", optimize=True)


def write_foxo1_histogram_artifacts(
    values: np.ndarray,
    fitted: Foxo1GmmResult,
    output_dir: Path | str,
    retina_id: str,
    bins: int = 256,
) -> Foxo1HistogramArtifacts:
    linear = np.asarray(values, dtype=np.float64).reshape(-1)
    linear = linear[np.isfinite(linear) & (linear >= 0)]
    if bins < 3 or linear.size < 3:
        raise ValueError("FOXO1 histogram requires at least three bins and values")
    transformed = np.log1p(linear)
    low, high = float(transformed.min()), float(transformed.max())
    if high <= low:
        raise ValueError("FOXO1 histogram requires intensity variation")
    edges = np.linspace(low, high, bins + 1)
    counts, _ = np.histogram(transformed, bins=edges)
    relative = counts.astype(np.float64) / linear.size
    centers = (edges[:-1] + edges[1:]) / 2
    curves = _component_curves(fitted, centers, float(edges[1] - edges[0]))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    base = root / f"{retina_id}_FOXO1_GMM_histogram"
    png_path, csv_path, json_path = base.with_suffix(".png"), base.with_suffix(".csv"), base.with_suffix(".json")
    _render_histogram(png_path, edges, relative, curves, fitted)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["bin", "log_left", "log_right", "linear_left", "linear_right", "count", "relative_frequency", "gmm_low", "gmm_middle", "gmm_strong", "linear_threshold"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(bins):
            writer.writerow({
                "bin": index,
                "log_left": edges[index],
                "log_right": edges[index + 1],
                "linear_left": np.expm1(edges[index]),
                "linear_right": np.expm1(edges[index + 1]),
                "count": int(counts[index]),
                "relative_frequency": relative[index],
                "gmm_low": curves[0][index],
                "gmm_middle": curves[1][index],
                "gmm_strong": curves[2][index],
                "linear_threshold": fitted.linear_threshold,
            })
    payload = {
        "schema_version": 1,
        "retina_id": retina_id,
        "linear_threshold": fitted.linear_threshold,
        "log_threshold": fitted.log_threshold,
        "plot_panels": ["linear_intensity", "log1p_gmm"],
        "gmm": fitted.to_dict(),
        "bins": [
            {
                "log_left": float(edges[index]),
                "log_right": float(edges[index + 1]),
                "linear_left": float(np.expm1(edges[index])),
                "linear_right": float(np.expm1(edges[index + 1])),
                "count": int(counts[index]),
                "relative_frequency": float(relative[index]),
                "component_curves": [float(curve[index]) for curve in curves],
            }
            for index in range(bins)
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return Foxo1HistogramArtifacts(png_path, csv_path, json_path)

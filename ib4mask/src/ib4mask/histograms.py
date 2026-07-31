from __future__ import annotations

import colorsys
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from .annotations import annotation_paths
from .config import MaskConfig
from .gmm import PerImageGmmModel, middle_to_strong_threshold
from .io import to_analysis_uint16
from .normalize import NormalizationStats, normalize_values
from .project import AnnotationProject


@dataclass(frozen=True)
class HistogramArtifacts:
    input_name: str
    png_path: Path
    csv_path: Path
    json_path: Path
    threshold: float
    valid_pixel_count: int


def _close(array: np.ndarray) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _colors(count: int) -> list[tuple[int, int, int]]:
    return [
        tuple(int(channel * 255) for channel in colorsys.hsv_to_rgb(index / max(count, 1), 0.72, 0.95))
        for index in range(count)
    ]


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    x_label: str,
    edges: np.ndarray,
    curves: list[np.ndarray],
    colors: list[tuple[int, int, int]],
    overlay_curves: list[np.ndarray] | None = None,
    overlay_colors: list[tuple[int, int, int]] | None = None,
    threshold: float | None = None,
) -> None:
    left, top, right, bottom = box
    plot_left, plot_top = left + 75, top + 42
    plot_right, plot_bottom = right - 22, bottom - 66
    draw.rectangle((left, top, right, bottom), fill=(249, 250, 252), outline=(190, 196, 205))
    draw.text((left + 12, top + 10), title, fill=(22, 27, 34))
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(45, 50, 58), width=2)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(45, 50, 58), width=2)
    all_curves = curves + (overlay_curves or [])
    maximum = max((float(curve.max()) for curve in all_curves), default=1.0)
    maximum = max(maximum, 1e-12)
    for fraction in np.linspace(0, 1, 5):
        y = plot_bottom - int(fraction * (plot_bottom - plot_top))
        draw.text((left + 8, y - 7), f"{maximum * fraction:.3g}", fill=(70, 76, 86))
    centers = (edges[:-1] + edges[1:]) / 2
    span = max(float(edges[-1] - edges[0]), 1e-12)
    for curve, color in zip(curves, colors, strict=True):
        points = [
            (
                plot_left + int((float(x) - float(edges[0])) / span * (plot_right - plot_left)),
                plot_bottom - int(float(y) / maximum * (plot_bottom - plot_top)),
            )
            for x, y in zip(centers, curve, strict=True)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
    for curve, color in zip(overlay_curves or [], overlay_colors or [], strict=True):
        points = [
            (
                plot_left + int((float(x) - float(edges[0])) / span * (plot_right - plot_left)),
                plot_bottom - int(float(y) / maximum * (plot_bottom - plot_top)),
            )
            for x, y in zip(centers, curve, strict=True)
        ]
        draw.line(points, fill=color, width=4)
    if threshold is not None and edges[0] <= threshold <= edges[-1]:
        threshold_x = plot_left + int((threshold - float(edges[0])) / span * (plot_right - plot_left))
        dash = 9
        for y in range(plot_top, plot_bottom, dash * 2):
            draw.line((threshold_x, y, threshold_x, min(y + dash, plot_bottom)), fill=(20, 20, 20), width=3)
    for fraction in np.linspace(0, 1, 5):
        x = plot_left + int(fraction * (plot_right - plot_left))
        value = float(edges[0] + fraction * (edges[-1] - edges[0]))
        draw.line((x, plot_bottom, x, plot_bottom + 5), fill=(45, 50, 58))
        draw.text((x - 25, plot_bottom + 9), f"{value:.4g}", fill=(70, 76, 86))
    draw.text(((plot_left + plot_right) // 2 - 55, bottom - 24), x_label, fill=(35, 40, 48))
    draw.text((left + 8, top + 24), "Relative frequency", fill=(35, 40, 48))


def _render(
    path: Path,
    names: list[str],
    raw_edges: np.ndarray,
    normalized_edges: np.ndarray,
    raw_curves: list[np.ndarray],
    normalized_curves: list[np.ndarray],
    component_curves: list[np.ndarray],
    component_labels: list[str],
    threshold: float,
) -> None:
    width = 1700
    legend_entries = len(names) + len(component_labels) + 1
    legend_rows = max(1, (legend_entries + 3) // 4)
    height = 720 + legend_rows * 24
    image = Image.new("RGB", (width, height), (232, 235, 240))
    draw = ImageDraw.Draw(image)
    colors = _colors(len(names))
    component_colors = [(35, 95, 190), (20, 155, 75), (235, 135, 25)]
    _draw_panel(draw, (18, 18, 840, 680), "Raw IB4 intensity", "Canonical uint16 intensity", raw_edges, raw_curves, colors)
    _draw_panel(
        draw,
        (860, 18, 1682, 680),
        "Normalized IB4 intensity",
        "Normalized intensity",
        normalized_edges,
        normalized_curves,
        colors,
        overlay_curves=component_curves,
        overlay_colors=component_colors,
        threshold=threshold,
    )
    entries = list(zip(names, colors, strict=True)) + list(zip(component_labels, component_colors, strict=True)) + [("IB4+ threshold", (20, 20, 20))]
    for index, (name, color) in enumerate(entries):
        column, row = index % 4, index // 4
        x, y = 25 + column * 420, 700 + row * 24
        if name == "IB4+ threshold":
            for start in range(x, x + 25, 8):
                draw.line((start, y + 7, min(start + 4, x + 24), y + 7), fill=color, width=3)
        else:
            draw.line((x, y + 7, x + 24, y + 7), fill=color, width=4)
        label = name if len(name) <= 52 else name[:49] + "..."
        draw.text((x + 31, y), label, fill=(25, 30, 38))
    image.save(path, format="PNG", optimize=True)


def _gmm_plot_data(
    fitted: PerImageGmmModel,
    edges: np.ndarray,
) -> tuple[list[np.ndarray], list[dict[str, object]], float]:
    centers = (edges[:-1] + edges[1:]) / 2
    bin_width = float(edges[1] - edges[0])
    means = fitted.model.means_.reshape(-1)
    variances = fitted.model.covariances_.reshape(-1)
    curves: list[np.ndarray] = []
    components: list[dict[str, object]] = []
    for rank, component in enumerate(fitted.ordered_components):
        mean = float(means[component])
        variance = float(variances[component])
        weight = float(fitted.model.weights_[component])
        density = weight * np.exp(-0.5 * (centers - mean) ** 2 / variance) / np.sqrt(2 * np.pi * variance)
        curve = density * bin_width
        if component == fitted.background_component:
            role = "background"
            label = "GMM background"
        elif rank == len(fitted.ordered_components) - 2:
            role = "weak_ib4_positive"
            label = "GMM weak IB4+"
        else:
            role = "strong_ib4_positive"
            label = "GMM strong IB4+"
        curves.append(curve)
        components.append(
            {
                "component": int(component),
                "role": role,
                "mean": mean,
                "variance": variance,
                "weight": weight,
                "relative_frequency_curve": curve.tolist(),
            }
        )
    threshold = middle_to_strong_threshold(fitted, float(edges[0]), float(edges[-1]))
    return curves, components, threshold


def write_per_image_histograms(
    project: AnnotationProject,
    stats_by_name: Mapping[str, NormalizationStats],
    models_by_name: Mapping[str, PerImageGmmModel],
    config: MaskConfig,
    bins: int = 256,
) -> list[HistogramArtifacts]:
    selected = [item for item in project.images if item.selected]
    if not selected:
        raise ValueError("intensity histograms require at least one selected image")
    project_dir = Path(project.project_dir)
    output_dir = project_dir / "results" / "histograms"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[HistogramArtifacts] = []
    for item in selected:
        raw_edges = np.linspace(0.0, 65536.0, bins + 1)
        stats = stats_by_name[item.name]
        normalized_low = (stats.clip_low - stats.background_location) / stats.background_scale
        normalized_high = (stats.clip_high - stats.background_location) / stats.background_scale
        if normalized_high <= normalized_low:
            normalized_high = normalized_low + 1.0
        normalized_edges = np.linspace(normalized_low, normalized_high, bins + 1)
        source = tifffile.memmap(item.path)
        valid_path = annotation_paths(item.name, project_dir / "annotations").valid_roi
        valid = tifffile.memmap(valid_path)
        raw_counts = np.zeros(bins, dtype=np.int64)
        normalized_counts = np.zeros(bins, dtype=np.int64)
        try:
            for y0 in range(0, item.height, config.tile_size):
                y1 = min(item.height, y0 + config.tile_size)
                for x0 in range(0, item.width, config.tile_size):
                    x1 = min(item.width, x0 + config.tile_size)
                    valid_block = np.asarray(valid[y0:y1, x0:x1] != 0)
                    if not valid_block.any():
                        continue
                    raw_block = to_analysis_uint16(np.asarray(source[y0:y1, x0:x1]))
                    raw_values = raw_block[valid_block]
                    normalized_values = normalize_values(raw_block, stats)[valid_block]
                    raw_counts += np.histogram(raw_values, bins=raw_edges)[0]
                    normalized_counts += np.histogram(normalized_values, bins=normalized_edges)[0]
        finally:
            _close(source)
            _close(valid)
        valid_count = int(raw_counts.sum())
        if valid_count == 0:
            raise ValueError(f"intensity histogram has an empty valid ROI: {item.name}")
        raw_curve = raw_counts.astype(np.float64) / valid_count
        normalized_curve = normalized_counts.astype(np.float64) / valid_count
        stem = item.name[:-9] if item.name.lower().endswith("_ch02.tif") else Path(item.name).stem
        base = output_dir / f"{stem}_IB4_intensity_histogram"
        png_path = base.with_suffix(".png")
        csv_path = base.with_suffix(".csv")
        json_path = base.with_suffix(".json")
        fitted = models_by_name[item.name]
        component_curves, component_metadata, threshold = _gmm_plot_data(fitted, normalized_edges)
        component_labels = [
            "GMM background",
            "GMM weak IB4+",
            "GMM strong IB4+",
        ]
        _render(
            png_path,
            [item.name],
            raw_edges,
            normalized_edges,
            [raw_curve],
            [normalized_curve],
            component_curves,
            component_labels,
            threshold,
        )
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["input_name", "scale", "bin_index", "bin_left", "bin_right", "bin_center", "pixel_count", "relative_frequency"],
            )
            writer.writeheader()
            for scale, edges, curve in (("raw", raw_edges, raw_curve), ("normalized", normalized_edges, normalized_curve)):
                for index, frequency in enumerate(curve):
                    writer.writerow(
                        {
                            "input_name": item.name,
                            "scale": scale,
                            "bin_index": index,
                            "bin_left": float(edges[index]),
                            "bin_right": float(edges[index + 1]),
                            "bin_center": float((edges[index] + edges[index + 1]) / 2),
                            "pixel_count": int(round(float(frequency) * valid_count)),
                            "relative_frequency": float(frequency),
                        }
                    )
        json_path.write_text(
            json.dumps(
                {
                    "input_name": item.name,
                    "x_scale": "linear",
                    "y_scale": "linear",
                    "y_measure": "relative_frequency",
                    "horizontal_grid": False,
                    "raw_range": [0.0, 65536.0],
                    "raw_bin_edges": raw_edges.tolist(),
                    "normalized_bin_edges": normalized_edges.tolist(),
                    "gmm_components": component_metadata,
                    "gmm": fitted.to_dict(),
                    "ib4_positive_threshold": threshold,
                    "valid_pixel_count": valid_count,
                    "normalization": stats.to_dict(),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        artifacts.append(
            HistogramArtifacts(
                input_name=item.name,
                png_path=png_path,
                csv_path=csv_path,
                json_path=json_path,
                threshold=threshold,
                valid_pixel_count=valid_count,
            )
        )
    return artifacts

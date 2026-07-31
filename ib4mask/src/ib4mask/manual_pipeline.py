from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import tifffile

from .annotations import annotation_paths, load_annotation, rasterize_annotation
from .config import MaskConfig, validate_config
from .gmm import (
    GlobalGmmModel,
    PerImageGmmModel,
    fit_per_image_gmm,
    predict_strong_ib4,
)
from .histograms import write_per_image_histograms
from .io import output_paths, to_analysis_uint16
from .normalize import (
    NormalizationStats,
    fit_normalization_from_sample,
    normalize_values,
    sample_valid_values,
)
from .pipeline import estimate_safe_workers
from .project import AnnotationProject, ProjectImage, all_selected_complete, validate_project_inputs
from .preview_cache import generate_preview


@dataclass(frozen=True)
class PerRetinaAnalysisResult:
    gmm_summary_path: Path
    normalization_summary_path: Path
    qc_summary_path: Path
    histogram_dir: Path
    result_dir: Path
    successful_images: int
    failed_images: int


def _open_source(path: str | Path) -> np.ndarray:
    try:
        image = tifffile.memmap(path)
    except ValueError:
        image = tifffile.imread(path)
    if image.ndim != 2 or image.dtype not in {np.dtype(np.uint8), np.dtype(np.uint16)}:
        raise ValueError(f"expected a 2D uint8/uint16 TIFF, got {image.shape} {image.dtype}")
    return image


def _close_memmap(array: np.ndarray) -> None:
    if isinstance(array, np.memmap):
        mmap = getattr(array, "_mmap", None)
        if mmap is not None and not mmap.closed:
            array.flush()
            mmap.close()


def _ensure_annotation_masks(item: ProjectImage, project_dir: str, tile_size: int) -> Path:
    root = Path(project_dir) / "annotations"
    paths = annotation_paths(item.name, root)
    if not paths.annotation_json.exists():
        raise FileNotFoundError(f"missing annotation JSON: {paths.annotation_json}")
    document = load_annotation(paths.annotation_json)
    if not document.complete:
        raise ValueError(f"annotation is not complete: {item.name}")
    expected = (item.width, item.height, item.size, item.mtime_ns)
    actual = (
        document.image_width,
        document.image_height,
        document.input_size,
        document.input_mtime_ns,
    )
    if actual != expected:
        raise ValueError(f"annotation input identity mismatch: {item.name}")
    if not all(path.exists() for path in (paths.manual_exclude, paths.retina_roi, paths.valid_roi)):
        rasterize_annotation(document, root, item.name, tile_size=tile_size)
    return paths.valid_roi


def _prepare_image(
    item: ProjectImage,
    project_dir: str,
    config: MaskConfig,
) -> tuple[str, NormalizationStats, np.ndarray]:
    valid_path = _ensure_annotation_masks(item, project_dir, config.tile_size)
    image = _open_source(item.path)
    valid = tifffile.memmap(valid_path)
    try:
        valid_count = int(np.count_nonzero(valid))
        raw_sample = sample_valid_values(
            image,
            valid,
            max_samples=config.normalization_fit_sample_size,
            random_state=config.gmm_random_state,
            tile_size=config.tile_size,
        )
        stats = fit_normalization_from_sample(raw_sample, valid_pixel_count=valid_count)
        normalized = normalize_values(raw_sample, stats)
        return item.name, stats, normalized
    finally:
        _close_memmap(image)
        _close_memmap(valid)


def _final_mask_path(item: ProjectImage, result_dir: Path) -> Path:
    return output_paths(item.path, result_dir).mask


def _mask_preview(path: Path, size: tuple[int, int]) -> np.ndarray:
    array = tifffile.memmap(path)
    try:
        stride = max(1, int(np.ceil(max(array.shape[0] / size[1], array.shape[1] / size[0]))))
        sampled = np.asarray(array[::stride, ::stride], dtype=np.uint8)
        image = Image.fromarray(sampled, mode="L").resize(size, Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.uint8)
    finally:
        _close_memmap(array)


def _write_image_qc_preview(
    item: ProjectImage,
    project_dir: Path,
    result_dir: Path,
    mask_path: Path,
) -> Path:
    stem = re.sub(r"_IB4_mask$", "", mask_path.stem)
    destination = result_dir / f"{stem}_QC_overlay.png"
    base_path = result_dir / f".{stem}.base.png"
    generate_preview(item.path, base_path, max_dimension=1600)
    try:
        base = Image.open(base_path).convert("RGB")
        size = base.size
        rgb = np.asarray(base, dtype=np.float32).copy()
        positive = _mask_preview(mask_path, size) != 0
        paths = annotation_paths(item.name, project_dir / "annotations")
        exclude = _mask_preview(paths.manual_exclude, size) != 0
        roi_image = Image.fromarray(_mask_preview(paths.retina_roi, size), mode="L")
        dilated = np.asarray(roi_image.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
        eroded = np.asarray(roi_image.filter(ImageFilter.MinFilter(5)), dtype=np.int16)
        boundary = dilated != eroded
        rgb[positive] = rgb[positive] * 0.38 + np.array([0, 255, 40]) * 0.62
        rgb[boundary] = rgb[boundary] * 0.25 + np.array([0, 235, 255]) * 0.75
        rgb[exclude] = rgb[exclude] * 0.20 + np.array([255, 30, 45]) * 0.80
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").save(
            destination,
            format="PNG",
            optimize=True,
        )
    finally:
        base_path.unlink(missing_ok=True)
    return destination


def _write_global_gmm_qc(
    path: Path,
    samples: dict[str, np.ndarray],
    fitted: PerImageGmmModel,
) -> None:
    values = np.concatenate([np.asarray(sample, dtype=np.float64) for sample in samples.values()])
    low, high = (float(v) for v in np.percentile(values, (0.1, 99.9)))
    histogram, _ = np.histogram(values, bins=256, range=(low, high))
    histogram = np.log1p(histogram.astype(np.float64))
    histogram /= max(float(histogram.max()), 1.0)
    width, height = 900, 440
    margin = 55
    image = Image.new("RGB", (width, height), (20, 23, 29))
    draw = ImageDraw.Draw(image)
    plot_width = width - 2 * margin
    plot_height = height - 2 * margin
    for index, value in enumerate(histogram):
        x = margin + int(index * plot_width / (len(histogram) - 1))
        y = height - margin - int(value * plot_height)
        draw.line((x, height - margin, x, y), fill=(125, 135, 150))
    colors = [(80, 160, 255), (80, 235, 100), (255, 190, 60), (240, 90, 180)]
    for rank, component in enumerate(fitted.ordered_components):
        mean = float(fitted.model.means_.reshape(-1)[component])
        x = margin + int(np.clip((mean - low) / max(high - low, 1e-12), 0, 1) * plot_width)
        draw.line((x, margin, x, height - margin), fill=colors[rank % len(colors)], width=4)
        if component == fitted.background_component:
            label = "background"
        elif component in fitted.positive_components:
            label = f"IB4+ rank {rank}"
        else:
            label = f"background-like rank {rank}"
        draw.text((min(x + 5, width - 150), margin + rank * 20), label, fill=colors[rank % len(colors)])
    draw.text((margin, 14), "Shared normalized-intensity GMM (log histogram)", fill=(235, 238, 244))
    draw.text((margin, height - 35), f"normalized intensity: {low:.3f} to {high:.3f}", fill=(200, 205, 215))
    image.save(path, format="PNG", optimize=True)


def _classify_image(
    item: ProjectImage,
    project_dir: str,
    result_dir: str,
    stats: NormalizationStats,
    fitted: GlobalGmmModel,
    config: MaskConfig,
    overwrite: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    result_root = Path(result_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    destination = _final_mask_path(item, result_root)
    if destination.exists() and not overwrite:
        return {
            "input_name": item.name,
            "source_dtype": item.source_dtype,
            "skipped_existing": 1,
            "elapsed_seconds": time.perf_counter() - started,
            "error": "",
        }
    valid_path = annotation_paths(item.name, Path(project_dir) / "annotations").valid_roi
    image = _open_source(item.path)
    valid = tifffile.memmap(valid_path)
    temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp.tif")
    target = tifffile.memmap(
        temporary,
        shape=(item.height, item.width),
        dtype=np.uint8,
        photometric="minisblack",
    )
    positive_pixels = 0
    valid_pixels = 0
    confidence_sum = 0.0
    try:
        for y0 in range(0, item.height, config.tile_size):
            y1 = min(item.height, y0 + config.tile_size)
            for x0 in range(0, item.width, config.tile_size):
                x1 = min(item.width, x0 + config.tile_size)
                valid_block = np.asarray(valid[y0:y1, x0:x1] != 0)
                output = np.zeros(valid_block.shape, dtype=np.uint8)
                if valid_block.any():
                    raw = to_analysis_uint16(np.asarray(image[y0:y1, x0:x1]))
                    normalized = normalize_values(raw, stats)
                    positive, confidence = predict_strong_ib4(normalized, fitted)
                    accepted = positive & valid_block
                    output[accepted] = 255
                    positive_pixels += int(np.count_nonzero(accepted))
                    valid_pixels += int(np.count_nonzero(valid_block))
                    confidence_sum += float(np.sum(confidence[valid_block]))
                target[y0:y1, x0:x1] = output
        target.flush()
        _close_memmap(target)
        destination.unlink(missing_ok=True)
        temporary.replace(destination)
        _write_image_qc_preview(item, Path(project_dir), result_root, destination)
        return {
            "input_name": item.name,
            "source_dtype": item.source_dtype,
            "valid_pixels": valid_pixels,
            "ib4_positive_pixels": positive_pixels,
            "ib4_positive_fraction": positive_pixels / valid_pixels if valid_pixels else 0.0,
            "mean_posterior_confidence": confidence_sum / valid_pixels if valid_pixels else 0.0,
            "elapsed_seconds": time.perf_counter() - started,
            "error": "",
        }
    finally:
        _close_memmap(image)
        _close_memmap(valid)
        _close_memmap(target)
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_per_retina_analysis(
    project: AnnotationProject,
    config: MaskConfig | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> PerRetinaAnalysisResult:
    config = validate_config(config or MaskConfig(gmm_use_log=True))
    validate_project_inputs(project)
    if not all_selected_complete(project):
        raise ValueError("all selected images must have complete annotations")
    selected = [item for item in project.images if item.selected]
    project_dir = Path(project.project_dir)
    result_dir = project_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    workers = estimate_safe_workers(
        [Path(item.path) for item in selected],
        requested=config.max_workers,
    )
    total_steps = 4 * len(selected) + 1
    completed_steps = 0

    def report(stage: str, detail: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, completed_steps, total_steps, detail)

    report("Normalizing images", f"Preparing 0 of {len(selected)} images")

    prepared: list[tuple[str, NormalizationStats, np.ndarray]] = []
    if workers == 1:
        for item in selected:
            prepared.append(_prepare_image(item, project.project_dir, config))
            completed_steps += 1
            report(
                "Normalizing images",
                f"Prepared {len(prepared)} of {len(selected)} images",
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_prepare_image, item, project.project_dir, config): item
                for item in selected
            }
            for future in as_completed(futures):
                prepared.append(future.result())
                completed_steps += 1
                report(
                    "Normalizing images",
                    f"Prepared {len(prepared)} of {len(selected)} images",
                )
    prepared.sort(key=lambda row: row[0].lower())
    stats_by_name = {name: stats for name, stats, _ in prepared}
    samples = {name: sample for name, _, sample in prepared}
    models_by_name: dict[str, PerImageGmmModel] = {}
    report("Fitting per-retina GMMs", f"Fitted 0 of {len(selected)} models")
    for item in selected:
        models_by_name[item.name] = fit_per_image_gmm(
            samples[item.name],
            item.name,
            sample_cap=config.global_samples_per_image,
            random_state=config.gmm_random_state,
        )
        completed_steps += 1
        report(
            "Fitting per-retina GMMs",
            f"Fitted {len(models_by_name)} of {len(selected)} models",
        )

    gmm_summary_path = project_dir / "per_retina_GMM_summary.csv"
    normalization_path = project_dir / "normalization_summary.csv"
    qc_path = project_dir / "QC_summary.csv"
    _write_json(
        project_dir / "run_config.json",
        {
            "config": config.to_dict(),
            "selected_images": [item.name for item in selected],
            "source_policy": "uint8 values are multiplied by 257; uint16 values are preserved",
            "gmm_policy": "one normalized three-component GMM per retina; only the strongest component is IB4 positive",
        },
    )
    normalization_rows = [
        {"input_name": name, **stats.to_dict(), "gmm_sample_count": models_by_name[name].fit_sample_count}
        for name, stats, _ in prepared
    ]
    _write_csv(normalization_path, normalization_rows)

    report("Building per-retina histograms", f"Building {len(selected)} individual histograms")
    histogram_artifacts = write_per_image_histograms(
        project,
        stats_by_name,
        models_by_name,
        config,
    )
    thresholds = {artifact.input_name: artifact.threshold for artifact in histogram_artifacts}
    valid_counts = {artifact.input_name: artifact.valid_pixel_count for artifact in histogram_artifacts}
    completed_steps += len(histogram_artifacts)
    report("Building per-retina histograms", "All individual histogram artifacts written")

    gmm_rows: list[dict[str, Any]] = []
    item_by_name = {item.name: item for item in selected}
    for name in sorted(models_by_name, key=str.lower):
        model = models_by_name[name]
        payload = model.to_dict()
        components = {component["role"]: component for component in payload["components"]}
        row: dict[str, Any] = {
            "input_name": name,
            "source_dtype": item_by_name[name].source_dtype,
            "valid_pixel_count": valid_counts[name],
            "fit_sample_count": model.fit_sample_count,
            **stats_by_name[name].to_dict(),
            "ib4_positive_threshold": thresholds[name],
            "converged": payload["converged"],
            "n_iter": payload["n_iter"],
            "bic": model.bic,
            "error": "",
        }
        for prefix, role in (
            ("background", "background"),
            ("weak_ib4_positive", "weak_ib4_positive"),
            ("strong_ib4_positive", "strong_ib4_positive"),
        ):
            component = components[role]
            row[f"{prefix}_mean"] = component["mean"]
            row[f"{prefix}_variance"] = component["variance"]
            row[f"{prefix}_weight"] = component["weight"]
        gmm_rows.append(row)
    _write_csv(gmm_summary_path, gmm_rows)

    rows: list[dict[str, Any]] = []
    report("Generating masks", f"Generated 0 of {len(selected)} masks")
    if workers == 1:
        for item in selected:
            try:
                rows.append(
                    _classify_image(
                        item,
                        project.project_dir,
                        str(result_dir),
                        stats_by_name[item.name],
                        models_by_name[item.name],
                        config,
                        overwrite,
                    )
                )
            except Exception as exc:
                rows.append({"input_name": item.name, "error": f"{type(exc).__name__}: {exc}"})
            completed_steps += 1
            report("Generating masks", f"Generated {len(rows)} of {len(selected)} masks")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _classify_image,
                    item,
                    project.project_dir,
                    str(result_dir),
                    stats_by_name[item.name],
                    models_by_name[item.name],
                    config,
                    overwrite,
                ): item
                for item in selected
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    rows.append(future.result())
                except Exception as exc:
                    rows.append({"input_name": item.name, "error": f"{type(exc).__name__}: {exc}"})
                completed_steps += 1
                report("Generating masks", f"Generated {len(rows)} of {len(selected)} masks")
    rows.sort(key=lambda row: row["input_name"].lower())
    report("Finalizing results", "Writing final QC summary")
    _write_csv(qc_path, rows)
    successes = sum(not row.get("error") for row in rows)
    completed_steps += 1
    report("Finalizing results", "Final QC summary written")
    if successes == len(selected):
        for legacy_name in (
            "global_GMM.json",
            "global_GMM_QC.png",
            "IB4_intensity_histograms.png",
            "IB4_intensity_histograms.csv",
            "IB4_intensity_histograms.json",
        ):
            (project_dir / legacy_name).unlink(missing_ok=True)
    report("Finalizing results", "All per-retina GMM outputs are ready")
    return PerRetinaAnalysisResult(
        gmm_summary_path=gmm_summary_path,
        normalization_summary_path=normalization_path,
        qc_summary_path=qc_path,
        histogram_dir=project_dir / "results" / "histograms",
        result_dir=result_dir,
        successful_images=successes,
        failed_images=len(rows) - successes,
    )

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Callable
import warnings

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
import tifffile

from .annotations import annotation_paths
from .ib4_smoothing import Ib4SmoothingConfig, smooth_ib4_plane
from .ib4_smoothing_inputs import SavedIb4Gmm, write_ib4_positive_probability
from .io import output_paths, to_analysis_uint16
from .nuclei import (
    NucleiConfig,
    fit_dapi_gmm,
    link_nuclei_stack,
    segment_nuclei_plane_tiled,
)
from .nucleus_features import extract_nucleus_features
from .project import AnnotationProject
from .stack_manifest import RetinaStack, discover_retina_stacks


@dataclass(frozen=True)
class CandidatePipelineConfig:
    ib4: Ib4SmoothingConfig = Ib4SmoothingConfig()
    nuclei: NucleiConfig = NucleiConfig()


@dataclass(frozen=True)
class CandidateRunResult:
    output_dir: Path
    feature_csv: Path
    retina_count: int
    nucleus_count: int


@dataclass(frozen=True)
class RetinaCandidateResult:
    retina_id: str
    feature_rows: tuple[dict[str, object], ...]
    retina_state: dict[str, object]
    artifact_paths: tuple[Path, ...]


ProgressCallback = Callable[[str, int, int, str], None]


def _csv_index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["input_name"]: row for row in csv.DictReader(stream)}


def _atomic_tiff(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.tif")
    tifffile.imwrite(temporary, array, photometric="minisblack")
    temporary.replace(path)


def _atomic_copy(path: Path, source: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp.tif")
    shutil.copyfile(source, temporary)
    temporary.replace(path)


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else ["retina_id", "nucleus_id"]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_ib4_positive_probability(
    image: np.ndarray,
    stats,
    components: dict[str, list[float]],
    output: np.ndarray,
    tile_size: int = 1024,
) -> np.ndarray:
    saved = SavedIb4Gmm("in-memory", stats, {key: tuple(value) for key, value in components.items()})
    return write_ib4_positive_probability(image, saved, output, tile_size=max(16, int(tile_size)))


def _render_preview(path: Path, projection: np.ndarray, vessel: np.ndarray, nuclei: np.ndarray) -> None:
    projection = projection.astype(float)
    low, high = np.percentile(projection, (1, 99.8))
    gray = np.clip((projection - low) / max(high - low, 1), 0, 1)
    rgb = np.repeat((gray[..., None] * 255), 3, axis=-1)
    rgb[vessel] = rgb[vessel] * 0.45 + np.array([0, 220, 80]) * 0.55
    rgb[nuclei] = rgb[nuclei] * 0.25 + np.array([0, 220, 255]) * 0.75
    Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(path, optimize=True)


def _preview(path: Path, dapi: list[np.ndarray], smooth: np.ndarray, labels: np.ndarray) -> None:
    height, width = dapi[0].shape
    stride = max(1, int(np.ceil(max(height, width) / 1600)))
    dapi_sampled = [np.asarray(plane[::stride, ::stride]) for plane in dapi]
    smooth_sampled = np.asarray(smooth[:, ::stride, ::stride]) != 0
    labels_sampled = np.asarray(labels[:, ::stride, ::stride])
    _render_preview(
        path,
        np.maximum.reduce(dapi_sampled),
        np.any(smooth_sampled, axis=0),
        np.any(labels_sampled > 0, axis=0),
    )
    stem = path.stem.removesuffix("_projection")
    for z, sampled in enumerate(dapi_sampled):
        _render_preview(
            path.with_name(f"{stem}_z{z:02d}.png"),
            sampled,
            smooth_sampled[z],
            labels_sampled[z] > 0,
        )


def _open_tiff(path: Path) -> np.ndarray:
    try:
        return tifffile.memmap(path)
    except ValueError:
        return tifffile.imread(path)


def _close_memmap(array: np.ndarray) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        array.flush()
        mmap.close()


def _work_memmap(path: Path, shape: tuple[int, ...], dtype: np.dtype | type) -> np.memmap:
    byte_count = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    return tifffile.memmap(
        path,
        shape=shape,
        dtype=dtype,
        photometric="minisblack",
        bigtiff=byte_count >= 4_000_000_000,
    )


def process_retina_stack(
    stack: RetinaStack,
    annotation_dir: Path | str,
    result_dir: Path | str,
    gmm_rows: dict[str, dict[str, str]],
    config: CandidatePipelineConfig,
    output_dir: Path | str,
    progress_callback: ProgressCallback | None = None,
) -> RetinaCandidateResult:
    annotation_dir = Path(annotation_dir)
    result_dir = Path(result_dir)
    output = Path(output_dir)

    def report(stage: str, completed: int, total: int, detail: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, completed, total, detail)

    masks = output / "masks"
    qc = output / "qc"
    work = output / ".work" / stack.stack_id
    masks.mkdir(parents=True, exist_ok=True)
    qc.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    shape = (len(stack.planes), stack.planes[0].height, stack.planes[0].width)
    work_arrays: list[np.ndarray] = []

    def make_work(name: str, dtype: np.dtype | type) -> np.memmap:
        array = _work_memmap(work / name, shape, dtype)
        work_arrays.append(array)
        return array

    dapi_raw: list[np.ndarray] = []
    plane_qc = []
    transient_sources: list[np.ndarray] = []
    completed_successfully = False
    try:
        smooth_stack = make_work("smooth_ib4.tif", np.uint8)
        dapi_probability = make_work("dapi_probability.tif", np.float32)
        dapi_support = make_work("dapi_support.tif", np.uint8)
        ib4_probability = make_work("ib4_probability.tif", np.float32)
        plane_labels = make_work("plane_labels.tif", np.int32)
        for plane_number, plane in enumerate(stack.planes):
            completed = plane_number + 1
            total = len(stack.planes)
            dapi = _open_tiff(plane.ch00)
            dapi_raw.append(dapi)
            ib4 = _open_tiff(plane.ch02)
            transient_sources.append(ib4)
            paths = annotation_paths(plane.ch02.name, annotation_dir)
            if not paths.valid_roi.exists():
                raise FileNotFoundError(f"missing valid ROI: {paths.valid_roi}")
            valid_raw = _open_tiff(paths.valid_roi)
            transient_sources.append(valid_raw)
            valid = np.asarray(valid_raw) != 0
            strong_path = output_paths(plane.ch02, result_dir).mask
            if not strong_path.exists():
                raise FileNotFoundError(f"missing original strong IB4 mask: {strong_path}")
            strong_raw = _open_tiff(strong_path)
            transient_sources.append(strong_raw)
            strong = np.asarray(strong_raw) != 0
            row = gmm_rows.get(plane.ch02.name)
            if row is None:
                raise ValueError(f"missing saved per-Retina GMM parameters: {plane.ch02.name}")
            saved_gmm = SavedIb4Gmm.from_csv_row(row, input_name=plane.ch02.name)
            write_ib4_positive_probability(
                ib4,
                saved_gmm,
                ib4_probability[plane_number],
                tile_size=config.nuclei.prediction_tile_size,
            )
            report("IB4 probability", completed, total, stack.stack_id)
            smooth = smooth_ib4_plane(
                strong,
                ib4_probability[plane_number],
                valid,
                stack.calibration.xy_um,
                config.ib4,
            )
            smooth_stack[plane_number] = smooth.cytoplasm_mask.astype(np.uint8) * 255
            smooth_stack.flush()
            smooth_metrics = asdict(smooth.metrics)
            smooth_qc_required = smooth.qc_required
            smooth_qc_reasons = smooth.qc_reasons
            del smooth, strong
            report("IB4 smoothing", completed, total, stack.stack_id)
            dapi_result = fit_dapi_gmm(
                dapi,
                valid,
                config.nuclei,
                probability_output=dapi_probability[plane_number],
                support_output=dapi_support[plane_number],
            )
            report("DAPI GMM", completed, total, stack.stack_id)
            segment_nuclei_plane_tiled(
                dapi_result.positive_probability,
                dapi_result.support != 0,
                stack.calibration.xy_um,
                config.nuclei,
                plane_labels[plane_number],
            )
            report("Watershed", completed, total, stack.stack_id)
            plane_qc.append(
                {
                    "z_index": plane.z_index,
                    "dapi_means": dapi_result.means,
                    "dapi_threshold": dapi_result.background_to_middle_threshold,
                    "ib4_topology": smooth_metrics,
                    "ib4_qc_required": smooth_qc_required,
                    "ib4_qc_reasons": smooth_qc_reasons,
                }
            )
            for source_array in (ib4, valid_raw, strong_raw):
                _close_memmap(source_array)
            del dapi_result, valid
        linked_labels = make_work("linked_labels.tif", np.int32)
        linked = link_nuclei_stack(
            [plane_labels[z] for z in range(shape[0])],
            stack.calibration,
            config.nuclei,
            output=linked_labels,
        )
        report("Z linking", 1, 1, stack.stack_id)
        skeleton = make_work("skeleton.tif", np.uint8)
        for z in range(shape[0]):
            skeleton[z] = skeletonize(smooth_stack[z] != 0).astype(np.uint8)
        skeleton.flush()
        report("Skeleton", 1, 1, stack.stack_id)
        features = extract_nucleus_features(
            linked, dapi_probability, ib4_probability, skeleton, stack.calibration, stack.stack_id
        )
        report("Features", 1, 1, stack.stack_id)
        smooth_path = masks / f"{stack.stack_id}_smooth_IB4_cytoplasm_mask.tif"
        labels_path = masks / f"{stack.stack_id}_nuclei_labels.tif"
        support_path = masks / f"{stack.stack_id}_DAPI_nuclear_support.tif"
        projection_path = qc / f"{stack.stack_id}_nuclei_projection.png"
        _atomic_copy(smooth_path, work / "smooth_ib4.tif")
        _atomic_copy(labels_path, work / "linked_labels.tif")
        _atomic_copy(support_path, work / "dapi_support.tif")
        _preview(projection_path, dapi_raw, smooth_stack, linked.labels)
        report("QC", 1, 1, stack.stack_id)
        state: dict[str, object] = {
            "stack_id": stack.stack_id,
            "calibration": asdict(stack.calibration),
            "source_fingerprints": [asdict(fp) for plane in stack.planes for fp in plane.fingerprints],
            "metadata_fingerprint": asdict(stack.metadata_fingerprint),
            "nucleus_count": len(linked.objects),
            "planes": plane_qc,
        }
        artifact_paths = (
            smooth_path,
            labels_path,
            support_path,
            projection_path,
            *(qc / f"{stack.stack_id}_nuclei_z{z:02d}.png" for z in range(shape[0])),
        )
        result = RetinaCandidateResult(
            retina_id=stack.stack_id,
            feature_rows=tuple(features),
            retina_state=state,
            artifact_paths=artifact_paths,
        )
        report("Publish preparation", 1, 1, stack.stack_id)
        del linked
        completed_successfully = True
        return result
    finally:
        for source_array in (*transient_sources, *dapi_raw):
            _close_memmap(source_array)
        for array in work_arrays:
            _close_memmap(array)
        if completed_successfully:
            shutil.rmtree(work)


def prepare_nucleus_candidates(
    project: AnnotationProject,
    input_dir: Path | str,
    metadata_dir: Path | str,
    config: CandidatePipelineConfig | None = None,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> CandidateRunResult:
    """Deprecated sequential wrapper around :func:`process_retina_stack`."""
    warnings.warn(
        "prepare_nucleus_candidates is deprecated; use process_retina_stack",
        DeprecationWarning,
        stacklevel=2,
    )
    config = config or CandidatePipelineConfig()
    stacks = discover_retina_stacks(input_dir, metadata_dir)
    selected = {item.name for item in project.images if item.selected}
    stacks = [stack for stack in stacks if any(plane.ch02.name in selected for plane in stack.planes)]
    output = Path(project.project_dir) / "endothelial_nuclei"
    candidates = output / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    gmm_rows = _csv_index(Path(project.project_dir) / "per_retina_GMM_summary.csv")
    all_features: list[dict] = []
    retina_state = []
    for index, stack in enumerate(stacks, 1):
        if progress_callback:
            progress_callback("Preparing endothelial nuclei", index - 1, len(stacks), stack.stack_id)
        result = process_retina_stack(
            stack,
            Path(project.project_dir) / "annotations",
            Path(project.project_dir) / "results",
            gmm_rows,
            config,
            output,
        )
        all_features.extend(result.feature_rows)
        retina_state.append(result.retina_state)
    feature_csv = candidates / "nuclei_features.csv"
    _write_csv(feature_csv, all_features)
    _atomic_json(
        output / "project.json",
        {
            "schema_version": 1,
            "config": {"ib4": asdict(config.ib4), "nuclei": asdict(config.nuclei)},
            "retinas": retina_state,
            "labels_preserved": True,
        },
    )
    if progress_callback:
        progress_callback("Preparing endothelial nuclei", len(stacks), len(stacks), "Complete")
    return CandidateRunResult(output, feature_csv, len(stacks), len(all_features))

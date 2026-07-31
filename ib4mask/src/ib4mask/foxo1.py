from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile

from .io import to_analysis_uint16
from .stack_manifest import PhysicalCalibration
from .nucleus_labels import load_current_labels
from .nucleus_model import load_model_artifact, predict_nuclei
from .project import AnnotationProject
from .stack_manifest import discover_retina_stacks


@dataclass(frozen=True)
class Foxo1Config:
    background_percentile: float = 50.0
    max_cell_assignment_um: float = 12.0


@dataclass(frozen=True)
class Foxo1Result:
    summary: dict[str, float | int]
    nuclei: list[dict[str, float | int]]
    estimated_cells: list[dict[str, float | int | bool]]
    nuclear_mask: np.ndarray
    cytoplasmic_mask: np.ndarray
    combined_mask: np.ndarray
    estimated_cell_labels: np.ndarray
    unassigned_ib4_mask: np.ndarray
    unassigned_ib4_count: int


@dataclass(frozen=True)
class Foxo1ProjectResult:
    output_dir: Path
    retina_summary_csv: Path
    retina_count: int


def _measure(values: np.ndarray, mask: np.ndarray, background: float) -> dict[str, float | int]:
    selected = values[mask].astype(np.float64)
    if selected.size == 0:
        return {
            "count": 0,
            "raw_mean": float("nan"),
            "raw_median": float("nan"),
            "raw_integrated": 0.0,
            "corrected_mean": float("nan"),
            "corrected_median": float("nan"),
            "corrected_integrated": 0.0,
            "saturation_fraction": 0.0,
        }
    corrected = np.maximum(selected - background, 0.0)
    return {
        "count": int(selected.size),
        "raw_mean": float(np.mean(selected)),
        "raw_median": float(np.median(selected)),
        "raw_integrated": float(np.sum(selected)),
        "corrected_mean": float(np.mean(corrected)),
        "corrected_median": float(np.median(corrected)),
        "corrected_integrated": float(np.sum(corrected)),
        "saturation_fraction": float(np.mean(selected >= 65535)),
    }


def _prefixed(target: dict, prefix: str, metrics: dict) -> None:
    for name, value in metrics.items():
        target[f"{prefix}_{name}"] = value


def quantify_foxo1_stack(
    foxo1: np.ndarray,
    accepted_nuclei: np.ndarray,
    smooth_ib4: np.ndarray,
    calibration: PhysicalCalibration,
    config: Foxo1Config | None = None,
) -> Foxo1Result:
    config = config or Foxo1Config()
    values = to_analysis_uint16(np.asarray(foxo1))
    labels = np.asarray(accepted_nuclei, dtype=np.int32)
    ib4 = np.asarray(smooth_ib4, dtype=bool)
    if values.ndim == 2:
        values, labels, ib4 = values[None], labels[None], ib4[None]
    if values.shape != labels.shape or values.shape != ib4.shape or values.ndim != 3:
        raise ValueError("FOXO1, accepted nuclei, and smooth IB4 must share a 2D/3D shape")
    nuclear = labels > 0
    cytoplasmic = ib4 & ~nuclear
    combined = nuclear | cytoplasmic
    background_pixels = ~(nuclear | ib4)
    background_sample = values[background_pixels]
    if background_sample.size == 0:
        background_sample = values.reshape(-1)
    background = float(np.percentile(background_sample, config.background_percentile))
    summary: dict[str, float | int] = {"background_intensity": background}
    for name, mask in (("nuclear", nuclear), ("cytoplasmic", cytoplasmic), ("combined", combined)):
        metrics = _measure(values, mask, background)
        _prefixed(summary, name, metrics)
        physical_per_voxel = calibration.xy_um**2 * (calibration.z_um or 1.0)
        physical_name = "volume_um3" if values.shape[0] > 1 and calibration.z_um is not None else "area_um2"
        summary[f"{name}_{physical_name}"] = float(metrics["count"] * physical_per_voxel)
    cyt_mean = float(summary["cytoplasmic_corrected_mean"])
    nuc_mean = float(summary["nuclear_corrected_mean"])
    summary["nuclear_to_cytoplasmic_corrected_mean_ratio"] = (
        nuc_mean / cyt_mean if np.isfinite(cyt_mean) and cyt_mean > 0 else float("nan")
    )
    nucleus_rows = []
    for nucleus_id in np.unique(labels):
        if nucleus_id <= 0:
            continue
        row: dict[str, float | int] = {"nucleus_id": int(nucleus_id)}
        _prefixed(row, "nuclear", _measure(values, labels == nucleus_id, background))
        nucleus_rows.append(row)

    z_spacing = calibration.z_um or calibration.xy_um
    sampling = (z_spacing, calibration.xy_um, calibration.xy_um)
    seeds = labels.copy()
    territory = combined
    if np.any(seeds > 0):
        distance, nearest = ndi.distance_transform_edt(seeds == 0, sampling=sampling, return_indices=True)
        nearest_labels = seeds[tuple(nearest)]
        gradient = distance.astype(np.float32)
        assigned = watershed(gradient, seeds, mask=territory)
        assigned[distance > config.max_cell_assignment_um] = 0
        assigned[(assigned == 0) & territory & (distance <= config.max_cell_assignment_um)] = nearest_labels[
            (assigned == 0) & territory & (distance <= config.max_cell_assignment_um)
        ]
    else:
        assigned = np.zeros_like(labels)
    unassigned = ib4 & (assigned == 0)
    cell_rows: list[dict[str, float | int | bool]] = []
    for nucleus_id in np.unique(assigned):
        if nucleus_id <= 0:
            continue
        cell_mask = assigned == nucleus_id
        row: dict[str, float | int | bool] = {
            "nucleus_id": int(nucleus_id),
            "estimated_cell_boundary": True,
        }
        _prefixed(row, "nuclear", _measure(values, labels == nucleus_id, background))
        _prefixed(row, "estimated_cytoplasmic", _measure(values, cell_mask & ~nuclear, background))
        _prefixed(row, "combined", _measure(values, cell_mask, background))
        cell_rows.append(row)
    return Foxo1Result(
        summary=summary,
        nuclei=nucleus_rows,
        estimated_cells=cell_rows,
        nuclear_mask=nuclear,
        cytoplasmic_mask=cytoplasmic,
        combined_mask=combined,
        estimated_cell_labels=assigned,
        unassigned_ib4_mask=unassigned,
        unassigned_ib4_count=int(np.count_nonzero(unassigned)),
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    if not fields:
        fields = ["retina_id"]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_tiff(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.tif")
    tifffile.imwrite(temporary, array, photometric="minisblack")
    temporary.replace(path)


def _write_qc(path: Path, values: np.ndarray, result: Foxo1Result) -> None:
    projection = np.max(values, axis=0).astype(float)
    low, high = np.percentile(projection, (1, 99.8))
    normalized = np.clip((projection - low) / max(high - low, 1), 0, 1)
    # Compact heat map: low FOXO1 is blue, high FOXO1 is red/yellow.
    heat = np.stack(
        (
            normalized * 255,
            np.sqrt(normalized) * 190,
            (1.0 - normalized) * 220,
        ),
        axis=-1,
    )
    nuclear = np.any(result.nuclear_mask, axis=0)
    cytoplasm = np.any(result.cytoplasmic_mask, axis=0)
    heat[cytoplasm] = heat[cytoplasm] * 0.65 + np.array([20, 210, 80]) * 0.35
    heat[nuclear] = heat[nuclear] * 0.40 + np.array([245, 35, 235]) * 0.60
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(np.uint8(np.clip(heat, 0, 255))).save(temporary, format="PNG", optimize=True)
    temporary.replace(path)


def run_foxo1_project(
    project: AnnotationProject,
    input_dir: Path | str,
    metadata_dir: Path | str,
    config: Foxo1Config | None = None,
) -> Foxo1ProjectResult:
    config = config or Foxo1Config()
    nucleus_root = Path(project.project_dir) / "endothelial_nuclei"
    approval_path = nucleus_root / "approved_model.json"
    if not approval_path.exists():
        raise ValueError("FOXO1 quantification requires explicit model approval")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    version = str(approval["model_version"])
    model = load_model_artifact(nucleus_root / "models" / f"{version}.joblib")
    state = json.loads((nucleus_root / "project.json").read_text(encoding="utf-8"))
    flagged = {
        retina["stack_id"]
        for retina in state.get("retinas", [])
        if any(bool(plane.get("ib4_qc_required")) for plane in retina.get("planes", []))
    }
    topology_path = nucleus_root / "topology_approvals.json"
    approved_topology = set()
    if topology_path.exists():
        approved_topology = set(json.loads(topology_path.read_text(encoding="utf-8")).get("approved_retinas", []))
    pending_topology = sorted(flagged - approved_topology)
    if pending_topology:
        raise ValueError("FOXO1 quantification requires topology QC approval for: " + ", ".join(pending_topology))
    feature_rows = _read_csv(nucleus_root / "candidates" / "nuclei_features.csv")
    typed_features = [
        {
            name: (value if name == "retina_id" else int(value) if name == "nucleus_id" else float(value))
            for name, value in row.items()
        }
        for row in feature_rows
    ]
    labels = load_current_labels(project.project_dir)
    predictions = predict_nuclei(model, typed_features, labels)
    accepted_by_retina: dict[str, set[int]] = {}
    for prediction in predictions:
        if prediction["predicted_label"] == "Endothelial":
            accepted_by_retina.setdefault(str(prediction["retina_id"]), set()).add(int(prediction["nucleus_id"]))
    stacks = discover_retina_stacks(input_dir, metadata_dir)
    selected = {item.name for item in project.images if item.selected}
    stacks = [stack for stack in stacks if any(plane.ch02.name in selected for plane in stack.planes)]
    output = Path(project.project_dir) / "foxo1_quantification"
    masks_dir, qc_dir = output / "masks", output / "qc"
    masks_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    summary_rows, nucleus_rows, cell_rows, unassigned_rows = [], [], [], []
    for stack in stacks:
        smooth = tifffile.imread(nucleus_root / "masks" / f"{stack.stack_id}_smooth_IB4_cytoplasm_mask.tif") != 0
        all_nuclei = tifffile.imread(nucleus_root / "masks" / f"{stack.stack_id}_nuclei_labels.tif").astype(np.int32)
        accepted_ids = accepted_by_retina.get(stack.stack_id, set())
        accepted = np.where(np.isin(all_nuclei, list(accepted_ids)), all_nuclei, 0)
        foxo1_stack = np.asarray([tifffile.imread(plane.ch01) for plane in stack.planes])
        result = quantify_foxo1_stack(foxo1_stack, accepted, smooth, stack.calibration, config)
        retina_labels = [event for event in labels.values() if event.retina_id == stack.stack_id]
        retina_predictions = [p for p in predictions if p["retina_id"] == stack.stack_id]
        uncertain_count = sum(e.label == "Uncertain" for e in retina_labels)
        row = {
            "retina_id": stack.stack_id,
            "model_version": version,
            "accepted_nuclei": len(accepted_ids),
            "rejected_nuclei": sum(p["predicted_label"] == "Not endothelial" for p in retina_predictions),
            "uncertain_nuclei": uncertain_count,
            "unresolved_nuclei": uncertain_count,
            "unassigned_ib4_count": result.unassigned_ib4_count,
            **result.summary,
        }
        summary_rows.append(row)
        nucleus_rows.extend({"retina_id": stack.stack_id, **item} for item in result.nuclei)
        cell_rows.extend({"retina_id": stack.stack_id, **item} for item in result.estimated_cells)
        unassigned_rows.append({"retina_id": stack.stack_id, "unassigned_ib4_count": result.unassigned_ib4_count})
        _write_tiff(masks_dir / f"{stack.stack_id}_accepted_endothelial_nuclei.tif", result.nuclear_mask.astype(np.uint8) * 255)
        _write_tiff(masks_dir / f"{stack.stack_id}_FOXO1_compartments.tif", (result.nuclear_mask.astype(np.uint8) + 2 * result.cytoplasmic_mask.astype(np.uint8)))
        _write_tiff(masks_dir / f"{stack.stack_id}_smooth_IB4_total_mask.tif", result.combined_mask.astype(np.uint8) * 255)
        _write_tiff(masks_dir / f"{stack.stack_id}_estimated_cell_labels.tif", result.estimated_cell_labels.astype(np.uint32))
        _write_qc(qc_dir / f"{stack.stack_id}_FOXO1_compartments_heatmap.png", to_analysis_uint16(foxo1_stack), result)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "retina_summary.csv"
    _write_csv(summary_path, summary_rows)
    _write_csv(output / "nuclei.csv", nucleus_rows)
    _write_csv(output / "estimated_cells.csv", cell_rows)
    _write_csv(output / "unassigned_ib4.csv", unassigned_rows)
    return Foxo1ProjectResult(output, summary_path, len(summary_rows))

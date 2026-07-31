from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

from .nuclei import LinkedNuclei
from .stack_manifest import PhysicalCalibration


_FORBIDDEN_TOKENS = (
    "foxo1",
    "treatment",
    "cc-90009",
    "cc90009",
    "control",
    "filename",
    "file_group",
)


def validate_feature_schema(names: Iterable[str]) -> None:
    forbidden = [name for name in names if any(token in name.lower() for token in _FORBIDDEN_TOKENS)]
    if forbidden:
        raise ValueError(f"forbidden ML feature(s): {', '.join(forbidden)}")


def extract_nucleus_features(
    linked: LinkedNuclei,
    dapi_probability: np.ndarray,
    ib4_probability: np.ndarray,
    vessel_skeleton: np.ndarray,
    calibration: PhysicalCalibration,
    retina_id: str,
) -> list[dict[str, float | int | str]]:
    labels = np.asarray(linked.labels)
    dapi = np.asarray(dapi_probability)
    ib4 = np.asarray(ib4_probability)
    skeleton = np.asarray(vessel_skeleton)
    if labels.shape != dapi.shape or labels.shape != ib4.shape or labels.shape != skeleton.shape:
        raise ValueError("linked labels and feature images must have matching z/y/x shapes")
    z_um = calibration.z_um or calibration.xy_um
    sampling = (z_um, calibration.xy_um, calibration.xy_um)
    object_slices = ndi.find_objects(labels)
    rows: list[dict[str, float | int | str]] = []
    for obj in linked.objects:
        base = object_slices[obj.nucleus_id - 1] if obj.nucleus_id <= len(object_slices) else None
        if base is None:
            continue
        padding = (1, 8, 8)
        region = tuple(
            slice(max(0, current.start - pad), min(labels.shape[axis], current.stop + pad))
            for axis, (current, pad) in enumerate(zip(base, padding, strict=True))
        )
        local_labels = np.asarray(labels[region])
        mask = local_labels == obj.nucleus_id
        if not np.any(mask):
            continue
        local_dapi = np.asarray(dapi[region])
        local_ib4 = np.asarray(ib4[region])
        local_skeleton = np.asarray(skeleton[region], dtype=bool)
        distance_ib4 = ndi.distance_transform_edt(local_ib4 < 0.5, sampling=sampling)
        distance_skeleton = ndi.distance_transform_edt(~local_skeleton, sampling=sampling)
        perimeter = mask & ~ndi.binary_erosion(mask, structure=np.ones((1, 3, 3), bool))
        ring = ndi.binary_dilation(mask, structure=np.ones((1, 5, 5), bool)) & ~mask
        projection = np.any(mask, axis=0).astype(np.uint8)
        prop = regionprops(projection)[0]
        major = float(prop.axis_major_length)
        minor = float(prop.axis_minor_length)
        ib4_coords = np.argwhere((local_ib4 >= 0.5) & ndi.binary_dilation(mask, iterations=3))
        nucleus_coords = np.argwhere(mask)
        ib4_z_delta = (
            abs(float(nucleus_coords[:, 0].mean() - ib4_coords[:, 0].mean())) * z_um
            if ib4_coords.size
            else float("nan")
        )
        row: dict[str, float | int | str] = {
            "retina_id": retina_id,
            "nucleus_id": obj.nucleus_id,
            "voxel_count": obj.voxel_count,
            "projected_area_um2": float(np.count_nonzero(projection) * calibration.xy_um**2),
            "volume_um3": float(obj.voxel_count * calibration.xy_um**2 * z_um),
            "z_span": obj.z_end - obj.z_start + 1,
            "dapi_probability_mean": float(np.mean(local_dapi[mask])),
            "dapi_probability_max": float(np.max(local_dapi[mask])),
            "solidity": float(prop.solidity),
            "elongation": major / minor if minor > 0 else major,
            "ib4_distance_min_um": float(np.min(distance_ib4[mask])),
            "ib4_distance_mean_um": float(np.mean(distance_ib4[mask])),
            "ib4_contact_fraction": float(np.mean(local_ib4[perimeter] >= 0.5)) if np.any(perimeter) else 0.0,
            "perinuclear_ib4_probability_mean": float(np.mean(local_ib4[ring])) if np.any(ring) else 0.0,
            "vessel_skeleton_distance_um": float(np.min(distance_skeleton[mask])),
            "dapi_ib4_z_centroid_delta_um": ib4_z_delta,
        }
        validate_feature_schema(row.keys())
        rows.append(row)
    return rows

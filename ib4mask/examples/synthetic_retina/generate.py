from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile


@dataclass(frozen=True)
class SyntheticProjectPaths:
    root: Path
    images: Path
    metadata: Path
    project_inputs: Path
    invariants: Path


_STACKS = {"retina_orbit": (0, 1, 2), "retina_river": (0,)}
_SHAPE = (256, 320)


def _ellipse(y: np.ndarray, x: np.ndarray, cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    return ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1


def _plane(seed: int, stack_index: int, z: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + stack_index * 100 + z)
    y, x = np.ogrid[: _SHAPE[0], : _SHAPE[1]]
    roi = (((y - 128) / 116) ** 2 + ((x - 160) / 148) ** 2 <= 1)
    roi[:18, :38] = False

    dapi = np.clip(rng.normal(90, 6, _SHAPE), 1, None)
    centers = ((82 + 2 * z, 92), (124, 158 + 2 * z), (174 - z, 225))
    for index, (cy, cx) in enumerate(centers):
        middle = _ellipse(y, x, cy, cx, 10 + index, 14 + index)
        strong = _ellipse(y, x, cy, cx, 6 + index, 9 + index)
        dapi[middle] = rng.normal(900, 25, int(np.count_nonzero(middle)))
        dapi[strong] = rng.normal(3100, 35, int(np.count_nonzero(strong)))
    dapi[~roi] = 25

    vessel = np.zeros(_SHAPE, bool)
    vessel[55:205, 154:167] = True
    vessel[118:132, 55:270] = True
    radius = np.sqrt((y - 128) ** 2 + (x - 160) ** 2)
    vessel |= (radius >= 55) & (radius <= 64)
    vessel = ndi.binary_dilation(vessel, iterations=2) & roi
    for cy, cx in centers:
        vessel &= ~_ellipse(y, x, cy, cx, 8, 11)
    strong = vessel & (((x + 2 * y + z) % 7) < 3)
    strong |= vessel & ((abs(x - 160) < 3) | (abs(y - 125) < 3))

    ib4 = np.clip(rng.normal(100, 12, _SHAPE), 0, None)
    ib4[vessel] = rng.normal(1250, 45, int(np.count_nonzero(vessel)))
    ib4[strong] = rng.normal(3500, 55, int(np.count_nonzero(strong)))
    for cy, cx in ((35, 45), (215, 275), (45, 265)):
        speckle = _ellipse(y, x, cy, cx, 1.5, 1.5)
        ib4[speckle] = 1800
    ib4[~roi] = 20

    foxo1 = np.clip(rng.normal(180, 15, _SHAPE), 0, None)
    foxo1[vessel] += 350
    foxo1[dapi > 700] += 900
    return (
        np.asarray(dapi, dtype=np.uint16),
        np.asarray(foxo1, dtype=np.uint16),
        np.asarray(ib4, dtype=np.uint16),
        np.asarray(roi, dtype=np.uint8) * 255,
        np.asarray(strong, dtype=np.uint8) * 255,
    )


def _metadata(plane_count: int) -> str:
    z = '<DimensionDescription DimID="Z" Voxel="1.5" Unit="um" Origin="0" />' if plane_count > 1 else ""
    return (
        '<Root><DimensionDescription DimID="X" Voxel="0.5" Unit="um" />'
        '<DimensionDescription DimID="Y" Voxel="0.5" Unit="um" />'
        f"{z}</Root>"
    )


def _gmm_row(name: str) -> dict[str, object]:
    return {
        "input_name": name,
        "clip_low": 0,
        "clip_high": 4095,
        "background_location": 0,
        "background_scale": 1,
        "valid_pixel_count": _SHAPE[0] * _SHAPE[1],
        "fit_sample_count": _SHAPE[0] * _SHAPE[1],
        "background_mean": 100,
        "weak_ib4_positive_mean": 1250,
        "strong_ib4_positive_mean": 3500,
        "background_variance": 500,
        "weak_ib4_positive_variance": 5000,
        "strong_ib4_positive_variance": 8000,
        "background_weight": 0.80,
        "weak_ib4_positive_weight": 0.15,
        "strong_ib4_positive_weight": 0.05,
    }


def generate_synthetic_project(output_dir: Path | str, seed: int = 1701) -> SyntheticProjectPaths:
    root = Path(output_dir)
    images = root / "images"
    metadata = root / "metadata"
    project_inputs = root / "project_inputs"
    annotations = project_inputs / "annotations"
    results = project_inputs / "results"
    for directory in (images, metadata, annotations, results):
        directory.mkdir(parents=True, exist_ok=True)

    project_images = []
    gmm_rows = []
    for stack_index, (stack, planes) in enumerate(_STACKS.items()):
        (metadata / f"{stack}_Properties.xml").write_text(_metadata(len(planes)), encoding="utf-8")
        for z in planes:
            dapi, foxo1, ib4, roi, strong = _plane(seed, stack_index, z)
            names = {channel: f"{stack}_z{z:02d}_ch{channel}.tif" for channel in ("00", "01", "02")}
            for channel, array in (("00", dapi), ("01", foxo1), ("02", ib4)):
                tifffile.imwrite(images / names[channel], array, photometric="minisblack")
            tifffile.imwrite(annotations / f"{stack}_z{z:02d}_valid_roi_mask.tif", roi)
            tifffile.imwrite(results / f"{stack}_z{z:02d}_IB4_mask.tif", strong)
            source = images / names["02"]
            project_images.append(
                {
                    "image_id": f"image-{len(project_images):03d}",
                    "name": names["02"],
                    "path": f"images/{names['02']}",
                    "height": _SHAPE[0],
                    "width": _SHAPE[1],
                    "source_dtype": "uint16",
                    "size": source.stat().st_size,
                    "mtime_ns": 1,
                    "selected": True,
                    "annotation_status": "complete",
                }
            )
            gmm_rows.append(_gmm_row(names["02"]))

    project_payload = {
        "schema_version": 1,
        "input_dir": "images",
        "project_dir": "project_inputs",
        "images": project_images,
    }
    (project_inputs / "project.json").write_text(
        json.dumps(project_payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    fields = list(gmm_rows[0])
    with (project_inputs / "per_retina_GMM_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(gmm_rows)

    invariants = root / "expected_invariants.json"
    invariants.write_text(
        json.dumps(
            {
                "seed": seed,
                "retina_count": 2,
                "plane_counts": {"retina_orbit": 3, "retina_river": 1},
                "minimum_nucleus_count": 2,
                "shape": list(_SHAPE),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    return SyntheticProjectPaths(root, images, metadata, project_inputs, invariants)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate deterministic synthetic Retina inputs")
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    print(generate_synthetic_project(args.output, args.seed).root)

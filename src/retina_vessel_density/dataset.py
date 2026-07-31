"""Safe image/annotation pairing and tidy CSV output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .analysis import analyze_array
from .annotation import Annotation


RESULT_COLUMNS = [
    "image",
    "group",
    "zone_index",
    "zone_label",
    "zone_pct_mid",
    "zone_px_total",
    "area_mm2",
    "red_count",
    "blue_count",
    "vessel_density",
    "denom_type",
    "thr_red",
    "thr_blue",
    "cx",
    "cy",
    "retina_r_px",
    "px_per_mm",
]


def load_annotations(directory: Path | str) -> list[Annotation]:
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("Annotation directory does not exist")
    annotations: list[Annotation] = []
    targets: set[str] = set()
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        annotation = Annotation.from_mapping(data)
        key = annotation.image.casefold()
        if key in targets:
            raise ValueError("Duplicate annotation image target")
        targets.add(key)
        annotations.append(annotation)
    if not annotations:
        raise ValueError("No annotation JSON files were found")
    return annotations


def validate_pairs(
    image_dir: Path | str, annotation_dir: Path | str
) -> list[tuple[Path, Annotation]]:
    images = Path(image_dir)
    if not images.is_dir():
        raise ValueError("Image directory does not exist")
    by_name = {
        path.name.casefold(): path
        for path in images.iterdir()
        if path.is_file() and path.suffix.casefold() == ".png"
    }
    pairs: list[tuple[Path, Annotation]] = []
    for annotation in load_annotations(annotation_dir):
        if annotation.documentation_only:
            raise ValueError("Documentation-only images cannot be analysis inputs")
        image_path = by_name.get(annotation.image.casefold())
        if image_path is None:
            raise ValueError("An annotation has no matching PNG image")
        with Image.open(image_path) as image:
            annotation.validate(*image.size)
        pairs.append((image_path, annotation))
    return pairs


def write_results(rows: list[dict[str, object]], path: Path | str) -> pd.DataFrame:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    frame.to_csv(output, index=False)
    return frame


def analyze_dataset(
    image_dir: Path | str, annotation_dir: Path | str, output_csv: Path | str
) -> pd.DataFrame:
    pairs = validate_pairs(image_dir, annotation_dir)
    output = Path(output_csv).resolve()
    protected = {path.resolve() for path, _ in pairs}
    protected.update(path.resolve() for path in Path(annotation_dir).glob("*.json"))
    if output in protected:
        raise ValueError("Output must not overwrite an input file")
    rows: list[dict[str, object]] = []
    for image_path, annotation in pairs:
        with Image.open(image_path) as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        rows.extend(analyze_array(rgba, annotation, annotation.group))
    return write_results(rows, output)


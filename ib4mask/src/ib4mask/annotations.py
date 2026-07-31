from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Callable, Literal

import numpy as np
from PIL import Image, ImageDraw
import tifffile

Layer = Literal["exclude", "retina"]
StrokeMode = Literal["paint", "erase"]


@dataclass
class Stroke:
    layer: Layer
    mode: StrokeMode
    width: float
    points: list[list[float]]


@dataclass
class AnnotationDocument:
    image_id: str
    image_width: int
    image_height: int
    input_size: int
    input_mtime_ns: int
    strokes: list[Stroke]
    complete: bool = False
    schema_version: int = 2
    optic_nerve: list[float] | None = None


@dataclass(frozen=True)
class AnnotationPaths:
    annotation_json: Path
    manual_exclude: Path
    retina_roi: Path
    valid_roi: Path
    preview: Path


def annotation_paths(source_name: str, output_dir: Path | str) -> AnnotationPaths:
    root = Path(output_dir)
    stem = re.sub(r"_ch02$", "", Path(source_name).stem, flags=re.IGNORECASE)
    if stem == Path(source_name).stem:
        raise ValueError(f"input name does not end with _ch02: {source_name}")
    return AnnotationPaths(
        annotation_json=root / f"{stem}_annotations.json",
        manual_exclude=root / f"{stem}_manual_exclude_mask.tif",
        retina_roi=root / f"{stem}_retina_roi_mask.tif",
        valid_roi=root / f"{stem}_valid_roi_mask.tif",
        preview=root / f"{stem}_annotation_preview.png",
    )


def validate_annotation(document: AnnotationDocument) -> AnnotationDocument:
    if document.schema_version not in {1, 2}:
        raise ValueError(f"unsupported annotation schema: {document.schema_version}")
    if document.image_width < 1 or document.image_height < 1:
        raise ValueError("annotation image dimensions must be positive")
    for stroke in document.strokes:
        if stroke.layer not in {"exclude", "retina"}:
            raise ValueError(f"invalid annotation layer: {stroke.layer}")
        if stroke.mode not in {"paint", "erase"}:
            raise ValueError(f"invalid stroke mode: {stroke.mode}")
        if not np.isfinite(stroke.width) or stroke.width <= 0:
            raise ValueError("stroke width must be positive and finite")
        if not stroke.points:
            raise ValueError("stroke must contain at least one point")
        for point in stroke.points:
            if len(point) != 2 or not all(np.isfinite(point)):
                raise ValueError("stroke points must be finite x/y pairs")
            x, y = point
            if not (0 <= x <= document.image_width and 0 <= y <= document.image_height):
                raise ValueError(f"stroke point outside image: {point}")
    if document.optic_nerve is not None:
        point = document.optic_nerve
        if len(point) != 2 or not all(np.isfinite(point)):
            raise ValueError("optic nerve must be a finite x/y point")
        x, y = point
        if not (0 <= x <= document.image_width and 0 <= y <= document.image_height):
            raise ValueError("optic nerve point outside image")
    return document


def save_annotation(path: Path | str, document: AnnotationDocument) -> None:
    validate_annotation(document)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(asdict(document), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(destination)


def load_annotation(path: Path | str) -> AnnotationDocument:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload["strokes"] = [Stroke(**stroke) for stroke in payload.get("strokes", [])]
    if payload.get("schema_version", 1) == 1:
        payload["schema_version"] = 2
        payload.setdefault("optic_nerve", None)
    return validate_annotation(AnnotationDocument(**payload))


def _draw_stroke(draw: ImageDraw.ImageDraw, stroke: Stroke, x0: int, y0: int) -> None:
    points = [(float(x) - x0, float(y) - y0) for x, y in stroke.points]
    width = max(1, int(round(stroke.width)))
    fill = 255 if stroke.mode == "paint" else 0
    if len(points) == 1:
        x, y = points[0]
        radius = width / 2
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    else:
        draw.line(points, fill=fill, width=width, joint="curve")
        radius = width / 2
        for x, y in (points[0], points[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def _rasterize_layer(
    document: AnnotationDocument,
    layer: Layer,
    destination: Path,
    tile_size: int,
    on_tile: Callable[[], None] | None = None,
) -> None:
    temporary = destination.with_name(destination.stem + ".tmp.tif")
    target = tifffile.memmap(
        temporary,
        shape=(document.image_height, document.image_width),
        dtype=np.uint8,
        photometric="minisblack",
    )
    target[:] = 0
    strokes = [stroke for stroke in document.strokes if stroke.layer == layer]
    for y0 in range(0, document.image_height, tile_size):
        y1 = min(document.image_height, y0 + tile_size)
        for x0 in range(0, document.image_width, tile_size):
            x1 = min(document.image_width, x0 + tile_size)
            tile = Image.new("L", (x1 - x0, y1 - y0), 0)
            draw = ImageDraw.Draw(tile)
            for stroke in strokes:
                _draw_stroke(draw, stroke, x0, y0)
            target[y0:y1, x0:x1] = np.asarray(tile, dtype=np.uint8)
            if on_tile is not None:
                on_tile()
    target.flush()
    mmap = getattr(target, "_mmap", None)
    if mmap is not None:
        mmap.close()
    destination.unlink(missing_ok=True)
    temporary.replace(destination)


def _write_valid_roi(
    paths: AnnotationPaths,
    shape: tuple[int, int],
    tile_size: int,
    on_tile: Callable[[], None] | None = None,
) -> None:
    roi = tifffile.memmap(paths.retina_roi)
    exclude = tifffile.memmap(paths.manual_exclude)
    temporary = paths.valid_roi.with_name(paths.valid_roi.stem + ".tmp.tif")
    valid = tifffile.memmap(temporary, shape=shape, dtype=np.uint8, photometric="minisblack")
    for y0 in range(0, shape[0], tile_size):
        y1 = min(shape[0], y0 + tile_size)
        for x0 in range(0, shape[1], tile_size):
            x1 = min(shape[1], x0 + tile_size)
            block = (roi[y0:y1, x0:x1] != 0) & (exclude[y0:y1, x0:x1] == 0)
            valid[y0:y1, x0:x1] = block.astype(np.uint8) * 255
            if on_tile is not None:
                on_tile()
    valid.flush()
    for array in (roi, exclude, valid):
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
    paths.valid_roi.unlink(missing_ok=True)
    temporary.replace(paths.valid_roi)


def rasterize_annotation(
    document: AnnotationDocument,
    output_dir: Path | str,
    source_name: str,
    tile_size: int = 2048,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> AnnotationPaths:
    validate_annotation(document)
    if tile_size < 16:
        raise ValueError("tile_size must be at least 16")
    paths = annotation_paths(source_name, output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    tiles_y = (document.image_height + tile_size - 1) // tile_size
    tiles_x = (document.image_width + tile_size - 1) // tile_size
    tiles_per_phase = tiles_y * tiles_x
    total = tiles_per_phase * 3
    completed = 0

    def phase_callback(stage: str) -> Callable[[], None]:
        if progress_callback is not None:
            progress_callback(stage, completed, total)

        def update() -> None:
            nonlocal completed
            completed += 1
            if progress_callback is not None:
                progress_callback(stage, completed, total)

        return update

    _rasterize_layer(
        document,
        "exclude",
        paths.manual_exclude,
        tile_size,
        on_tile=phase_callback("Rasterizing exclusion mask"),
    )
    _rasterize_layer(
        document,
        "retina",
        paths.retina_roi,
        tile_size,
        on_tile=phase_callback("Rasterizing retina ROI mask"),
    )
    _write_valid_roi(
        paths,
        (document.image_height, document.image_width),
        tile_size,
        on_tile=phase_callback("Building valid ROI mask"),
    )
    return paths

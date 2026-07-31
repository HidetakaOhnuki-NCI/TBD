from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Literal

from .io import discover_ch02_files, read_image_info

AnnotationStatus = Literal["not_started", "draft", "complete"]


@dataclass
class ProjectImage:
    image_id: str
    name: str
    path: str
    height: int
    width: int
    source_dtype: str
    size: int
    mtime_ns: int
    selected: bool = True
    annotation_status: AnnotationStatus = "not_started"
    retina_group: str | None = None
    source_names: list[str] = field(default_factory=list)


@dataclass
class AnnotationProject:
    input_dir: str
    project_dir: str
    images: list[ProjectImage]
    schema_version: int = 1

    @property
    def manifest_path(self) -> Path:
        return Path(self.project_dir) / "project.json"

    def image(self, image_id: str) -> ProjectImage:
        for item in self.images:
            if item.image_id == image_id:
                return item
        raise KeyError(f"unknown image_id: {image_id}")


def _image_id(path: Path) -> str:
    return hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]


def _new_project(input_dir: Path, project_dir: Path) -> AnnotationProject:
    images: list[ProjectImage] = []
    for path in discover_ch02_files(input_dir):
        info = read_image_info(path, fallback_pixel_size_um=0.361103)
        if info.dtype not in {"uint8", "uint16"}:
            raise TypeError(f"analysis TIFF must be uint8 or uint16, got {info.dtype}: {path.name}")
        stat = path.stat()
        images.append(
            ProjectImage(
                image_id=_image_id(path),
                name=path.name,
                path=str(path.resolve()),
                height=info.height,
                width=info.width,
                source_dtype=info.dtype,
                size=int(stat.st_size),
                mtime_ns=int(stat.st_mtime_ns),
            )
        )
    return AnnotationProject(
        input_dir=str(input_dir.resolve()),
        project_dir=str(project_dir.resolve()),
        images=images,
    )


def _load_project(path: Path) -> AnnotationProject:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported project schema: {payload.get('schema_version')}")
    images = [ProjectImage(**item) for item in payload["images"]]
    return AnnotationProject(
        input_dir=payload["input_dir"],
        project_dir=payload["project_dir"],
        images=images,
        schema_version=payload["schema_version"],
    )


def create_or_load_project(
    input_dir: Path | str,
    project_dir: Path | str,
) -> AnnotationProject:
    source = Path(input_dir)
    destination = Path(project_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "project.json"
    if manifest.exists():
        return _load_project(manifest)
    project = _new_project(source, destination)
    save_project(project)
    return project


def load_project(project_dir: Path | str) -> AnnotationProject:
    manifest = Path(project_dir) / "project.json"
    if not manifest.exists():
        raise FileNotFoundError(f"project manifest not found: {manifest}")
    return _load_project(manifest)


def save_project(project: AnnotationProject) -> None:
    destination = project.manifest_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": project.schema_version,
        "input_dir": project.input_dir,
        "project_dir": project.project_dir,
        "images": [asdict(item) for item in project.images],
    }
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(destination)


def set_selection(project: AnnotationProject, image_id: str, selected: bool) -> None:
    project.image(image_id).selected = bool(selected)


def set_annotation_status(
    project: AnnotationProject,
    image_id: str,
    status: AnnotationStatus,
) -> None:
    if status not in {"not_started", "draft", "complete"}:
        raise ValueError(f"invalid annotation status: {status}")
    project.image(image_id).annotation_status = status


def all_selected_complete(project: AnnotationProject) -> bool:
    selected = [item for item in project.images if item.selected]
    return bool(selected) and all(item.annotation_status == "complete" for item in selected)


def validate_project_inputs(project: AnnotationProject) -> None:
    for item in project.images:
        path = Path(item.path)
        if not path.exists():
            raise ValueError(f"input changed since project creation: missing {item.name}")
        stat = path.stat()
        info = read_image_info(path, fallback_pixel_size_um=0.361103)
        identity = (
            info.height,
            info.width,
            info.dtype,
            int(stat.st_size),
            int(stat.st_mtime_ns),
        )
        expected = (
            item.height,
            item.width,
            item.source_dtype,
            item.size,
            item.mtime_ns,
        )
        if identity != expected:
            raise ValueError(f"input changed since project creation: {item.name}")

"""Validated annotation metadata for one retinal image."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Annotation:
    image: str
    center_x: int
    center_y: int
    retina_r: int
    px_per_mm: float | None
    group: str
    documentation_only: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "Annotation":
        required = ("image", "center_x", "center_y", "retina_r", "group")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Missing annotation fields: {', '.join(missing)}")
        calibration = data.get("px_per_mm")
        return cls(
            image=str(data["image"]),
            center_x=int(data["center_x"]),
            center_y=int(data["center_y"]),
            retina_r=int(data["retina_r"]),
            px_per_mm=None if calibration is None else float(calibration),
            group=str(data["group"]),
            documentation_only=bool(data.get("documentation_only", False)),
        )

    def validate(self, width: int, height: int) -> None:
        if not self.image or self.image != self.image.strip():
            raise ValueError("Annotation image name must be non-empty and trimmed")
        if not self.group or self.group != self.group.strip():
            raise ValueError("Annotation group must be non-empty and trimmed")
        if not (0 <= self.center_x < width and 0 <= self.center_y < height):
            raise ValueError("Optic-nerve center is outside the image")
        if self.retina_r <= 0:
            raise ValueError("Retinal radius must be positive")
        if self.px_per_mm is not None and self.px_per_mm <= 0:
            raise ValueError("Pixels-per-millimeter calibration must be positive")

    def scaled(self, factor: float, image_name: str) -> "Annotation":
        if factor <= 0:
            raise ValueError("Scale factor must be positive")
        return Annotation(
            image=image_name,
            center_x=int(round(self.center_x * factor)),
            center_y=int(round(self.center_y * factor)),
            retina_r=max(1, int(round(self.retina_r * factor))),
            px_per_mm=None if self.px_per_mm is None else self.px_per_mm * factor,
            group=self.group,
            documentation_only=self.documentation_only,
        )

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


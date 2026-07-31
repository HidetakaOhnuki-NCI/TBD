from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np
import tifffile


_CHANNEL_RE = re.compile(
    r"^(?P<base>.+?)(?:_z(?P<z>\d+))?_ch(?P<channel>00|01|02)\.tif$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SourceFingerprint:
    path: str
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class PhysicalCalibration:
    xy_um: float
    z_um: float | None
    z_origin_um: float | None


@dataclass(frozen=True)
class StackPlane:
    z_index: int
    ch00: Path
    ch01: Path
    ch02: Path
    width: int
    height: int
    dtype: str
    fingerprints: tuple[SourceFingerprint, SourceFingerprint, SourceFingerprint]


@dataclass(frozen=True)
class RetinaStack:
    stack_id: str
    planes: tuple[StackPlane, ...]
    calibration: PhysicalCalibration
    metadata_path: Path
    metadata_fingerprint: SourceFingerprint


def _fingerprint(path: Path) -> SourceFingerprint:
    stat = path.stat()
    return SourceFingerprint(str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))


def _to_um(value: str, unit: str) -> float:
    numeric = float(value.replace(",", ""))
    normalized = unit.strip().lower()
    if normalized == "m":
        return numeric * 1_000_000.0
    if normalized == "nm":
        return numeric / 1_000.0
    # Unicode micro signs, ASCII ``um``, and mojibake forms retain a final m.
    if normalized == "um" or normalized.endswith("m"):
        return numeric
    raise ValueError(f"unsupported physical unit: {unit}")


def _parse_calibration(path: Path, plane_count: int) -> PhysicalCalibration:
    root = ET.parse(path).getroot()
    dimensions: dict[str, ET.Element] = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] == "DimensionDescription":
            dimensions[str(element.attrib.get("DimID", "")).upper()] = element
    x = dimensions.get("X")
    if x is None:
        x = dimensions.get("1")
    y = dimensions.get("Y")
    if y is None:
        y = dimensions.get("2")
    if x is None or y is None:
        raise ValueError(f"metadata has no X/Y calibration: {path.name}")
    x_um = _to_um(x.attrib["Voxel"], x.attrib.get("Unit", "um"))
    y_um = _to_um(y.attrib["Voxel"], y.attrib.get("Unit", "um"))
    if not np.isclose(x_um, y_um, rtol=0.01):
        raise ValueError(f"anisotropic XY calibration is not supported: {path.name}")
    z = dimensions.get("Z")
    if z is None:
        z = dimensions.get("3")
    if plane_count > 1 and z is None:
        raise ValueError(f"metadata has no Z calibration for a multi-plane stack: {path.name}")
    if z is None:
        return PhysicalCalibration(float((x_um + y_um) / 2), None, None)
    z_unit = z.attrib.get("Unit", "um")
    z_um = _to_um(z.attrib["Voxel"], z_unit)
    origin = z.attrib.get("Origin")
    origin_um = None if origin is None else _to_um(
        origin, z.attrib.get("UnitOrigin", z_unit)
    )
    return PhysicalCalibration(float((x_um + y_um) / 2), z_um, origin_um)


def _metadata_path(metadata_dir: Path, stack_id: str) -> Path:
    exact = metadata_dir / f"{stack_id}_Properties.xml"
    if exact.is_file():
        return exact
    candidates = sorted(metadata_dir.glob(f"{stack_id}*_Properties.xml"))
    if len(candidates) != 1:
        raise ValueError(f"expected one Leica metadata file for {stack_id}; found {len(candidates)}")
    return candidates[0]


def discover_retina_stacks(
    input_dir: Path | str,
    metadata_dir: Path | str,
    selected_ch02_names: Iterable[str] | None = None,
) -> list[RetinaStack]:
    root = Path(input_dir)
    metadata_root = Path(metadata_dir)
    selected_planes: set[tuple[str, int]] | None = None
    if selected_ch02_names is not None:
        selected_planes = set()
        for name in selected_ch02_names:
            match = _CHANNEL_RE.match(Path(name).name)
            if match is not None and match.group("channel") == "02":
                selected_planes.add((match.group("base"), int(match.group("z") or 0)))
    grouped: dict[str, dict[int, dict[str, Path]]] = {}
    for path in root.iterdir():
        if not path.is_file():
            continue
        match = _CHANNEL_RE.match(path.name)
        if match is None:
            continue
        base = match.group("base")
        z_index = int(match.group("z") or 0)
        if selected_planes is not None and (base, z_index) not in selected_planes:
            continue
        grouped.setdefault(base, {}).setdefault(z_index, {})[match.group("channel")] = path
    stacks: list[RetinaStack] = []
    for stack_id in sorted(grouped, key=str.lower):
        planes: list[StackPlane] = []
        for z_index, channels in sorted(grouped[stack_id].items()):
            for channel in ("00", "01", "02"):
                if channel not in channels:
                    raise ValueError(f"missing ch{channel} for {stack_id} z{z_index:02d}")
            infos = []
            for channel in ("00", "01", "02"):
                with tifffile.TiffFile(channels[channel]) as tif:
                    infos.append((tuple(tif.series[0].shape), np.dtype(tif.series[0].dtype)))
            if len({shape for shape, _ in infos}) != 1:
                raise ValueError(f"channel dimensions do not match for {stack_id} z{z_index:02d}")
            shape, dtype = infos[0]
            if len(shape) != 2 or dtype not in {np.dtype(np.uint8), np.dtype(np.uint16)}:
                raise ValueError(f"expected 2D uint8/uint16 channels for {stack_id} z{z_index:02d}")
            planes.append(
                StackPlane(
                    z_index=z_index,
                    ch00=channels["00"],
                    ch01=channels["01"],
                    ch02=channels["02"],
                    width=int(shape[1]),
                    height=int(shape[0]),
                    dtype=str(dtype),
                    fingerprints=tuple(_fingerprint(channels[c]) for c in ("00", "01", "02")),
                )
            )
        metadata_path = _metadata_path(metadata_root, stack_id)
        calibration = _parse_calibration(metadata_path, len(planes))
        stacks.append(
            RetinaStack(
                stack_id=stack_id,
                planes=tuple(planes),
                calibration=calibration,
                metadata_path=metadata_path,
                metadata_fingerprint=_fingerprint(metadata_path),
            )
        )
    if not stacks:
        raise ValueError(f"no matched ch00/ch01/ch02 Retina stacks found in {root}")
    return stacks

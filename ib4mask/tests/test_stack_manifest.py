from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from ib4mask.stack_manifest import discover_retina_stacks


def _write_channels(root: Path, prefix: str, shape=(8, 9)) -> None:
    for channel in ("00", "01", "02"):
        tifffile.imwrite(root / f"{prefix}_ch{channel}.tif", np.zeros(shape, np.uint16))


def test_discovers_multiz_channels_and_parses_leica_physical_calibration(tmp_path):
    inputs = tmp_path / "inputs"
    metadata = tmp_path / "MetaData"
    inputs.mkdir()
    metadata.mkdir()
    _write_channels(inputs, "mouse_R1_Merged_z00")
    _write_channels(inputs, "mouse_R1_Merged_z01")
    (metadata / "mouse_R1_Merged_Properties.xml").write_text(
        '<Data><Dimensions>'
        '<DimensionDescription DimID="X" NumberOfElements="9" Voxel="0.361" Unit="µm" />'
        '<DimensionDescription DimID="Y" NumberOfElements="8" Voxel="0.361" Unit="µm" />'
        '<DimensionDescription DimID="Z" NumberOfElements="2" Origin="-2.0" Voxel="1.377" Unit="µm" />'
        '</Dimensions></Data>',
        encoding="utf-8",
    )

    stacks = discover_retina_stacks(inputs, metadata)

    assert len(stacks) == 1
    stack = stacks[0]
    assert stack.stack_id == "mouse_R1_Merged"
    assert [plane.z_index for plane in stack.planes] == [0, 1]
    assert stack.planes[0].ch00.name.endswith("z00_ch00.tif")
    assert stack.planes[0].ch01.name.endswith("z00_ch01.tif")
    assert stack.planes[0].ch02.name.endswith("z00_ch02.tif")
    assert stack.calibration.xy_um == pytest.approx(0.361)
    assert stack.calibration.z_um == pytest.approx(1.377)
    assert stack.calibration.z_origin_um == pytest.approx(-2.0)


def test_single_plane_falls_back_to_2d_and_missing_channel_is_rejected(tmp_path):
    inputs = tmp_path / "inputs"
    metadata = tmp_path / "MetaData"
    inputs.mkdir()
    metadata.mkdir()
    _write_channels(inputs, "single_Merged")
    (metadata / "single_Merged_Properties.xml").write_text(
        '<Data><Dimensions>'
        '<DimensionDescription DimID="X" NumberOfElements="9" Voxel="3.61e-7" Unit="m" />'
        '<DimensionDescription DimID="Y" NumberOfElements="8" Voxel="3.61e-7" Unit="m" />'
        '</Dimensions></Data>',
        encoding="utf-8",
    )
    stacks = discover_retina_stacks(inputs, metadata)
    assert len(stacks[0].planes) == 1
    assert stacks[0].calibration.xy_um == pytest.approx(0.361)
    assert stacks[0].calibration.z_um is None

    (inputs / "single_Merged_ch01.tif").unlink()
    with pytest.raises(ValueError, match="missing ch01"):
        discover_retina_stacks(inputs, metadata)

from pathlib import Path

import numpy as np
import pytest
import tifffile

from ib4mask.config import MaskConfig, validate_config
from ib4mask.io import discover_ch02_files, output_paths, read_image_info


def test_discover_ch02_files_is_case_insensitive_and_sorted(tmp_path: Path) -> None:
    for name in ["b_ch02.TIF", "a_ch02.tif", "a_ch01.tif"]:
        (tmp_path / name).touch()

    assert [p.name for p in discover_ch02_files(tmp_path)] == [
        "a_ch02.tif",
        "b_ch02.TIF",
    ]


def test_output_paths_replace_only_terminal_channel_token(tmp_path: Path) -> None:
    source = tmp_path / "sample_ch02_note_z00_ch02.tif"

    paths = output_paths(source, tmp_path / "out")

    assert paths.mask.name == "sample_ch02_note_z00_IB4_mask.tif"
    assert paths.overlay.name == "sample_ch02_note_z00_QC_overlay.tif"
    assert paths.artifact.name == "sample_ch02_note_z00_artifact_mask.tif"
    assert paths.gmm.name == "sample_ch02_note_z00_GMM.json"


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        validate_config(MaskConfig(tile_size=256, overlap=256))


def test_invalid_gmm_percentile_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="GMM clip percentiles"):
        validate_config(
            MaskConfig(
                gmm_clip_low_percentile=99.0,
                gmm_clip_high_percentile=1.0,
            )
        )


def test_default_gmm_does_not_log_compress_fluorescence() -> None:
    assert MaskConfig().gmm_use_log is False


def test_read_image_info_uses_fallback_pixel_size(tmp_path: Path) -> None:
    source = tmp_path / "sample_ch02.tif"
    tifffile.imwrite(source, np.zeros((12, 9), dtype=np.uint16))

    info = read_image_info(source, fallback_pixel_size_um=0.361103)

    assert (info.height, info.width) == (12, 9)
    assert info.dtype == "uint16"
    assert info.pixel_size_um == pytest.approx(0.361103)


def test_read_image_info_rejects_rgb(tmp_path: Path) -> None:
    source = tmp_path / "rgb_ch02.tif"
    tifffile.imwrite(source, np.zeros((12, 9, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="2D grayscale"):
        read_image_info(source, fallback_pixel_size_um=0.361103)

from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import tifffile

from ib4mask.cli import main
from ib4mask.config import MaskConfig
from ib4mask.pipeline import estimate_safe_workers, merge_metrics, process_one, run_batch


def write_synthetic_tiff(path: Path, seed: int = 1) -> Path:
    rng = np.random.default_rng(seed)
    image = np.empty((96, 120), dtype=np.uint16)
    image[:, :72] = np.clip(rng.normal(20, 3, (96, 72)), 0, None)
    image[:, 72:108] = np.clip(rng.normal(180, 18, (96, 36)), 0, None)
    image[:, 108:] = np.clip(rng.normal(900, 50, (96, 12)), 0, None)
    tifffile.imwrite(path, image)
    return path


def small_config() -> MaskConfig:
    return MaskConfig(
        tile_size=64,
        overlap=8,
        preview_target_um=0.361103,
        gmm_fit_sample_size=5_000,
        max_workers=1,
    )


def test_worker_cap_respects_ram_and_request(tmp_path: Path) -> None:
    sources = [write_synthetic_tiff(tmp_path / f"{i}_ch02.tif", i) for i in range(3)]

    workers = estimate_safe_workers(sources, requested=8, available_ram=3_000_000_000)

    assert workers == 1


def test_merge_metrics_preserves_full_resolution_counts() -> None:
    merged = merge_metrics(
        {"debris_pixels": 1200, "mask_pixels": 5000},
        {"debris_pixels": 12, "debris_components": 2},
    )

    assert merged["debris_pixels"] == 1200
    assert merged["preview_debris_pixels"] == 12
    assert merged["preview_debris_components"] == 2


def test_process_one_creates_outputs_without_modifying_source(tmp_path: Path) -> None:
    source = write_synthetic_tiff(tmp_path / "sample_z00_ch02.tif")
    before = (source.stat().st_size, source.stat().st_mtime_ns)

    row = process_one(source, tmp_path / "out", small_config(), overwrite=False)

    assert row["error"] == ""
    assert (tmp_path / "out" / "sample_z00_IB4_mask.tif").exists()
    assert (tmp_path / "out" / "sample_z00_artifact_mask.tif").exists()
    assert (tmp_path / "out" / "sample_z00_QC_overlay.tif").exists()
    assert (tmp_path / "out" / "sample_z00_GMM.json").exists()
    assert before == (source.stat().st_size, source.stat().st_mtime_ns)


def test_one_bad_image_does_not_stop_batch(tmp_path: Path) -> None:
    write_synthetic_tiff(tmp_path / "good_ch02.tif")
    (tmp_path / "bad_ch02.tif").write_bytes(b"not a tiff")

    rows = run_batch(tmp_path, tmp_path / "out", small_config(), overwrite=False)

    assert len(rows) == 2
    assert sum(bool(row["error"]) for row in rows) == 1
    assert (tmp_path / "out" / "QC_summary.csv").exists()


def test_cli_creates_expected_outputs(tmp_path: Path) -> None:
    write_synthetic_tiff(tmp_path / "sample_z00_ch02.tif")

    exit_code = main(
        [
            "legacy-auto",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
            "--workers",
            "1",
            "--tile-size",
            "64",
            "--overlap",
            "8",
            "--preview-target-um",
            "0.361103",
            "--gmm-fit-sample-size",
            "5000",
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "out" / "sample_z00_IB4_mask.tif").exists()
    assert (tmp_path / "out" / "run_config.json").exists()


def test_root_script_help_works_without_pythonpath() -> None:
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    completed = subprocess.run(
        [sys.executable, str(root / "ib4_mask.py"), "--help"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Manually annotate retina/debris" in completed.stdout
    assert "annotate" in completed.stdout
    assert "analyze" in completed.stdout

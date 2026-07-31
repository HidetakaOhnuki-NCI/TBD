from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from ib4mask.nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestValidationError,
    NucleusRunManifest,
    NucleusTask,
    load_manifest,
    manifest_hash,
    resolve_run_path,
    write_manifest,
)
from ib4mask.nucleus_pipeline import CandidatePipelineConfig


def sample_manifest(**changes: object) -> NucleusRunManifest:
    task = NucleusTask(
        index=0,
        retina_id="retina-001",
        plane_z=(0, 1),
        ch00=("retina-001_z00_ch00.tif", "retina-001_z01_ch00.tif"),
        ch01=("retina-001_z00_ch01.tif", "retina-001_z01_ch01.tif"),
        ch02=("retina-001_z00_ch02.tif", "retina-001_z01_ch02.tif"),
        metadata="retina-001_Properties.xml",
        valid_roi=("annotations/retina-001_z00_valid.tif", "annotations/retina-001_z01_valid.tif"),
        ib4_mask=("results/retina-001_z00_mask.tif", "results/retina-001_z01_mask.tif"),
        input_fingerprints=(
            {"path": "retina-001_z00_ch00.tif", "size": 100, "mtime_ns": 1},
            {"path": "retina-001_z00_ch01.tif", "size": 101, "mtime_ns": 2},
        ),
    )
    values: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "package_version": "0.2.0",
        "created_at": "2026-07-15T00:00:00Z",
        "input_root": "../hpc_input/images",
        "metadata_root": "../hpc_input/metadata",
        "project_inputs_root": "project_inputs",
        "run_dir": ".",
        "config": asdict(CandidatePipelineConfig()),
        "config_hash": "config-sha256",
        "tasks": (task,),
    }
    values.update(changes)
    return NucleusRunManifest(**values)


def test_manifest_round_trip_uses_relative_posix_paths(tmp_path: Path):
    manifest = sample_manifest(input_root="../hpc_input/images")
    path = tmp_path / "run" / "manifest.json"
    write_manifest(path, manifest)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["input_root"] == "../hpc_input/images"
    assert ":\\" not in path.read_text(encoding="utf-8")
    assert load_manifest(path) == manifest


def test_resolve_run_path_uses_manifest_directory(tmp_path: Path):
    manifest_path = tmp_path / "run" / "manifest.json"
    assert resolve_run_path(manifest_path, "../inputs/images") == (tmp_path / "inputs" / "images").resolve()


def test_manifest_hash_ignores_creation_timestamp():
    first = sample_manifest(created_at="2026-07-15T00:00:00Z")
    second = replace(first, created_at="2026-07-16T00:00:00Z")
    assert manifest_hash(first) == manifest_hash(second)


def test_manifest_hash_is_canonical_for_nested_mapping_order():
    first = sample_manifest(config={"outer": {"alpha": 1, "beta": 2}})
    second = sample_manifest(config={"outer": {"beta": 2, "alpha": 1}})
    assert manifest_hash(first) == manifest_hash(second)


@pytest.mark.parametrize(
    ("manifest", "field"),
    [
        (
            sample_manifest(tasks=(sample_manifest().tasks[0], replace(sample_manifest().tasks[0], retina_id="retina-002"))),
            "tasks.index",
        ),
        (
            sample_manifest(tasks=(sample_manifest().tasks[0], replace(sample_manifest().tasks[0], index=1))),
            "tasks.retina_id",
        ),
        (sample_manifest(input_root="/absolute/images"), "input_root"),
        (
            sample_manifest(tasks=(replace(sample_manifest().tasks[0], ch00=("../escape.tif",)),)),
            "tasks.ch00",
        ),
        (sample_manifest(schema_version=MANIFEST_SCHEMA_VERSION + 1), "schema_version"),
    ],
)
def test_invalid_manifest_names_offending_field(manifest: NucleusRunManifest, field: str):
    with pytest.raises(ManifestValidationError, match=field.replace(".", r"\.")):
        write_manifest(Path("manifest.json"), manifest)


@pytest.mark.parametrize(
    "retina_id",
    ["Retina 1, region #2 (left).v1", "retina-1", "retina_1"],
)
def test_manifest_allows_safe_cross_platform_retina_ids(tmp_path: Path, retina_id: str):
    task = replace(sample_manifest().tasks[0], retina_id=retina_id)
    write_manifest(tmp_path / "manifest.json", sample_manifest(tasks=(task,)))


@pytest.mark.parametrize(
    "retina_id",
    [
        "", ".", "..", "../escape", "sub/escape", r"sub\escape",
        r"C:\escape", r"\\server\share", "bad:name", "bad*name", "bad?name",
        'bad"name', "bad<name", "bad>name", "bad|name", "bad\x00name",
        "trailing.", "trailing ", "CON", "con.txt", "PRN", "AUX", "NUL",
        "COM1", "com9.log", "LPT1", "lpt9.data", "CLOCK$",
    ],
)
def test_manifest_rejects_unsafe_retina_ids(tmp_path: Path, retina_id: str):
    task = replace(sample_manifest().tasks[0], retina_id=retina_id)
    with pytest.raises(ManifestValidationError, match=r"tasks\.retina_id"):
        write_manifest(tmp_path / "manifest.json", sample_manifest(tasks=(task,)))


def test_manifest_rejects_non_string_retina_id(tmp_path: Path):
    task = replace(sample_manifest().tasks[0], retina_id=123)  # type: ignore[arg-type]
    with pytest.raises(ManifestValidationError, match=r"tasks\.retina_id"):
        write_manifest(tmp_path / "manifest.json", sample_manifest(tasks=(task,)))

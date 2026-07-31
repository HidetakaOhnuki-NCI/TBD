from __future__ import annotations

from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path

from ib4mask import __version__
from ib4mask.nucleus_finalize import FINAL_BUNDLE_SCHEMA_VERSION
from ib4mask.nucleus_manifest import (
    MANIFEST_SCHEMA_VERSION,
    NucleusRunManifest,
    NucleusTask,
    manifest_hash,
    write_manifest,
)


def _ready_bundle(root: Path) -> Path:
    bundle = root / "endothelial_nuclei"
    task = NucleusTask(
        index=0,
        retina_id="retina_001",
        plane_z=(3,),
        ch00=("retina_001_z03_ch00.tif",),
        ch01=("retina_001_z03_ch01.tif",),
        ch02=("retina_001_z03_ch02.tif",),
        metadata="retina_001_Properties.xml",
        valid_roi=("annotations/retina_001_z03_valid_roi_mask.tif",),
        ib4_mask=("results/retina_001_z03_IB4_mask.tif",),
        input_fingerprints=(),
    )
    config = {"gmm_components": 3}
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = NucleusRunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        package_version=__version__,
        created_at="2026-01-01T00:00:00Z",
        input_root="../input",
        metadata_root="../metadata",
        project_inputs_root="../project",
        run_dir=".",
        config=config,
        config_hash=config_hash,
        tasks=(task,),
    )
    current_hash = manifest_hash(manifest)
    (bundle / "candidates").mkdir(parents=True)
    (bundle / "masks" / task.retina_id).mkdir(parents=True)
    (bundle / "qc" / task.retina_id).mkdir(parents=True)
    (bundle / "provenance").mkdir()
    (bundle / "candidates" / "nuclei_features.csv").write_text(
        "retina_id,nucleus_id\nretina_001,1\n", encoding="utf-8"
    )
    for name in (
        f"{task.retina_id}_smooth_IB4_cytoplasm_mask.tif",
        f"{task.retina_id}_nuclei_labels.tif",
        f"{task.retina_id}_DAPI_nuclear_support.tif",
    ):
        (bundle / "masks" / task.retina_id / name).write_bytes(b"mask")
    for name in (f"{task.retina_id}_nuclei_projection.png", f"{task.retina_id}_nuclei_z00.png"):
        (bundle / "qc" / task.retina_id / name).write_bytes(b"qc")
    project = {
        "schema_version": FINAL_BUNDLE_SCHEMA_VERSION,
        "manifest_hash": current_hash,
        "config_hash": config_hash,
        "candidates": "candidates/nuclei_features.csv",
        "masks": "masks",
        "qc": "qc",
        "retinas": [task.retina_id],
    }
    ready = {
        "schema_version": FINAL_BUNDLE_SCHEMA_VERSION,
        "manifest_hash": current_hash,
        "config_hash": config_hash,
        "task_count": 1,
        "nucleus_count": 1,
    }
    (bundle / "project.json").write_text(json.dumps(project), encoding="utf-8")
    (bundle / "READY").write_text(json.dumps(ready), encoding="utf-8")
    write_manifest(bundle / "provenance" / "manifest.json", manifest)
    (bundle / "provenance" / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    (bundle / "provenance" / "task_checksums.json").write_text("{}", encoding="utf-8")
    (bundle / "provenance" / "environment.json").write_text("{}", encoding="utf-8")
    return bundle


def test_bundle_readiness_states(tmp_path):
    from ib4mask.nucleus_readiness import inspect_nucleus_bundle

    assert inspect_nucleus_bundle(tmp_path / "missing").state == "not_found"
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "finalize_report.json").write_text("{}", encoding="utf-8")
    assert inspect_nucleus_bundle(partial).state == "partial"

    bundle = _ready_bundle(tmp_path)
    result = inspect_nucleus_bundle(bundle)
    assert result.state == "ready"
    assert result.manifest_hash
    assert result.failed_retinas == ()


def test_bundle_with_ready_marker_but_wrong_schema_is_incompatible(tmp_path):
    from ib4mask.nucleus_readiness import inspect_nucleus_bundle

    bundle = _ready_bundle(tmp_path)
    payload = json.loads((bundle / "READY").read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    (bundle / "READY").write_text(json.dumps(payload), encoding="utf-8")
    assert inspect_nucleus_bundle(bundle).state == "incompatible"


def test_bundle_missing_referenced_retina_artifact_is_incompatible(tmp_path):
    from ib4mask.nucleus_readiness import inspect_nucleus_bundle

    bundle = _ready_bundle(tmp_path)
    (bundle / "qc" / "retina_001" / "retina_001_nuclei_z00.png").unlink()
    result = inspect_nucleus_bundle(bundle)
    assert result.state == "incompatible"
    assert result.failed_retinas == ("retina_001",)


def test_bundle_hash_disagreement_is_incompatible(tmp_path):
    from ib4mask.nucleus_readiness import inspect_nucleus_bundle

    bundle = _ready_bundle(tmp_path)
    payload = json.loads((bundle / "project.json").read_text(encoding="utf-8"))
    payload["manifest_hash"] = "wrong"
    (bundle / "project.json").write_text(json.dumps(payload), encoding="utf-8")
    assert inspect_nucleus_bundle(bundle).state == "incompatible"


def test_browser_assets_and_server_have_no_preparation_control():
    from ib4mask.webapp import create_server, static_asset

    assert 'id="prepare-nuclei"' not in static_asset("index.html").decode()
    assert "/api/nuclei-prepare" not in static_asset("app.js").decode()
    assert "nucleus_prepare_callback" not in inspect.signature(create_server).parameters


def test_bundle_check_cli_returns_readiness_json(tmp_path, capsys):
    from ib4mask import cli

    bundle = _ready_bundle(tmp_path)
    assert cli._run_manual(["nuclei-bundle-check", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "ready"

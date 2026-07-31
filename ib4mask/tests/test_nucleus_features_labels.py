from __future__ import annotations

import json

import numpy as np
import pytest

from ib4mask.nuclei import LinkedNuclei, LinkedNucleus
from ib4mask.nucleus_features import extract_nucleus_features, validate_feature_schema
from ib4mask.nucleus_labels import (
    NucleusLabelEvent,
    clear_label,
    load_current_labels,
    save_label,
)
from ib4mask.stack_manifest import PhysicalCalibration


def _linked() -> LinkedNuclei:
    labels = np.zeros((2, 12, 12), np.int32)
    labels[:, 4:8, 4:8] = 1
    obj = LinkedNucleus(1, 0, 1, 32, 0.5, 5.5, 5.5)
    return LinkedNuclei(labels, (obj,))


def test_features_include_ib4_contact_distance_and_z_but_no_leakage():
    linked = _linked()
    dapi = np.zeros_like(linked.labels, float)
    dapi[linked.labels == 1] = 0.9
    ib4 = np.zeros_like(dapi)
    ib4[:, 3:9, 3:9] = 0.8
    skeleton = np.zeros_like(linked.labels, bool)
    skeleton[:, 3, 3:9] = True
    rows = extract_nucleus_features(
        linked, dapi, ib4, skeleton, PhysicalCalibration(0.5, 1.5, 0.0), "retina-a"
    )
    assert rows[0]["retina_id"] == "retina-a"
    assert rows[0]["ib4_contact_fraction"] > 0
    assert rows[0]["dapi_probability_mean"] == pytest.approx(0.9)
    assert rows[0]["z_span"] == 2
    validate_feature_schema(rows[0].keys())
    with pytest.raises(ValueError, match="forbidden"):
        validate_feature_schema(["area_um2", "foxo1_mean"])
    with pytest.raises(ValueError, match="forbidden"):
        validate_feature_schema(["treatment_group"])


def test_tri_state_labels_are_atomic_audited_and_latest_user_label_wins(tmp_path):
    first = NucleusLabelEvent("retina-a", 1, "Uncertain", "user", "2026-07-15T12:00:00Z")
    second = NucleusLabelEvent("retina-a", 1, "Endothelial", "user", "2026-07-15T12:01:00Z")
    save_label(tmp_path, first)
    save_label(tmp_path, second)
    current = load_current_labels(tmp_path)
    assert current["retina-a:1"].label == "Endothelial"
    history = (tmp_path / "endothelial_nuclei" / "labels" / "label_history.jsonl").read_text().splitlines()
    assert len(history) == 2
    assert [json.loads(line)["label"] for line in history] == ["Uncertain", "Endothelial"]
    assert not list(tmp_path.rglob("*.tmp"))
    clear_label(tmp_path, "retina-a", 1, "2026-07-15T12:02:00Z")
    assert load_current_labels(tmp_path) == {}
    cleared = json.loads((tmp_path / "endothelial_nuclei" / "labels" / "label_history.jsonl").read_text().splitlines()[-1])
    assert cleared["action"] == "clear"


def test_invalid_label_is_rejected(tmp_path):
    event = NucleusLabelEvent("retina-a", 1, "Maybe", "user", "now")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid nucleus label"):
        save_label(tmp_path, event)

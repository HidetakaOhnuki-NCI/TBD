from __future__ import annotations

import json

import numpy as np

from ib4mask.nucleus_labels import NucleusLabelEvent
from ib4mask.nucleus_model import (
    grouped_splits,
    predict_nuclei,
    rank_for_review,
    train_nucleus_model,
    training_readiness,
)


def _training_data():
    rows = []
    labels = {}
    for index in range(42):
        retina = f"r{index % 3}"
        nucleus_id = index + 1
        positive = index < 21
        rows.append(
            {
                "retina_id": retina,
                "nucleus_id": nucleus_id,
                "dapi_probability_mean": 0.8 if positive else 0.2,
                "ib4_contact_fraction": 0.9 if positive else 0.1,
            }
        )
        labels[f"{retina}:{nucleus_id}"] = NucleusLabelEvent(
            retina, nucleus_id, "Endothelial" if positive else "Not endothelial", "user", "now"
        )
    return rows, labels


def test_readiness_requires_20_each_and_three_retinas():
    rows, labels = _training_data()
    assert training_readiness(labels).ready
    assert not training_readiness(dict(list(labels.items())[:39])).ready
    same_retina = {key: NucleusLabelEvent("one", value.nucleus_id, value.label, "user", "now") for key, value in labels.items()}
    assert not training_readiness(same_retina).ready


def test_grouped_splits_never_mix_a_retina_between_train_and_validation():
    groups = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    y = np.array([0, 1] * 15)
    for train, validation in grouped_splits(y, groups):
        assert set(groups[train]).isdisjoint(set(groups[validation]))


def test_model_is_versioned_deterministic_and_user_label_overrides(tmp_path):
    rows, labels = _training_data()
    first = train_nucleus_model(rows, labels, tmp_path)
    assert first.version == "model_v001"
    metadata = json.loads(first.metadata_path.read_text())
    assert metadata["random_state"] == 17
    assert metadata["class_counts"] == {"Endothelial": 21, "Not endothelial": 21}
    predictions = predict_nuclei(first, rows[:3], labels)
    assert predictions[0]["source"] == "user"
    assert predictions[0]["predicted_label"] == "Endothelial"
    second = train_nucleus_model(rows, labels, tmp_path)
    assert second.version == "model_v002"
    assert np.allclose(
        [v["probability_endothelial"] for v in predict_nuclei(first, rows, {})],
        [v["probability_endothelial"] for v in predict_nuclei(second, rows, {})],
    )


def test_review_ranking_is_uncertainty_first():
    rows = [
        {"probability_endothelial": 0.95, "retina_id": "a", "nucleus_id": 1},
        {"probability_endothelial": 0.51, "retina_id": "a", "nucleus_id": 2},
        {"probability_endothelial": 0.20, "retina_id": "a", "nucleus_id": 3},
    ]
    assert [r["nucleus_id"] for r in rank_for_review(rows)] == [2, 3, 1]


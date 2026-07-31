from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from .nucleus_features import validate_feature_schema
from .nucleus_labels import NucleusLabelEvent


@dataclass(frozen=True)
class Readiness:
    ready: bool
    endothelial_count: int
    not_endothelial_count: int
    retina_count: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ModelArtifact:
    version: str
    estimator: Any
    feature_names: tuple[str, ...]
    model_path: Path
    metadata_path: Path


def load_model_artifact(model_path: Path | str) -> ModelArtifact:
    path = Path(model_path)
    payload = joblib.load(path)
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"model metadata is missing: {metadata_path}")
    return ModelArtifact(
        path.stem,
        payload["estimator"],
        tuple(payload["feature_names"]),
        path,
        metadata_path,
    )


def training_readiness(labels: Mapping[str, NucleusLabelEvent]) -> Readiness:
    confirmed = [v for v in labels.values() if v.label != "Uncertain"]
    counts = Counter(v.label for v in confirmed)
    retinas = {v.retina_id for v in confirmed}
    reasons = []
    if counts["Endothelial"] < 20:
        reasons.append("at least 20 Endothelial labels are required")
    if counts["Not endothelial"] < 20:
        reasons.append("at least 20 Not endothelial labels are required")
    if len(retinas) < 3:
        reasons.append("labels from at least 3 Retinas are required")
    return Readiness(
        not reasons,
        counts["Endothelial"],
        counts["Not endothelial"],
        len(retinas),
        tuple(reasons),
    )


def grouped_splits(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    if unique_groups.size < 3:
        raise ValueError("grouped validation requires at least three Retinas")
    splitter = LeaveOneGroupOut() if unique_groups.size >= 5 else GroupKFold(n_splits=3)
    splits = list(splitter.split(np.zeros(y.size), y, groups))
    usable = [(train, test) for train, test in splits if np.unique(y[train]).size == 2]
    if not usable:
        raise ValueError("no grouped validation fold contains both training classes")
    return usable


def _matrix(rows: Sequence[Mapping[str, Any]], feature_names: Sequence[str] | None = None):
    if not rows:
        raise ValueError("feature rows are required")
    if feature_names is None:
        feature_names = sorted(
            name
            for name, value in rows[0].items()
            if name not in {"retina_id", "nucleus_id"} and isinstance(value, (int, float, np.number))
        )
    validate_feature_schema(feature_names)
    matrix = np.asarray([[float(row[name]) for name in feature_names] for row in rows], dtype=float)
    matrix[~np.isfinite(matrix)] = 0.0
    return matrix, tuple(feature_names)


def _next_version(model_dir: Path) -> tuple[str, str | None]:
    existing = []
    for path in model_dir.glob("model_v*.json"):
        match = re.fullmatch(r"model_v(\d+)\.json", path.name)
        if match:
            existing.append(int(match.group(1)))
    number = max(existing, default=0) + 1
    parent = f"model_v{number - 1:03d}" if number > 1 else None
    return f"model_v{number:03d}", parent


def _new_estimator() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=17,
        n_jobs=-1,
    )


def train_nucleus_model(
    features: Sequence[Mapping[str, Any]],
    labels: Mapping[str, NucleusLabelEvent],
    model_dir: Path | str,
) -> ModelArtifact:
    readiness = training_readiness(labels)
    if not readiness.ready:
        raise ValueError("model is not ready: " + "; ".join(readiness.reasons))
    training_rows = []
    training_labels = []
    groups = []
    for row in features:
        key = f"{row['retina_id']}:{int(row['nucleus_id'])}"
        event = labels.get(key)
        if event is None or event.label == "Uncertain":
            continue
        training_rows.append(row)
        training_labels.append(1 if event.label == "Endothelial" else 0)
        groups.append(str(row["retina_id"]))
    y = np.asarray(training_labels, dtype=np.uint8)
    group_array = np.asarray(groups)
    x, feature_names = _matrix(training_rows)
    split_metrics = []
    for train, validation in grouped_splits(y, group_array):
        estimator = _new_estimator().fit(x[train], y[train])
        probability = estimator.predict_proba(x[validation])[:, 1]
        prediction = probability >= 0.5
        fold = {
            "train_retinas": sorted(set(group_array[train])),
            "validation_retinas": sorted(set(group_array[validation])),
            "balanced_accuracy": float(balanced_accuracy_score(y[validation], prediction)),
            "roc_auc": None,
        }
        if np.unique(y[validation]).size == 2:
            fold["roc_auc"] = float(roc_auc_score(y[validation], probability))
        split_metrics.append(fold)
    estimator = _new_estimator().fit(x, y)
    destination = Path(model_dir)
    destination.mkdir(parents=True, exist_ok=True)
    version, parent = _next_version(destination)
    model_path = destination / f"{version}.joblib"
    metadata_path = destination / f"{version}.json"
    temporary_model = model_path.with_suffix(".joblib.tmp")
    joblib.dump({"estimator": estimator, "feature_names": feature_names}, temporary_model)
    temporary_model.replace(model_path)
    metadata = {
        "schema_version": 1,
        "version": version,
        "parent_model_version": parent,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_state": 17,
        "feature_names": list(feature_names),
        "class_counts": {
            "Endothelial": readiness.endothelial_count,
            "Not endothelial": readiness.not_endothelial_count,
        },
        "retina_count": readiness.retina_count,
        "grouped_validation": split_metrics,
        "probability_calibrated": False,
    }
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    return ModelArtifact(version, estimator, feature_names, model_path, metadata_path)


def predict_nuclei(
    model: ModelArtifact,
    features: Sequence[Mapping[str, Any]],
    user_labels: Mapping[str, NucleusLabelEvent],
) -> list[dict[str, Any]]:
    x, _ = _matrix(features, model.feature_names)
    probabilities = model.estimator.predict_proba(x)[:, 1]
    output = []
    for row, probability in zip(features, probabilities, strict=True):
        key = f"{row['retina_id']}:{int(row['nucleus_id'])}"
        event = user_labels.get(key)
        if event is not None:
            label = event.label
            source = "user"
            if label == "Endothelial":
                probability = 1.0
            elif label == "Not endothelial":
                probability = 0.0
        else:
            label = "Endothelial" if probability >= 0.5 else "Not endothelial"
            source = "model"
        output.append(
            {
                "retina_id": row["retina_id"],
                "nucleus_id": int(row["nucleus_id"]),
                "probability_endothelial": float(probability),
                "predicted_label": label,
                "source": source,
                "model_version": model.version,
            }
        )
    return output


def rank_for_review(predictions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (dict(row) for row in predictions),
        key=lambda row: (abs(float(row["probability_endothelial"]) - 0.5), str(row.get("retina_id")), int(row.get("nucleus_id", 0))),
    )

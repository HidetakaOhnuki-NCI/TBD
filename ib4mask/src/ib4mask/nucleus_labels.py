from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Literal


NucleusLabel = Literal["Endothelial", "Not endothelial", "Uncertain"]
_VALID_LABELS = {"Endothelial", "Not endothelial", "Uncertain"}


@dataclass(frozen=True)
class NucleusLabelEvent:
    retina_id: str
    nucleus_id: int
    label: NucleusLabel
    source: str
    timestamp: str
    model_version: str | None = None

    @property
    def key(self) -> str:
        return f"{self.retina_id}:{self.nucleus_id}"


def _paths(project_dir: Path | str) -> tuple[Path, Path]:
    root = Path(project_dir) / "endothelial_nuclei" / "labels"
    return root / "labels_current.json", root / "label_history.jsonl"


def load_current_labels(project_dir: Path | str) -> dict[str, NucleusLabelEvent]:
    current, _ = _paths(project_dir)
    if not current.exists():
        return {}
    payload = json.loads(current.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported nucleus-label schema")
    return {key: NucleusLabelEvent(**event) for key, event in payload.get("labels", {}).items()}


def save_label(project_dir: Path | str, event: NucleusLabelEvent) -> None:
    if event.label not in _VALID_LABELS:
        raise ValueError(f"invalid nucleus label: {event.label}")
    if not event.retina_id or event.nucleus_id < 1:
        raise ValueError("retina_id and positive nucleus_id are required")
    current_path, history_path = _paths(project_dir)
    current_path.parent.mkdir(parents=True, exist_ok=True)
    encoded_event = asdict(event)
    with history_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(encoded_event, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    labels = load_current_labels(project_dir)
    labels[event.key] = event
    payload = {
        "schema_version": 1,
        "labels": {key: asdict(value) for key, value in sorted(labels.items())},
    }
    temporary = current_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(current_path)


def clear_label(project_dir: Path | str, retina_id: str, nucleus_id: int, timestamp: str) -> None:
    current_path, history_path = _paths(project_dir)
    labels = load_current_labels(project_dir)
    key = f"{retina_id}:{nucleus_id}"
    if key not in labels:
        return
    with history_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                {"retina_id": retina_id, "nucleus_id": nucleus_id, "label": None, "source": "user", "timestamp": timestamp, "action": "clear"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    del labels[key]
    payload = {"schema_version": 1, "labels": {name: asdict(value) for name, value in sorted(labels.items())}}
    temporary = current_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(current_path)

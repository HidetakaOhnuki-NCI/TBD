import json
import re
import csv
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples"


def test_public_example_image_is_small_and_metadata_free():
    path = EXAMPLES / "example_retina_annotated.png"
    with Image.open(path) as image:
        assert max(image.size) == 1024
        assert image.info == {}
        assert image.mode in {"RGB", "RGBA"}


def test_public_annotation_is_neutral_and_documentation_only():
    data = json.loads((EXAMPLES / "example_annotation.json").read_text(encoding="utf-8"))

    assert data["image"] == "example_retina_annotated.png"
    assert data["group"] == "Example"
    assert data["documentation_only"] is True
    assert data["center_x"] >= 0 and data["center_y"] >= 0
    assert data["retina_r"] > 0 and data["px_per_mm"] > 0
    assert not re.search(r"(?:[A-Za-z]:\\|\\\\)", json.dumps(data))


def test_example_results_are_explicitly_illustrative_and_generic():
    with (EXAMPLES / "example_results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert {row["group"] for row in rows} == {"Example A", "Example B"}
    assert all(row["illustrative_only"] == "true" for row in rows)
    assert all(re.fullmatch(r"sample_[ab]_\d+", row["image"]) for row in rows)
    assert len(rows) == 60


def test_example_readme_marks_image_as_non_input_and_values_as_illustrative():
    text = (EXAMPLES / "README.md").read_text(encoding="utf-8").casefold()
    assert "documentation-only" in text
    assert "not an analysis input" in text
    assert "illustrative values" in text

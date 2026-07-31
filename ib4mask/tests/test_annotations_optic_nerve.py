import json

import pytest

from ib4mask.annotations import AnnotationDocument, load_annotation, save_annotation, validate_annotation


def _document(**overrides):
    values = {
        "image_id": "retina",
        "image_width": 100,
        "image_height": 80,
        "input_size": 123,
        "input_mtime_ns": 456,
        "strokes": [],
        "complete": True,
    }
    values.update(overrides)
    return AnnotationDocument(**values)


def test_schema_one_loads_without_optic_nerve_and_upgrades_for_resave(tmp_path):
    path = tmp_path / "annotation.json"
    path.write_text(
        json.dumps({
            "image_id": "retina",
            "image_width": 100,
            "image_height": 80,
            "input_size": 123,
            "input_mtime_ns": 456,
            "strokes": [],
            "complete": True,
            "schema_version": 1,
        }),
        encoding="utf-8",
    )
    document = load_annotation(path)
    assert document.optic_nerve is None
    assert document.schema_version == 2

    save_annotation(path, document)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["optic_nerve"] is None


def test_schema_two_round_trips_optic_nerve_point(tmp_path):
    path = tmp_path / "annotation.json"
    save_annotation(path, _document(optic_nerve=[41.5, 22.25]))
    loaded = load_annotation(path)
    assert loaded.schema_version == 2
    assert loaded.optic_nerve == [41.5, 22.25]


@pytest.mark.parametrize("point", [[float("nan"), 2], [-1, 2], [101, 2], [2, 81], [1]])
def test_optic_nerve_point_must_be_finite_xy_inside_image(point):
    with pytest.raises(ValueError, match="optic nerve"):
        validate_annotation(_document(optic_nerve=point))

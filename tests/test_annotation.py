import pytest

from retina_vessel_density.annotation import Annotation


def test_annotation_scales_all_spatial_values():
    annotation = Annotation.from_mapping(
        {
            "image": "source.png",
            "center_x": 80,
            "center_y": 60,
            "retina_r": 40,
            "px_per_mm": 20.0,
            "group": "Example",
        }
    )

    scaled = annotation.scaled(0.5, "example.png")

    assert scaled.image == "example.png"
    assert (scaled.center_x, scaled.center_y, scaled.retina_r) == (40, 30, 20)
    assert scaled.px_per_mm == pytest.approx(10.0)
    assert scaled.group == "Example"


@pytest.mark.parametrize(
    "changes",
    [
        {"center_x": -1},
        {"center_y": 100},
        {"retina_r": 0},
        {"px_per_mm": 0},
    ],
)
def test_annotation_rejects_invalid_geometry(changes):
    values = {
        "image": "example.png",
        "center_x": 5,
        "center_y": 5,
        "retina_r": 4,
        "px_per_mm": 10.0,
        "group": "Example",
    }
    values.update(changes)
    annotation = Annotation.from_mapping(values)

    with pytest.raises(ValueError):
        annotation.validate(width=10, height=10)


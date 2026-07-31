import numpy as np

from retina_vessel_density.analysis import (
    alpha_composite_black,
    annulus_masks,
    calculate_density,
    otsu_threshold,
)
from retina_vessel_density.annotation import Annotation


def test_alpha_is_composited_on_black():
    rgba = np.array([[[200, 100, 50, 128], [10, 20, 30, 255]]], dtype=np.uint8)

    rgb = alpha_composite_black(rgba)

    assert rgb.tolist() == [[[100, 50, 25], [10, 20, 30]]]


def test_otsu_threshold_separates_bimodal_values():
    channel = np.array([[10, 10], [200, 200]], dtype=np.uint8)
    assert otsu_threshold(channel) == 10


def test_annuli_are_disjoint_and_cover_the_annotated_disk():
    annotation = Annotation("example.png", 5, 5, 5, None, "Example", False)

    masks = annulus_masks((11, 11), annotation, zones=2)

    assert len(masks) == 2
    assert not np.any(masks[0] & masks[1])
    yy, xx = np.mgrid[0:11, 0:11]
    expected = np.sqrt((xx - 5) ** 2 + (yy - 5) ** 2) < 5
    assert np.array_equal(masks[0] | masks[1], expected)


def test_density_uses_tissue_pixels_when_they_cover_vessels():
    density, denominator = calculate_density(20, 40, 100)
    assert density == 50.0
    assert denominator == "blue"


def test_density_falls_back_to_zone_pixels_when_vessels_exceed_tissue():
    density, denominator = calculate_density(60, 40, 100)
    assert density == 60.0
    assert denominator == "zone_total"

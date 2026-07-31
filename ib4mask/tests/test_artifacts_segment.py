import numpy as np
from skimage.draw import disk, line

from ib4mask.artifacts import DEBRIS, IRIS, UNCERTAIN, resolve_debris_candidates
from ib4mask.config import MaskConfig
from ib4mask.gmm import BACKGROUND, DEBRIS_CANDIDATE, VESSEL
from ib4mask.preview import make_preview
from ib4mask.segment import artifact_block, combine_gmm_and_artifacts


def artifact_config() -> MaskConfig:
    return MaskConfig(
        pixel_size_um=1.45,
        preview_target_um=1.45,
        debris_min_radius_um=12.0,
        debris_min_area_um2=250.0,
        optic_disc_protection_um=30.0,
        peripheral_band_um=35.0,
    )


def test_high_gmm_class_long_vessel_is_restored_but_blob_removed() -> None:
    image = np.full((256, 256), 20, dtype=np.uint16)
    classes = np.full(image.shape, BACKGROUND, dtype=np.uint8)
    rr, cc = line(128, 20, 128, 235)
    for offset in range(-2, 3):
        image[rr + offset, cc] = 1200
        classes[rr + offset, cc] = DEBRIS_CANDIDATE
    br, bc = disk((60, 60), 22, shape=image.shape)
    image[br, bc] = 1200
    classes[br, bc] = DEBRIS_CANDIDATE
    tissue = np.ones(image.shape, dtype=bool)

    result = resolve_debris_candidates(
        make_preview(image, 1.45, artifact_config()),
        classes,
        tissue,
        artifact_config(),
    )

    assert np.mean(result.labels[br, bc] == DEBRIS) > 0.70
    assert np.mean(result.labels[126:131, 20:236] == DEBRIS) < 0.05


def test_mixed_middle_and_high_blob_uses_union_thickness() -> None:
    image = np.full((256, 256), 20, dtype=np.uint16)
    classes = np.full(image.shape, BACKGROUND, dtype=np.uint8)
    rr, cc = disk((60, 60), 24, shape=image.shape)
    image[rr, cc] = 500
    classes[rr, cc] = VESSEL
    mixed = ((rr + cc) % 4) == 0
    classes[rr[mixed], cc[mixed]] = DEBRIS_CANDIDATE
    config = artifact_config()

    result = resolve_debris_candidates(
        make_preview(image, 1.45, config),
        classes,
        np.ones(image.shape, dtype=bool),
        config,
    )

    assert np.mean(result.labels[rr, cc] == DEBRIS) > 0.55


def test_peripheral_thick_band_is_iris() -> None:
    image = np.full((220, 220), 20, dtype=np.uint16)
    classes = np.full(image.shape, BACKGROUND, dtype=np.uint8)
    image[:18, 25:195] = 1000
    classes[:18, 25:195] = DEBRIS_CANDIDATE
    tissue = np.ones(image.shape, dtype=bool)

    result = resolve_debris_candidates(
        make_preview(image, 1.45, artifact_config()),
        classes,
        tissue,
        artifact_config(),
    )

    assert np.mean(result.labels[:18, 25:195] == IRIS) > 0.70


def test_central_thick_candidate_is_uncertain() -> None:
    image = np.full((256, 256), 20, dtype=np.uint16)
    classes = np.full(image.shape, BACKGROUND, dtype=np.uint8)
    rr, cc = disk((128, 128), 16, shape=image.shape)
    image[rr, cc] = 1000
    classes[rr, cc] = DEBRIS_CANDIDATE

    result = resolve_debris_candidates(
        make_preview(image, 1.45, artifact_config()),
        classes,
        np.ones(image.shape, dtype=bool),
        artifact_config(),
    )

    assert np.mean(result.labels[rr, cc] == UNCERTAIN) > 0.70


def test_oversized_high_class_component_is_uncertain_not_iris() -> None:
    image = np.full((220, 220), 20, dtype=np.uint16)
    classes = np.full(image.shape, BACKGROUND, dtype=np.uint8)
    image[:80, :] = 1000
    classes[:80, :] = DEBRIS_CANDIDATE
    config = artifact_config()

    result = resolve_debris_candidates(
        make_preview(image, 1.45, config),
        classes,
        np.ones(image.shape, dtype=bool),
        config,
    )

    assert np.mean(result.labels[:80, :] == UNCERTAIN) > 0.95
    assert not np.any(result.labels[:80, :] == IRIS)


def test_combination_keeps_middle_and_protected_high_classes() -> None:
    classes = np.array([[BACKGROUND, VESSEL, DEBRIS_CANDIDATE] * 2], np.uint8)
    artifacts = np.array([[0, 0, 0, 0, DEBRIS, UNCERTAIN]], np.uint8)

    mask = combine_gmm_and_artifacts(classes, artifacts)

    assert np.array_equal(mask, [[False, True, True, False, False, True]])


def test_artifact_block_maps_preview_labels_exactly() -> None:
    labels = np.array([[0, 1], [2, 3]], np.uint8)

    block = artifact_block(labels, scale=2, bounds=(0, 4, 0, 4))

    expected = np.repeat(np.repeat(labels, 2, axis=0), 2, axis=1)
    assert np.array_equal(block, expected)

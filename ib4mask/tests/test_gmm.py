from dataclasses import dataclass

import numpy as np

from ib4mask.config import MaskConfig
from ib4mask.gmm import (
    BACKGROUND,
    DEBRIS_CANDIDATE,
    VESSEL,
    classify_pixels_with_gmm,
    fit_ib4_gmm,
    segment_ib4_with_gmm,
)


@dataclass(frozen=True)
class Regions:
    background: np.ndarray
    vessel: np.ndarray
    debris: np.ndarray


def three_component_image(seed: int, shape: tuple[int, int] = (120, 150)) -> tuple[np.ndarray, Regions]:
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[:, 90:135] = 1
    labels[:, 135:] = 2
    image = np.empty(shape, dtype=np.float32)
    image[labels == 0] = rng.normal(20, 4, np.count_nonzero(labels == 0))
    image[labels == 1] = rng.normal(180, 25, np.count_nonzero(labels == 1))
    image[labels == 2] = rng.normal(900, 80, np.count_nonzero(labels == 2))
    image = np.clip(image, 0, None).astype(np.uint16)
    return image, Regions(labels == 0, labels == 1, labels == 2)


def config() -> MaskConfig:
    return MaskConfig(gmm_fit_sample_size=10_000, gmm_random_state=17)


def test_gmm_assigns_ordered_background_vessel_debris_classes() -> None:
    image, regions = three_component_image(seed=1)

    fitted = fit_ib4_gmm(image, config())
    labels, confidence = classify_pixels_with_gmm(image, fitted)

    assert np.mean(labels[regions.background] == BACKGROUND) > 0.95
    assert np.mean(labels[regions.vessel] == VESSEL) > 0.90
    assert np.mean(labels[regions.debris] == DEBRIS_CANDIDATE) > 0.90
    assert confidence.shape == image.shape
    assert fitted.diagnostics.background_has_largest_weight


def test_segment_ib4_with_gmm_returns_middle_component_only() -> None:
    image, regions = three_component_image(seed=2)

    mask = segment_ib4_with_gmm(image, config())

    assert mask.shape == image.shape
    assert mask.dtype == np.bool_
    assert mask[regions.vessel].mean() > 0.90
    assert mask[regions.background].mean() < 0.05
    assert mask[regions.debris].mean() < 0.10


def test_segment_ib4_with_gmm_processes_3d_z_planes_independently() -> None:
    planes = [three_component_image(seed=i)[0] * (i + 1) for i in range(3)]
    stack = np.stack(planes)

    mask = segment_ib4_with_gmm(stack, config())

    assert mask.shape == stack.shape
    assert mask.dtype == np.bool_
    assert all(mask[z, :, 90:135].mean() > 0.90 for z in range(3))


def test_quantile_clip_limits_single_extreme_outlier() -> None:
    image, regions = three_component_image(seed=4)
    image[0, 0] = np.iinfo(np.uint16).max

    fitted = fit_ib4_gmm(image, config())
    labels, _ = classify_pixels_with_gmm(image, fitted)

    assert fitted.clip_high < np.iinfo(np.uint16).max
    assert np.mean(labels[regions.vessel] == VESSEL) > 0.90


def test_fit_mask_excludes_black_canvas_from_three_tissue_components() -> None:
    rng = np.random.default_rng(8)
    image = np.zeros((220, 220), dtype=np.uint16)
    tissue = np.zeros(image.shape, dtype=bool)
    tissue[40:180, 40:180] = True
    tissue_labels = np.zeros((140, 140), dtype=np.uint8)
    tissue_labels[:, 84:126] = 1
    tissue_labels[:, 126:] = 2
    block = np.empty((140, 140), dtype=np.float32)
    block[tissue_labels == 0] = rng.normal(35, 4, np.count_nonzero(tissue_labels == 0))
    block[tissue_labels == 1] = rng.normal(130, 15, np.count_nonzero(tissue_labels == 1))
    block[tissue_labels == 2] = rng.normal(700, 40, np.count_nonzero(tissue_labels == 2))
    image[40:180, 40:180] = np.clip(block, 0, None).astype(np.uint16)

    fitted = fit_ib4_gmm(image, config(), fit_mask=tissue)
    ordered_means = sorted(fitted.diagnostics.transformed_means)

    assert ordered_means[0] > 20
    assert ordered_means[1] > 90
    assert ordered_means[2] > 500
    assert fitted.diagnostics.background_has_largest_weight

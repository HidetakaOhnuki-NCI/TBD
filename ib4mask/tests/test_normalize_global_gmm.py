from __future__ import annotations

import numpy as np

from ib4mask.gmm import (
    fit_global_gmm,
    fit_per_image_gmm,
    middle_to_strong_threshold,
    predict_global_ib4,
    predict_strong_ib4,
)
from ib4mask.io import to_analysis_uint16
from ib4mask.normalize import (
    fit_normalization,
    normalize_values,
    sample_valid_values,
)


def test_equivalent_uint8_and_expanded_uint16_normalize_identically():
    rng = np.random.default_rng(2)
    image8 = rng.integers(1, 240, size=(100, 120), dtype=np.uint8)
    image16 = image8.astype(np.uint16) * 257
    mask = np.ones(image8.shape, dtype=bool)
    a = to_analysis_uint16(image8)
    b = to_analysis_uint16(image16)
    stats_a = fit_normalization(a, mask)
    stats_b = fit_normalization(b, mask)
    assert stats_a == stats_b
    assert np.array_equal(normalize_values(a, stats_a), normalize_values(b, stats_b))


def test_background_anchored_normalization_is_robust_to_multiplicative_shift():
    rng = np.random.default_rng(4)
    background = rng.normal(3000, 180, 9000)
    vessels = rng.normal(9000, 600, 1000)
    values = np.clip(np.concatenate([background, vessels]), 1, 30000).astype(np.uint16)
    shifted = np.clip(values.astype(np.uint32) * 2, 0, 65535).astype(np.uint16)
    mask = np.ones(values.shape, dtype=bool)
    a = fit_normalization(values, mask)
    b = fit_normalization(shifted, mask)
    norm_a = normalize_values(values, a)
    norm_b = normalize_values(shifted, b)
    assert np.median(np.abs(norm_a - norm_b)) < 0.03


def test_sparse_extreme_values_do_not_move_background_location_materially():
    rng = np.random.default_rng(8)
    base = np.clip(rng.normal(4000, 200, 10000), 1, 65000).astype(np.uint16)
    contaminated = base.copy()
    contaminated[:10] = 65535
    mask = np.ones(base.shape, dtype=bool)
    clean = fit_normalization(base, mask)
    dirty = fit_normalization(contaminated, mask)
    assert abs(clean.background_location - dirty.background_location) < 0.01


def test_valid_value_sampling_ignores_pixels_outside_roi_and_is_reproducible():
    image = np.arange(10000, dtype=np.uint16).reshape(100, 100)
    mask = np.zeros_like(image, dtype=bool)
    mask[20:80, 30:70] = True
    a = sample_valid_values(image, mask, max_samples=300, random_state=17, tile_size=32)
    b = sample_valid_values(image, mask, max_samples=300, random_state=17, tile_size=32)
    assert np.array_equal(a, b)
    assert len(a) == 300
    assert np.all((a >= image[20, 30]) & (a <= image[79, 69]))


def test_shared_gmm_treats_each_image_with_equal_sample_cap():
    rng = np.random.default_rng(11)
    small = rng.normal(0, 1, 1000)
    large = rng.normal(10, 1, 10000)
    fitted = fit_global_gmm(
        {"small": small, "large": large},
        n_components=2,
        per_image_cap=500,
        random_state=3,
    )
    assert fitted.sample_counts == {"large": 500, "small": 500}
    assert fitted.total_fit_samples == 1000


def test_global_three_component_gmm_marks_two_higher_components_ib4_positive():
    rng = np.random.default_rng(19)
    samples = {}
    for name in ["a", "b", "c"]:
        samples[name] = np.concatenate(
            [rng.normal(0, 0.25, 2000), rng.normal(4, 0.3, 500), rng.normal(8, 0.4, 300)]
        )
    fitted = fit_global_gmm(samples, n_components=3, per_image_cap=2000, random_state=17)
    probe = np.array([-0.1, 4.0, 8.0])
    positive, confidence = predict_global_ib4(probe, fitted)
    assert positive.tolist() == [False, True, True]
    assert np.all(confidence > 0.9)


def test_more_than_three_components_does_not_mark_every_nonlowest_component_positive():
    rng = np.random.default_rng(29)
    values = np.concatenate(
        [rng.normal(mean, 0.15, 1000) for mean in (0.0, 2.0, 5.0, 9.0)]
    )
    fitted = fit_global_gmm({"a": values, "b": values}, n_components=4, per_image_cap=4000)
    positive, _ = predict_global_ib4(np.array([0.0, 2.0, 5.0, 9.0]), fitted)
    assert positive.tolist() == [False, False, True, True]


def test_per_image_gmm_fits_independent_models_and_uses_only_strong_component():
    rng = np.random.default_rng(91)
    sample_a = np.concatenate(
        [rng.normal(0.0, 0.18, 3000), rng.normal(3.0, 0.22, 1200), rng.normal(7.0, 0.25, 700)]
    )
    sample_b = np.concatenate(
        [rng.normal(0.0, 0.18, 3000), rng.normal(5.0, 0.22, 1200), rng.normal(11.0, 0.25, 700)]
    )

    fitted_a = fit_per_image_gmm(sample_a, "retina_a.tif", sample_cap=10_000)
    fitted_b = fit_per_image_gmm(sample_b, "retina_b.tif", sample_cap=10_000)
    threshold_a = middle_to_strong_threshold(fitted_a, -1.0, 8.5)
    threshold_b = middle_to_strong_threshold(fitted_b, -1.0, 12.5)

    assert threshold_a < threshold_b
    positive, confidence = predict_strong_ib4(np.array([0.0, 3.0, 7.0]), fitted_a)
    assert positive.tolist() == [False, False, True]
    assert np.all(confidence > 0.9)
    epsilon = 1e-4
    below = int(fitted_a.model.predict(np.array([[threshold_a - epsilon]]))[0])
    above = int(fitted_a.model.predict(np.array([[threshold_a + epsilon]]))[0])
    assert below == fitted_a.middle_component
    assert above == fitted_a.strong_component

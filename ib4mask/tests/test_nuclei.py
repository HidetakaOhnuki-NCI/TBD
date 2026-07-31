from __future__ import annotations

import numpy as np
from skimage.draw import disk

from ib4mask.nuclei import (
    NucleiConfig,
    fit_dapi_gmm,
    link_nuclei_stack,
    segment_nuclei_plane,
)
from ib4mask.stack_manifest import PhysicalCalibration


def test_dapi_gmm_uses_middle_and_right_components_as_support():
    rng = np.random.default_rng(4)
    image = np.concatenate(
        [rng.normal(100, 4, 1200), rng.normal(800, 15, 1200), rng.normal(2500, 30, 1200)]
    ).reshape(60, 60).astype(np.uint16)
    result = fit_dapi_gmm(image, np.ones_like(image, bool))
    assert np.all(np.diff(result.means) > 0)
    assert not result.support[0, 0]
    assert result.support[25, 0]
    assert result.support[50, 0]
    assert result.background_to_middle_threshold < result.means[1]


def test_watershed_splits_touching_nuclei():
    probability = np.zeros((64, 64), float)
    rr, cc = disk((32, 25), 12, shape=probability.shape)
    probability[rr, cc] = np.maximum(probability[rr, cc], 1.0)
    rr, cc = disk((32, 39), 12, shape=probability.shape)
    probability[rr, cc] = np.maximum(probability[rr, cc], 1.0)
    support = probability > 0
    labels = segment_nuclei_plane(probability, support, 0.5, NucleiConfig(min_nucleus_um2=2))
    assert labels.max() == 2


def test_adjacent_overlapping_objects_link_once_in_anisotropic_stack():
    z0 = np.zeros((20, 20), np.int32)
    z1 = np.zeros_like(z0)
    z0[5:10, 5:10] = 1
    z1[6:11, 6:11] = 1
    linked = link_nuclei_stack(
        [z0, z1], PhysicalCalibration(xy_um=0.5, z_um=1.5, z_origin_um=0.0)
    )
    assert len(linked.objects) == 1
    assert linked.objects[0].z_start == 0
    assert linked.objects[0].z_end == 1
    assert set(np.unique(linked.labels)) == {0, 1}


def test_single_plane_uses_same_schema_without_duplicate_linking():
    labels = np.zeros((12, 12), np.int32)
    labels[1:4, 1:4] = 1
    labels[7:10, 7:10] = 2
    linked = link_nuclei_stack(
        [labels], PhysicalCalibration(xy_um=0.4, z_um=None, z_origin_um=None)
    )
    assert len(linked.objects) == 2
    assert all(obj.z_start == obj.z_end == 0 for obj in linked.objects)


def test_dapi_gmm_writes_prediction_in_bounded_tiles(monkeypatch):
    rng = np.random.default_rng(9)
    image = np.concatenate(
        [rng.normal(100, 4, 20_000), rng.normal(800, 15, 20_000), rng.normal(2500, 30, 20_000)]
    ).reshape(200, 300).astype(np.uint16)
    probability = np.empty(image.shape, np.float32)
    support = np.empty(image.shape, bool)
    calls = []

    from sklearn.mixture import GaussianMixture

    original = GaussianMixture.predict_proba

    def tracked(self, values):
        calls.append(values.shape[0])
        return original(self, values)

    monkeypatch.setattr(GaussianMixture, "predict_proba", tracked)
    result = fit_dapi_gmm(
        image,
        np.ones_like(image, bool),
        NucleiConfig(prediction_tile_size=64),
        probability_output=probability,
        support_output=support,
    )

    assert max(size for size in calls if size != 8193) <= 64 * 64
    assert result.positive_probability is probability
    assert result.support is support
    assert support.any()


def test_tiled_watershed_writes_into_supplied_output():
    from ib4mask.nuclei import segment_nuclei_plane_tiled

    probability = np.zeros((160, 160), np.float32)
    rr, cc = disk((45, 62), 15, shape=probability.shape)
    probability[rr, cc] = 1
    rr, cc = disk((115, 98), 15, shape=probability.shape)
    probability[rr, cc] = 1
    output = np.zeros(probability.shape, np.int32)
    returned = segment_nuclei_plane_tiled(
        probability,
        probability > 0,
        0.5,
        NucleiConfig(segmentation_tile_size=64, segmentation_halo=20, min_nucleus_um2=2),
        output,
    )
    assert returned is output
    assert set(np.unique(output)) == {0, 1, 2}

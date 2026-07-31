from __future__ import annotations

import numpy as np

from ib4mask.normalize import NormalizationStats
from ib4mask.nucleus_pipeline import _write_ib4_positive_probability


def test_ib4_posterior_is_computed_in_bounded_tiles(monkeypatch):
    image = np.arange(200 * 300, dtype=np.uint16).reshape(200, 300)
    output = np.empty(image.shape, np.float32)
    stats = NormalizationStats(0, 12, 5, 2, image.size, image.size)
    components = {
        "means": [-1.0, 0.5, 3.0],
        "variances": [1.0, 1.0, 1.0],
        "weights": [0.5, 0.3, 0.2],
    }
    import ib4mask.ib4_smoothing_inputs as smoothing_inputs

    original = smoothing_inputs.posterior_from_gmm
    seen = []

    def tracked(values, normalization, fitted):
        seen.append(values.size)
        return original(values, normalization, fitted)

    monkeypatch.setattr(smoothing_inputs, "posterior_from_gmm", tracked)
    returned = _write_ib4_positive_probability(image, stats, components, output, tile_size=64)
    assert returned is output
    assert max(seen) <= 64 * 64
    assert np.all(np.isfinite(output))
    assert np.all((0 <= output) & (output <= 1))

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import ib4mask.foxo1_gpu as module
from ib4mask.foxo1_background import RollingBallConfig
from ib4mask.foxo1_gpu import (
    GpuEquivalenceError,
    GpuUnavailable,
    correct_foxo1_plane_gpu,
    smooth_ib4_plane_gpu,
    update_union_and_maximum_gpu,
    validate_gpu_backend,
    write_ib4_positive_probability_gpu,
)
from ib4mask.ib4_smoothing import Ib4SmoothingConfig, smooth_ib4_plane
from ib4mask.ib4_smoothing_inputs import SavedIb4Gmm
from ib4mask.normalize import NormalizationStats


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_saved_gmm() -> SavedIb4Gmm:
    stats = NormalizationStats(
        clip_low=0.0, clip_high=10.0,
        background_location=0.0, background_scale=1.0,
        valid_pixel_count=64, fit_sample_count=64,
    )
    components = {
        "means": (1.5, 8.0, 12.0),
        "variances": (1.0, 1.0, 1.0),
        "weights": (0.34, 0.33, 0.33),
    }
    return SavedIb4Gmm("test_ch02.tif", stats, components)


def _no_gpu(monkeypatch):
    """Simulate absent CuPy/cuCIM."""
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name in {"cupy", "cucim"} else original(name),
    )


# ── existing rolling-ball tests ───────────────────────────────────────────────

def test_missing_cucim_reports_unavailable(monkeypatch):
    _no_gpu(monkeypatch)
    with pytest.raises(GpuUnavailable, match="cuCIM"):
        correct_foxo1_plane_gpu(
            np.ones((8, 8), np.uint16),
            np.ones((8, 8), bool),
            1.0,
            RollingBallConfig(),
        )


def test_equivalence_rejects_changed_result(monkeypatch):
    monkeypatch.setattr(
        module,
        "_gpu_correct",
        lambda image, valid_roi, xy_um, config: np.ones_like(image, dtype=np.float32),
    )
    with pytest.raises(GpuEquivalenceError, match="differs from CPU"):
        validate_gpu_backend(RollingBallConfig(radius_um=20.0))


def test_equivalence_accepts_cpu_identical_backend(monkeypatch):
    monkeypatch.setattr(
        module,
        "_gpu_correct",
        lambda image, valid_roi, xy_um, config: module.correct_foxo1_plane_cpu(
            image, valid_roi, xy_um, config
        ),
    )
    result = validate_gpu_backend(RollingBallConfig(radius_um=20.0))
    assert result["equivalent"] is True
    assert result["max_absolute_difference"] == 0.0
    assert "validated_at" in result


def test_gpu_wrapper_converts_runtime_failure_to_unavailable(monkeypatch):
    monkeypatch.setattr(module, "_dependencies_available", lambda: True)
    monkeypatch.setattr(module, "_gpu_correct", lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError("OOM")))
    with pytest.raises(GpuUnavailable, match="GPU correction failed"):
        correct_foxo1_plane_gpu(
            np.ones((8, 8), np.uint16),
            np.ones((8, 8), bool),
            1.0,
            RollingBallConfig(),
        )


# ── Case 1 : write_ib4_positive_probability_gpu ───────────────────────────────

def test_write_ib4_probability_gpu_raises_unavailable_when_missing(monkeypatch):
    _no_gpu(monkeypatch)
    saved = _make_saved_gmm()
    values = np.arange(16, dtype=np.uint16).reshape(4, 4)
    output = np.empty((4, 4), np.float32)
    with pytest.raises(GpuUnavailable, match="CuPy"):
        write_ib4_positive_probability_gpu(values, saved, output, tile_size=4)


def test_write_ib4_probability_gpu_matches_cpu_reference(monkeypatch):
    """Simulate GPU with the CPU implementation and verify agreement."""
    from ib4mask.ib4_smoothing_inputs import write_ib4_positive_probability

    saved = _make_saved_gmm()
    values = np.arange(16, dtype=np.uint16).reshape(4, 4)
    cpu_out = np.empty((4, 4), np.float32)
    write_ib4_positive_probability(values, saved, cpu_out, tile_size=2)

    def _cpu_gmm(gpu_ib4, saved_gmm):
        from ib4mask.ib4_smoothing_inputs import write_ib4_positive_probability as _wipp
        buf = np.empty(np.asarray(gpu_ib4).shape, np.float32)
        _wipp(np.asarray(gpu_ib4), saved_gmm, buf, tile_size=np.asarray(gpu_ib4).shape[0])
        return buf

    monkeypatch.setattr(module, "_gmm_probability_on_gpu", _cpu_gmm)
    monkeypatch.setattr(module, "_dependencies_available", lambda: True)

    import types, sys
    fake_cp = types.SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray, float32=np.float32)
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    gpu_out = np.empty((4, 4), np.float32)
    write_ib4_positive_probability_gpu(values, saved, gpu_out, tile_size=4)
    np.testing.assert_allclose(gpu_out, cpu_out, rtol=1e-5, atol=1e-6)


def test_write_ib4_probability_gpu_reports_single_progress_event(monkeypatch):
    saved = _make_saved_gmm()
    values = np.arange(16, dtype=np.uint16).reshape(4, 4)
    output = np.empty((4, 4), np.float32)
    events: list[tuple[int, int]] = []

    monkeypatch.setattr(module, "_dependencies_available", lambda: True)
    monkeypatch.setattr(
        module,
        "_gmm_probability_on_gpu",
        lambda gpu_ib4, saved_gmm: np.zeros(np.asarray(gpu_ib4).shape, np.float32),
    )
    import types, sys
    fake_cp = types.SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray, float32=np.float32)
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    write_ib4_positive_probability_gpu(
        values, saved, output, tile_size=4,
        progress_callback=lambda done, total: events.append((done, total)),
    )
    assert events == [(1, 1)]


# ── Case 2 : smooth_ib4_plane_gpu ─────────────────────────────────────────────

def test_smooth_ib4_plane_gpu_raises_unavailable_when_missing(monkeypatch):
    _no_gpu(monkeypatch)
    strong = np.zeros((8, 8), bool)
    posterior = np.zeros((8, 8), np.float32)
    roi = np.ones((8, 8), bool)
    with pytest.raises(GpuUnavailable, match="CuPy"):
        smooth_ib4_plane_gpu(strong, posterior, roi, xy_um=0.5)


def test_smooth_ib4_plane_gpu_matches_cpu_reference(monkeypatch):
    """Monkeypatch _smooth_ib4_mask_on_gpu to use numpy so the rest of the
    topology+metrics path runs on CPU and produces the same result as the
    reference smooth_ib4_plane."""
    rng = np.random.default_rng(42)
    shape = (12, 12)
    strong = rng.random(shape) > 0.6
    posterior = rng.random(shape).astype(np.float32)
    roi = np.ones(shape, bool)

    cpu_result = smooth_ib4_plane(strong, posterior, roi, xy_um=0.5, config=Ib4SmoothingConfig())

    def _numpy_smooth_mask(gpu_strong, gpu_prob, gpu_roi, xy_um, config):
        ref = smooth_ib4_plane(
            np.asarray(gpu_strong), np.asarray(gpu_prob), np.asarray(gpu_roi), xy_um, config
        )
        return ref.cytoplasm_mask, ref.added_weak_support, ref.removed_noise

    monkeypatch.setattr(module, "_smooth_ib4_mask_on_gpu", _numpy_smooth_mask)
    monkeypatch.setattr(module, "_dependencies_available", lambda: True)

    import types, sys
    fake_cp = types.SimpleNamespace(
        asarray=np.asarray,
        asnumpy=np.asarray,
        float32=np.float32,
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    gpu_result = smooth_ib4_plane_gpu(strong, posterior, roi, xy_um=0.5, config=Ib4SmoothingConfig())
    np.testing.assert_array_equal(gpu_result.cytoplasm_mask, cpu_result.cytoplasm_mask)
    assert gpu_result.qc_required == cpu_result.qc_required


def test_smooth_ib4_plane_gpu_runtime_error_becomes_unavailable(monkeypatch):
    monkeypatch.setattr(module, "_dependencies_available", lambda: True)
    monkeypatch.setattr(
        module,
        "_smooth_gpu",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cuCIM OOM")),
    )
    with pytest.raises(GpuUnavailable, match="GPU IB4 smoothing failed"):
        smooth_ib4_plane_gpu(
            np.zeros((4, 4), bool),
            np.zeros((4, 4), np.float32),
            np.ones((4, 4), bool),
            xy_um=0.5,
        )


# ── Case 3 : update_union_and_maximum_gpu ────────────────────────────────────

def test_update_union_and_maximum_gpu_raises_unavailable_when_missing(monkeypatch):
    _no_gpu(monkeypatch)
    with pytest.raises(GpuUnavailable, match="CuPy"):
        update_union_and_maximum_gpu(
            np.zeros((4, 4), bool),
            np.zeros((4, 4), np.uint16),
            np.zeros((4, 4), bool),
            np.zeros((4, 4), np.uint16),
        )


def test_update_union_and_maximum_gpu_runtime_error_becomes_unavailable(monkeypatch):
    monkeypatch.setattr(module, "_dependencies_available", lambda: True)

    import types, sys

    class _BadCp:
        __spec__ = None  # prevent importlib.util.find_spec errors in other tests

        @staticmethod
        def asarray(*a, **kw):
            raise RuntimeError("GPU OOM")
        logical_or = None
        maximum = None

    monkeypatch.setitem(sys.modules, "cupy", _BadCp())

    with pytest.raises(GpuUnavailable, match="GPU accumulator update failed"):
        update_union_and_maximum_gpu(
            np.zeros((4, 4), bool),
            np.zeros((4, 4), np.uint16),
            np.zeros((4, 4), bool),
            np.zeros((4, 4), np.uint16),
        )

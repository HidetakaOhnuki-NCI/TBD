from __future__ import annotations

import importlib.util

import pytest

from ib4mask.hardware import (
    GIB,
    GpuInfo,
    HardwareInventory,
    UnionExecutionPlan,
    choose_execution_plan,
    choose_execution_plan_union,
    detect_hardware,
    estimate_plane_peak_bytes,
)


def test_worker_plan_is_limited_by_memory_not_cpu():
    inventory = HardwareInventory(10, 12, 16 * GIB, 10 * GIB, None)
    plan = choose_execution_plan(inventory, (10708, 10961), z_count=5)
    assert plan.backend == "cpu"
    assert plan.z_workers == 2
    assert plan.cpu_threads_per_worker == 4


def test_low_memory_forces_one_worker():
    inventory = HardwareInventory(10, 12, 16 * GIB, 2 * GIB, None)
    plan = choose_execution_plan(inventory, (10708, 10961), z_count=3)
    assert plan.z_workers == 1
    assert plan.low_memory_warning is True


def test_compatible_cuda_gpu_is_selected_when_vram_is_sufficient():
    gpu = GpuInfo("Test CUDA", 12 * GIB, 10 * GIB, "12.8", "test-driver", True)
    inventory = HardwareInventory(10, 12, 32 * GIB, 20 * GIB, gpu)
    plan = choose_execution_plan(inventory, (4000, 4000), z_count=3)
    assert plan.backend == "cuda"
    assert plan.z_workers == 1
    assert plan.backend_reason == "compatible CUDA/cuCIM GPU selected"


def test_requested_workers_cannot_exceed_safe_memory_limit():
    inventory = HardwareInventory(10, 12, 16 * GIB, 10 * GIB, None)
    with pytest.raises(ValueError, match="safe worker limit"):
        choose_execution_plan(inventory, (10708, 10961), z_count=5, requested_workers=4)


def test_peak_estimate_is_conservative_for_full_retina_plane():
    estimate = estimate_plane_peak_bytes((10708, 10961))
    assert 2 * GIB < estimate < 3 * GIB


def test_detect_hardware_does_not_import_cupy_when_absent(monkeypatch):
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name in {"cupy", "cucim"} else original(name))
    inventory = detect_hardware()
    assert inventory.physical_cores >= 1
    assert inventory.logical_cpus >= inventory.physical_cores
    assert inventory.total_ram > 0
    assert inventory.gpu is None


# ── UnionExecutionPlan tests ──────────────────────────────────────────────────

def test_union_plan_selects_cuda_when_vram_is_sufficient():
    gpu = GpuInfo("RTX 4070 Ti", 12 * GIB, 11 * GIB, "12.8", "555.0", True)
    inventory = HardwareInventory(12, 24, 64 * GIB, 32 * GIB, gpu)
    plan = choose_execution_plan_union(inventory, (4000, 4000), z_count=10)
    assert plan.backend == "cuda"
    assert "cuda" in plan.backend_reason.lower() or "GPU" in plan.backend_reason
    assert plan.prefetch_workers == 2
    assert isinstance(plan, UnionExecutionPlan)


def test_union_plan_falls_back_to_cpu_without_gpu():
    inventory = HardwareInventory(8, 16, 32 * GIB, 16 * GIB, None)
    plan = choose_execution_plan_union(inventory, (4000, 4000), z_count=5)
    assert plan.backend == "cpu"
    assert plan.prefetch_workers == 1
    assert plan.low_memory_warning is False


def test_union_plan_falls_back_to_cpu_when_vram_too_small():
    # 512 MB free VRAM is not enough for a 4000×4000 plane
    gpu = GpuInfo("Small GPU", 1 * GIB, 512 * 1024 * 1024, "12.8", "555.0", True)
    inventory = HardwareInventory(8, 16, 32 * GIB, 16 * GIB, gpu)
    plan = choose_execution_plan_union(inventory, (4000, 4000), z_count=5)
    assert plan.backend == "cpu"
    assert "VRAM" in plan.backend_reason or "estimate" in plan.backend_reason


def test_union_plan_z_count_must_be_positive():
    inventory = HardwareInventory(8, 16, 32 * GIB, 16 * GIB, None)
    with pytest.raises(ValueError, match="z_count"):
        choose_execution_plan_union(inventory, (4000, 4000), z_count=0)


def test_union_plan_has_correct_field_types():
    inventory = HardwareInventory(8, 16, 32 * GIB, 16 * GIB, None)
    plan = choose_execution_plan_union(inventory, (2048, 2048), z_count=3)
    assert isinstance(plan.backend, str)
    assert isinstance(plan.backend_reason, str)
    assert isinstance(plan.prefetch_workers, int)
    assert plan.prefetch_workers >= 1
    assert isinstance(plan.estimated_peak_vram_bytes, int)
    assert isinstance(plan.estimated_peak_bytes_per_plane, int)
    assert isinstance(plan.reserved_ram_bytes, int)
    assert isinstance(plan.low_memory_warning, bool)
    assert plan.to_dict()["backend"] == plan.backend

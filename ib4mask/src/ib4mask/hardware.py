from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import math
from typing import Any

import psutil


GIB = 1024**3


@dataclass(frozen=True)
class GpuInfo:
    name: str
    total_memory: int
    free_memory: int
    cuda_runtime: str
    driver_version: str
    compatible: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareInventory:
    physical_cores: int
    logical_cpus: int
    total_ram: int
    available_ram: int
    gpu: GpuInfo | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gpu"] = self.gpu.to_dict() if self.gpu else None
        return payload


@dataclass(frozen=True)
class ExecutionPlan:
    backend: str
    backend_reason: str
    z_workers: int
    cpu_threads_per_worker: int
    estimated_peak_bytes_per_worker: int
    reserved_ram_bytes: int
    low_memory_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UnionExecutionPlan:
    """Execution plan for the FOXO1 IB4-union quantification pipeline.

    Attributes
    ----------
    backend:
        ``"cuda"`` when a compatible CuPy/cuCIM GPU is available, otherwise
        ``"cpu"``.
    backend_reason:
        Human-readable explanation of the backend choice.
    prefetch_workers:
        Number of background I/O threads to pre-load TIFF files (Case 4).
    estimated_peak_vram_bytes:
        Conservative estimate of peak GPU VRAM needed for one z-plane cycle.
    estimated_peak_bytes_per_plane:
        Conservative estimate of peak host RAM needed per z-plane.
    reserved_ram_bytes:
        Host RAM kept back as a safety margin.
    low_memory_warning:
        ``True`` when available host RAM is tight.
    """

    backend: str
    backend_reason: str
    prefetch_workers: int
    estimated_peak_vram_bytes: int
    estimated_peak_bytes_per_plane: int
    reserved_ram_bytes: int
    low_memory_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_plane_peak_bytes(shape: tuple[int, int]) -> int:
    if len(shape) != 2 or any(int(value) < 1 for value in shape):
        raise ValueError("plane shape must contain two positive dimensions")
    pixels = int(shape[0]) * int(shape[1])
    # uint16 source + Boolean ROI + corrected/background/MIP float32 arrays,
    # multiplied by a safety factor for interpolation and library workspaces.
    return int(math.ceil(pixels * 15 * 1.5))


def _detect_cuda_gpu() -> GpuInfo | None:
    if importlib.util.find_spec("cupy") is None or importlib.util.find_spec("cucim") is None:
        return None
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        device = cp.cuda.Device(0)
        properties = cp.cuda.runtime.getDeviceProperties(0)
        free_memory, total_memory = device.mem_info
        name = properties.get("name", "CUDA GPU")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        runtime = cp.cuda.runtime.runtimeGetVersion()
        driver = cp.cuda.runtime.driverGetVersion()
        return GpuInfo(
            str(name),
            int(total_memory),
            int(free_memory),
            str(runtime),
            str(driver),
            True,
        )
    except Exception:
        return None


def detect_hardware() -> HardwareInventory:
    physical = int(psutil.cpu_count(logical=False) or 1)
    logical = int(psutil.cpu_count(logical=True) or physical)
    memory = psutil.virtual_memory()
    return HardwareInventory(
        physical_cores=max(1, physical),
        logical_cpus=max(physical, logical),
        total_ram=int(memory.total),
        available_ram=int(memory.available),
        gpu=_detect_cuda_gpu(),
    )


def choose_execution_plan(
    inventory: HardwareInventory,
    shape: tuple[int, int],
    z_count: int,
    requested_workers: int | None = None,
) -> ExecutionPlan:
    if z_count < 1:
        raise ValueError("z_count must be positive")
    peak = estimate_plane_peak_bytes(shape)
    reserve = max(inventory.total_ram // 4, 4 * GIB)
    usable = max(0, inventory.available_ram - reserve)
    memory_limit = max(1, usable // peak)
    cpu_limit = max(1, inventory.physical_cores - 1)
    safe_workers = max(1, min(z_count, cpu_limit, int(memory_limit)))
    if requested_workers is not None:
        if requested_workers < 1:
            raise ValueError("requested workers must be positive")
        if requested_workers > safe_workers:
            raise ValueError(f"requested workers exceed safe worker limit ({safe_workers})")
        safe_workers = requested_workers

    gpu = inventory.gpu
    gpu_ready = bool(gpu and gpu.compatible and gpu.free_memory >= peak)
    backend = "cuda" if gpu_ready else "cpu"
    if gpu_ready:
        reason = "compatible CUDA/cuCIM GPU selected"
        z_workers = 1
    elif gpu and gpu.compatible:
        reason = "CUDA GPU detected but free VRAM is below the safe estimate; using CPU"
        z_workers = safe_workers
    else:
        reason = "compatible CUDA/cuCIM GPU not available; using CPU"
        z_workers = safe_workers
    threads = max(1, cpu_limit // z_workers)
    low_memory = inventory.available_ram <= reserve + peak
    return ExecutionPlan(backend, reason, z_workers, threads, peak, reserve, low_memory)


def _estimate_union_peak_vram_bytes(shape: tuple[int, int]) -> int:
    """Conservative peak VRAM estimate for the FOXO1 union pipeline.

    The union pipeline keeps persistent GPU buffers (union bool, maximum
    uint16, probability float32) plus per-plane working space for GMM
    computation (float64 intermediate arrays of shape [H, W, 3]) and
    morphological smoothing.  The dominant term is the GMM log-probability
    tensor at float64.
    """
    if len(shape) != 2 or any(int(v) < 1 for v in shape):
        raise ValueError("plane shape must contain two positive dimensions")
    pixels = int(shape[0]) * int(shape[1])
    # Persistent: union(1) + maximum(2) + probability(4) = 7 bytes/pixel
    # GMM work:   canonical(2) + normalized(8) + logp_3ch_f64(24) + p(24) = 58
    # Smoothing:  strong(1) + roi(1) + candidate(1) + labels(4) + misc(4) = 11
    # Total ≈ 76 bytes/pixel; add 1.5× safety factor
    return int(math.ceil(pixels * 76 * 1.5))


def choose_execution_plan_union(
    inventory: HardwareInventory,
    shape: tuple[int, int],
    z_count: int,
) -> UnionExecutionPlan:
    """Choose GPU vs CPU backend and I/O prefetch settings for the FOXO1
    IB4-union quantification pipeline.

    Parameters
    ----------
    inventory:
        Hardware description from :func:`detect_hardware`.
    shape:
        ``(height, width)`` of one z-plane in pixels.
    z_count:
        Number of z-planes in the retina stack.

    Returns
    -------
    :class:`UnionExecutionPlan`
    """
    if z_count < 1:
        raise ValueError("z_count must be positive")
    peak_vram = _estimate_union_peak_vram_bytes(shape)
    peak_ram = estimate_plane_peak_bytes(shape)
    reserve = max(inventory.total_ram // 4, 4 * GIB)
    low_memory = inventory.available_ram <= reserve + peak_ram

    gpu = inventory.gpu
    # Require free VRAM to cover the conservative peak estimate
    gpu_ready = bool(gpu and gpu.compatible and gpu.free_memory >= peak_vram)

    if gpu_ready:
        backend = "cuda"
        reason = "compatible CUDA/cuCIM GPU selected for union quantification"
        # 2 I/O threads: one fills the prefetch buffer while GPU computes (Case 5)
        prefetch_workers = 2
    elif gpu and gpu.compatible:
        backend = "cpu"
        reason = "CUDA GPU detected but free VRAM is below the safe estimate; using CPU"
        prefetch_workers = 1
    else:
        backend = "cpu"
        reason = "compatible CUDA/cuCIM GPU not available; using CPU"
        prefetch_workers = 1

    return UnionExecutionPlan(
        backend=backend,
        backend_reason=reason,
        prefetch_workers=prefetch_workers,
        estimated_peak_vram_bytes=peak_vram,
        estimated_peak_bytes_per_plane=peak_ram,
        reserved_ram_bytes=reserve,
        low_memory_warning=low_memory,
    )

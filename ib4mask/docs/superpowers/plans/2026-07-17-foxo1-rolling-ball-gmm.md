# FOXO1 Rolling-ball GMM Quantification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace global-median FOXO1 correction with per-Z 100 µm rolling-ball correction, normalized MIP, per-Retina three-component GMM thresholding, and FOXO1-positive area/integrated-intensity outputs in the Browser.

**Architecture:** Add focused modules for rolling-ball backends, hardware selection, and FOXO1 GMM artifacts. Keep Retina orchestration atomic and resumable, process Retinas sequentially, parallelize Z planes only when RAM permits, and use optional CUDA/cuCIM with CPU-reference validation and safe fallback.

**Tech Stack:** Python 3.11+, NumPy, SciPy, scikit-image, scikit-learn, tifffile, Pillow, psutil; optional CuPy/cuCIM CUDA backend; vanilla Browser HTML/CSS/JavaScript; pytest.

## Global Constraints

- Rolling-ball radius is exactly 100 µm and is converted with each Retina's `PhysicalCalibration.xy_um`.
- Correct each ch01 Z plane before maximum-intensity projection: `max(ch01 - local_background, 0)`.
- Use the ImageJ-inspired large-radius rule: radius over 100 px uses factor-8 valid-ROI minimum pooling and bilinear background enlargement.
- Fit one deterministic three-component GMM per Retina to `log1p` normalized-MIP values inside `valid ROI ∩ 2D IB4 union`.
- FOXO1-positive threshold is the weighted-density intersection between ordered middle and strongest components, back-transformed to linear intensity.
- Primary metrics are FOXO1-positive area and positive integrated normalized intensity.
- New outputs live under `foxo1_rolling_ball_gmm_quantification`; never alter `foxo1_ib4_union_quantification`, annotations, saved IB4 GMMs, or smoothed IB4 inputs.
- CPU reference results define correctness. GPU results must pass equivalence validation or fall back to CPU.
- Retina processing remains atomic, checksum-validated, resumable, and one Retina at a time.
- Use TDD for every task and commit after each independently verified deliverable.

---

## File Structure

- Create `src/ib4mask/foxo1_background.py`: CPU rolling-ball preparation, valid-ROI pooling, enlargement, per-Z correction.
- Create `src/ib4mask/hardware.py`: CPU/RAM/GPU inventory, memory estimates, backend and worker selection.
- Create `src/ib4mask/foxo1_gpu.py`: optional lazy CuPy/cuCIM backend and CPU-equivalence gate.
- Create `src/ib4mask/foxo1_gmm.py`: deterministic Retina GMM, threshold, metrics, histogram PNG/CSV/JSON.
- Modify `src/ib4mask/foxo1_ib4_union_project.py`: orchestrate Z correction, MIP, GMM, outputs, atomic publication, and aggregate files.
- Modify `src/ib4mask/webapp.py`, `src/ib4mask/static/index.html`, `app.js`, `style.css`: expose the new run, progress, QC/histograms, and metrics.
- Modify `src/ib4mask/cli.py`: pass hardware/backend settings and retain Browser entry point.
- Modify `pyproject.toml`, `environments/environment.yml`, `containers/Apptainer.def`: optional GPU dependency documentation without making CUDA mandatory.
- Create `docs/ja/11_FOXO1_RollingBall_GMM定量.md`; modify `docs/ja/08_FOXO1定量.md`, `09_論文Methodsと引用方法.md`, `README_ja.md`.
- Create `tests/test_foxo1_background.py`, `tests/test_hardware.py`, `tests/test_foxo1_gpu.py`, `tests/test_foxo1_gmm.py`; extend project and Browser tests.

---

### Task 1: CPU Rolling-ball Reference Backend

**Files:**
- Create: `src/ib4mask/foxo1_background.py`
- Create: `tests/test_foxo1_background.py`

**Interfaces:**
- Produces: `RollingBallConfig(radius_um: float = 100.0, large_radius_threshold_px: float = 100.0, shrink_factor: int = 8)`.
- Produces: `rolling_ball_radius_px(radius_um: float, xy_um: float) -> float`.
- Produces: `minimum_pool_valid(image, valid_roi, factor) -> tuple[np.ndarray, np.ndarray]`.
- Produces: `correct_foxo1_plane_cpu(image, valid_roi, xy_um, config, workers=1, progress_callback=None) -> np.ndarray` returning float32.

- [ ] **Step 1: Write failing radius and pooling tests**

```python
def test_radius_uses_physical_calibration():
    assert rolling_ball_radius_px(100.0, 0.5) == pytest.approx(200.0)

def test_minimum_pool_ignores_pixels_outside_valid_roi():
    image = np.array([[0, 8, 9, 9], [0, 7, 9, 9], [5, 5, 6, 6], [5, 5, 6, 6]], np.uint16)
    roi = np.array([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], bool)
    pooled, pooled_roi = minimum_pool_valid(image, roi, factor=2)
    np.testing.assert_array_equal(pooled, np.array([[7, 9], [5, 6]], np.float32))
    assert pooled_roi.all()
```

- [ ] **Step 2: Run tests and verify RED**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_foxo1_background.py -q`  
Expected: collection failure because `ib4mask.foxo1_background` does not exist.

- [ ] **Step 3: Implement calibration, valid minimum pooling, nearest-valid fill, and bilinear enlargement**

```python
@dataclass(frozen=True)
class RollingBallConfig:
    radius_um: float = 100.0
    large_radius_threshold_px: float = 100.0
    shrink_factor: int = 8

def rolling_ball_radius_px(radius_um: float, xy_um: float) -> float:
    if radius_um <= 0 or xy_um <= 0:
        raise ValueError("rolling-ball radius and XY calibration must be positive")
    return radius_um / xy_um
```

Use `ndi.distance_transform_edt(..., return_indices=True)` only on the small pooled validity map to fill invalid pooled cells, and `skimage.transform.resize(..., order=1, preserve_range=True, anti_aliasing=False)` to restore the background.

- [ ] **Step 4: Write failing correction tests**

```python
def test_correction_removes_gradient_and_preserves_spot(monkeypatch):
    image = np.tile(np.arange(64, dtype=np.float32), (64, 1))
    image[30:34, 30:34] += 100
    corrected = correct_foxo1_plane_cpu(image, np.ones_like(image, bool), 10.0, RollingBallConfig())
    assert np.median(corrected[:, :10]) == pytest.approx(np.median(corrected[:, -10:]), abs=2.0)
    assert corrected[31, 31] > 80
    assert corrected.dtype == np.float32

def test_large_radius_uses_factor_eight(monkeypatch):
    calls = []
    monkeypatch.setattr(module, "minimum_pool_valid", lambda image, roi, factor: (calls.append(factor) or (image[::factor, ::factor].astype(np.float32), roi[::factor, ::factor])))
    correct_foxo1_plane_cpu(np.ones((32, 32), np.uint16), np.ones((32, 32), bool), 0.5, RollingBallConfig())
    assert calls == [8]
```

- [ ] **Step 5: Implement CPU correction with `skimage.restoration.rolling_ball`**

Use `rolling_ball(small_image, radius=radius_px / factor, workers=workers)`, enlarge the background, subtract from the original float32 image, clamp with `np.maximum(..., 0)`, and set ROI-exterior pixels to zero. Report `Minimum-pooling ch01`, `Estimating rolling-ball background`, `Enlarging local background`, and `Subtracting local background`.

- [ ] **Step 6: Run tests and commit**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_foxo1_background.py -q`  
Expected: all tests pass.

```bash
git add src/ib4mask/foxo1_background.py tests/test_foxo1_background.py
git commit -m "feat: add CPU rolling-ball FOXO1 correction"
```

### Task 2: Hardware Inventory and Safe Parallel Plan

**Files:**
- Create: `src/ib4mask/hardware.py`
- Create: `tests/test_hardware.py`

**Interfaces:**
- Produces: `HardwareInventory`, `ExecutionPlan` dataclasses.
- Produces: `detect_hardware() -> HardwareInventory`.
- Produces: `estimate_plane_peak_bytes(shape: tuple[int, int]) -> int`.
- Produces: `choose_execution_plan(inventory, shape, z_count, requested_workers=None) -> ExecutionPlan`.

- [ ] **Step 1: Write failing deterministic selection tests**

```python
def test_worker_plan_is_limited_by_memory_not_cpu():
    inventory = HardwareInventory(physical_cores=10, logical_cpus=12, total_ram=16*GIB, available_ram=10*GIB, gpu=None)
    plan = choose_execution_plan(inventory, (10708, 10961), z_count=5)
    assert plan.backend == "cpu"
    assert plan.z_workers == 2
    assert plan.cpu_threads_per_worker == 4

def test_low_memory_forces_one_worker():
    inventory = HardwareInventory(10, 12, 16*GIB, 2*GIB, None)
    assert choose_execution_plan(inventory, (10708, 10961), 3).z_workers == 1
```

- [ ] **Step 2: Run RED, implement psutil/CUDA lazy detection and planning, run GREEN**

Use `psutil.cpu_count(logical=False)`, `psutil.virtual_memory()`, `importlib.util.find_spec`, and lazy CuPy device queries. Never import CuPy when absent. Reserve `max(total_ram // 4, 4*GIB)` and use a conservative full-plane peak estimate including two float32 full-resolution arrays, masks, interpolation workspace, and a 1.5 safety factor.

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_hardware.py -q`  
Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add src/ib4mask/hardware.py tests/test_hardware.py
git commit -m "feat: select safe adaptive FOXO1 workers"
```

### Task 3: Optional cuCIM GPU Backend with Equivalence Gate

**Files:**
- Create: `src/ib4mask/foxo1_gpu.py`
- Create: `tests/test_foxo1_gpu.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Produces: `GpuUnavailable` and `GpuEquivalenceError`.
- Produces: `correct_foxo1_plane_gpu(...) -> np.ndarray` using lazy imports.
- Produces: `validate_gpu_backend(config) -> dict[str, float | bool]`.
- Consumes: Task 1 CPU reference.

- [ ] **Step 1: Write failing no-CUDA and fake-backend tests**

```python
def test_missing_cucim_reports_unavailable(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(GpuUnavailable, match="cuCIM"):
        correct_foxo1_plane_gpu(np.ones((8, 8), np.uint16), np.ones((8, 8), bool), 1.0, RollingBallConfig())

def test_equivalence_rejects_changed_positive_mask(monkeypatch):
    monkeypatch.setattr(module, "_gpu_correct", lambda *args, **kwargs: np.ones((32, 32), np.float32))
    with pytest.raises(GpuEquivalenceError):
        validate_gpu_backend(RollingBallConfig())
```

- [ ] **Step 2: Run RED, implement lazy CuPy/cuCIM path, and run GREEN**

Use `cucim.skimage.restoration.rolling_ball` on a CuPy array with `radius=radius_px` and `downscale=8` for large radii. Keep subtraction and clamping on GPU, then return float32 NumPy only at the TIFF boundary. Convert CUDA OOM to `GpuUnavailable("CUDA out of memory")`.

Add an optional dependency group without changing default installation:

```toml
[project.optional-dependencies]
gpu-cu12 = ["cupy-cuda12x>=13,<15", "cucim-cu12>=25.6,<27"]
```

- [ ] **Step 3: Add CPU/GPU equivalence contract**

Test fixed gradient-plus-spots arrays. Require `np.allclose(cpu, gpu, rtol=1e-5, atol=1e-4)` and identical thresholded masks. Return max absolute difference and validation timestamp for provenance.

- [ ] **Step 4: Run tests and commit**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_foxo1_gpu.py tests/test_hardware.py -q`  
Expected: CPU-only machine tests pass using fakes/skips; no CUDA import error.

```bash
git add src/ib4mask/foxo1_gpu.py tests/test_foxo1_gpu.py pyproject.toml
git commit -m "feat: add optional validated cuCIM backend"
```

### Task 4: Retina GMM, Threshold, Metrics, and Histogram Artifacts

**Files:**
- Create: `src/ib4mask/foxo1_gmm.py`
- Create: `tests/test_foxo1_gmm.py`

**Interfaces:**
- Produces: `Foxo1GmmResult`, `Foxo1PositiveMetrics`, `Foxo1HistogramArtifacts`.
- Produces: `fit_foxo1_gmm(values, retina_id, sample_cap=200_000, random_state=17)`.
- Produces: `quantify_foxo1_positive(image, territory, calibration, fitted)`.
- Produces: `write_foxo1_histogram_artifacts(...)`.

- [ ] **Step 1: Write failing three-component and boundary tests**

```python
def test_gmm_orders_components_and_uses_middle_strong_boundary():
    rng = np.random.default_rng(17)
    linear = np.expm1(np.concatenate([rng.normal(1, .08, 4000), rng.normal(2, .08, 3000), rng.normal(3, .08, 2000)]))
    result = fit_foxo1_gmm(linear, "R")
    assert result.log_means[0] < result.log_threshold < result.log_means[2]
    assert result.log_means[1] < result.log_threshold < result.log_means[2]
    assert result.linear_threshold == pytest.approx(np.expm1(result.log_threshold))
```

- [ ] **Step 2: Run RED and implement deterministic log1p GMM**

Reuse the stable Retina-ID seed pattern from `gmm.py`; fit `GaussianMixture(n_components=3, covariance_type="full", n_init=5, max_iter=500, reg_covar=1e-6, random_state=17)`. Solve the weighted-density equality between middle and strong means and fail visibly if no root lies between them.

- [ ] **Step 3: Write failing exact metric and artifact tests**

```python
def test_positive_metrics_use_only_thresholded_ib4_territory():
    image = np.array([[0, 2, 8], [1, 9, 10]], np.float32)
    territory = np.array([[0, 1, 1], [0, 1, 1]], bool)
    metrics, mask = quantify_with_threshold(image, territory, xy_um=0.5, threshold=8.5)
    assert metrics.foxo1_positive_pixel_count == 2
    assert metrics.foxo1_positive_area_um2 == pytest.approx(0.5)
    assert metrics.foxo1_positive_integrated_intensity == pytest.approx(19.0)
```

Require PNG/CSV/JSON to share bin edges, relative frequencies, component curves, and threshold. PNG contains a linear corrected-intensity panel and a log1p GMM panel.

- [ ] **Step 4: Implement metrics/artifacts, run GREEN, and commit**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_foxo1_gmm.py -q`  
Expected: all tests pass.

```bash
git add src/ib4mask/foxo1_gmm.py tests/test_foxo1_gmm.py
git commit -m "feat: add per-Retina FOXO1 GMM quantification"
```

### Task 5: Atomic Project Orchestration and Adaptive Z Execution

**Files:**
- Modify: `src/ib4mask/foxo1_ib4_union_project.py`
- Modify: `src/ib4mask/cli.py`
- Modify: `tests/test_foxo1_ib4_union_project.py`
- Modify: `tests/test_cli_browser_nuclei.py`

**Interfaces:**
- Consumes Tasks 1–4.
- Changes output root to `foxo1_rolling_ball_gmm_quantification` for the new callback.
- Preserves old root and old artifacts byte-for-byte.

- [ ] **Step 1: Write failing end-to-end synthetic Retina test**

Create three ch01 Z planes with gradients and strong spots, saved ch02 masks/GMMs, and valid ROIs. Assert the new normalized MIP, positive mask, histogram trio, QC PNG, quantification JSON, checksums, SUCCESS, and aggregate CSV exist; assert primary metrics match direct calculation.

- [ ] **Step 2: Run RED and extend configuration/output validation**

Add rolling-ball, GMM, backend, worker, and schema fields to config hashing. Update `_artifact_names` and `validate_retina_output` to require float32 normalized MIP, uint8 0/255 positive mask, histogram PNG/CSV/JSON, and new metric keys.

- [ ] **Step 3: Implement adaptive Z workers and GPU fallback**

At each Retina start call `detect_hardware()` and `choose_execution_plan()`. Use `ProcessPoolExecutor(max_workers=plan.z_workers)` for CPU multi-Z processing; each worker writes a temporary corrected-Z TIFF. Use sequential GPU Z processing unless VRAM planning explicitly permits more than one stream. Catch `GpuUnavailable`, clear that Retina's GPU temporary files, report the fallback, and retry once with CPU.

- [ ] **Step 4: Implement MIP, GMM, artifacts, aggregate CSV, and timing provenance**

Record per-stage monotonic durations with `time.perf_counter()`. Include hardware inventory, execution plan, backend, fallback, package versions, radius, downscale, GMM parameters, and citations in JSON/run config.

- [ ] **Step 5: Test atomicity, resume, old-output preservation, and commit**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_foxo1_ib4_union_project.py tests/test_cli_browser_nuclei.py -q`  
Expected: all tests pass; injected GMM/QC/GPU failures publish no SUCCESS; matching completed Retina resumes.

```bash
git add src/ib4mask/foxo1_ib4_union_project.py src/ib4mask/cli.py tests/test_foxo1_ib4_union_project.py tests/test_cli_browser_nuclei.py
git commit -m "feat: orchestrate rolling-ball FOXO1 project runs"
```

### Task 6: Browser Progress, Histograms, and New Primary Metrics

**Files:**
- Modify: `src/ib4mask/webapp.py`
- Modify: `src/ib4mask/static/index.html`
- Modify: `src/ib4mask/static/app.js`
- Modify: `src/ib4mask/static/style.css`
- Modify: `tests/test_annotations_preview_web.py`

**Interfaces:**
- `/api/foxo1-union-status` retains its URL and adds `hardware`, `execution_plan`, `backend`, and `stage_timings`.
- `/api/foxo1-union-results` returns `qc_url`, `histogram_url`, and new summary columns.

- [ ] **Step 1: Write failing Browser asset/API tests**

Assert visible wording contains `100 µm rolling-ball per Z`, `maximum-intensity projection`, and `per-Retina 3-component GMM`; assert result table contains positive area and integrated intensity and no longer labels corrected mean as primary. Assert QC and histogram routes reject path traversal.

- [ ] **Step 2: Run RED and implement API root/route changes**

Serve only validated files from `foxo1_rolling_ball_gmm_quantification/retinas/<retina>/`. Return hardware/backend details without exposing arbitrary paths.

- [ ] **Step 3: Implement UI changes**

Render hardware selection before the first Retina, live stage/tile/Z details, elapsed and estimated remaining time after the first completed Retina, two gallery cards per Retina, and primary table columns `FOXO1+ area`, `FOXO1+ fraction`, and `FOXO1+ integrated intensity`.

- [ ] **Step 4: Run tests, JavaScript syntax check, and commit**

Run:

```powershell
..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_annotations_preview_web.py -q
node --check src\ib4mask\static\app.js
```

Expected: pytest passes and Node exits 0.

```bash
git add src/ib4mask/webapp.py src/ib4mask/static tests/test_annotations_preview_web.py
git commit -m "feat: show rolling-ball FOXO1 results in Browser"
```

### Task 7: Reproducible Environments and Japanese Scientific Documentation

**Files:**
- Create: `docs/ja/11_FOXO1_RollingBall_GMM定量.md`
- Modify: `docs/ja/08_FOXO1定量.md`
- Modify: `docs/ja/09_論文Methodsと引用方法.md`
- Modify: `README_ja.md`
- Modify: `environments/environment.yml`
- Modify: `containers/Apptainer.def`
- Modify: `CITATION.cff`
- Test: `tests/test_documentation_contract.py`

**Interfaces:**
- Documents exact output schema and Methods wording from the approved design.

- [ ] **Step 1: Write failing documentation contract test**

```python
def test_japanese_rolling_ball_documentation_has_required_scientific_contract():
    text = Path("docs/ja/11_FOXO1_RollingBall_GMM定量.md").read_text(encoding="utf-8")
    for required in ("100 µm", "Sternberg", "scikit-image", "cuCIM", "GaussianMixture", "middle", "strong", "FOXO1陽性面積", "合計輝度"):
        assert required in text
```

- [ ] **Step 2: Run RED and write the Japanese guide**

Include Browser operation, architecture, per-function/package mapping, CPU/RAM/GPU detection, fallback rules, every output file, histogram/QC interpretation, limitations, Methods-ready paragraph, and full references from the approved spec.

- [ ] **Step 3: Update environments and citations**

Keep CPU environment mandatory. Document GPU as an optional CUDA 12 environment/extra; do not install CuPy/cuCIM on non-CUDA Windows. Add Sternberg, scikit-image, scikit-learn, NumPy, SciPy, ImageJ, and cuCIM software references.

- [ ] **Step 4: Run tests and commit**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest tests/test_documentation_contract.py -q`  
Expected: pass.

```bash
git add docs/ja README_ja.md environments containers CITATION.cff tests/test_documentation_contract.py
git commit -m "docs: document rolling-ball FOXO1 GMM workflow"
```

### Task 8: Full Verification and Real-data Acceptance

**Files:**
- Create: `docs/foxo1_rolling_ball_gmm_acceptance.md`
- Modify only if a verified defect is found: source/tests from Tasks 1–7.

- [ ] **Step 1: Run the complete automated suite**

Run: `..\TIFF\.venv\Scripts\python.exe -m pytest -q`  
Expected: zero failures.

- [ ] **Step 2: Run static/import checks**

Run exact `TIFF\ib4_mask.py` source-path import check, Python compilation, JavaScript syntax check, and `git diff --check`; all must exit 0.

- [ ] **Step 3: Run representative 1-Z, 3-Z, and 5-Z acceptance without touching the active project**

Use isolated acceptance project copies. Record hardware inventory, chosen workers/backend, peak RAM/VRAM, per-stage time, total time, radius pixels, GMM convergence/threshold, output validation, and hashes. On this Intel-only PC, verify visible CPU fallback reason; on CUDA-capable infrastructure, run CPU/GPU equivalence before accepting GPU results.

- [ ] **Step 4: Compare scientific outputs**

For each representative, inspect normalized MIP, positive mask, histogram/GMM overlay, and QC PNG; report FOXO1-positive area and integrated intensity. Confirm old outputs and annotations retain identical hashes.

- [ ] **Step 5: Write acceptance report and commit**

```bash
git add docs/foxo1_rolling_ball_gmm_acceptance.md
git commit -m "docs: validate rolling-ball FOXO1 GMM workflow"
```

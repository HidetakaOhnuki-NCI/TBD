# Browser-based 2D IB4 union FOXO1 quantification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a resumable Browser workflow that reproduces production per-z IB4 smoothing, forms a 2D logical union, maximum-projects ch01 FOXO1, and reports auditable per-Retina and aggregate measurements.

**Architecture:** A focused scientific core performs bounded-memory projection and measurement, while a project runner resolves existing IB4/GMM/ROI inputs, publishes each Retina atomically, and rebuilds aggregate state. The existing HTTP server receives a second independent background job with persisted status; the existing page renders readiness, progress, failures, QC images, and the result table without depending on DAPI or nucleus-model state.

**Tech Stack:** Python 3.11+, NumPy, SciPy, scikit-image, tifffile, Pillow, standard-library `http.server`, vanilla JavaScript/CSS, pytest.

## Global Constraints

- Use ch01 maximum-intensity projection; never use sum or mean projection.
- Smooth every available z plane with the existing `ib4mask.ib4_smoothing.smooth_ib4_plane` implementation and the resolved production `Ib4SmoothingConfig`.
- Combine smoothed z masks using logical OR and process incrementally; never allocate a float64 `(height, width, 3)` posterior cube or a full float stack.
- Define background as valid-Retina-ROI pixels outside the 2D IB4 union and use their median; fail visibly when that set is empty.
- Measure corrected pixels as `maximum(raw - background, 0)` and report corrected mean as the primary metric.
- Accept any positive matched plane count, including one, three, and five; reject missing, duplicated, mismatched, unreadable, or unsafe inputs.
- Write only below `<project>/foxo1_ib4_union_quantification`; do not modify annotations, original IB4 masks, nucleus outputs, or earlier FOXO1 outputs.
- Publish each Retina through `.work` and an atomic directory rename; require a validated `SUCCESS` marker before reporting completion.
- Skip matching valid Retina results on resume; require explicit overwrite to replace a valid matching result; invalidate only Retinas whose input or configuration hash changed.
- Do not generate ImageJ ROI files and do not use DAPI, nucleus labels, ML predictions, or model approval.
- All Browser-visible text remains English, consistent with the existing interface.

---

### Task 1: Extract the production IB4 smoothing input adapter

**Files:**
- Create: `src/ib4mask/ib4_smoothing_inputs.py`
- Modify: `src/ib4mask/nucleus_pipeline.py:15-18,209-265`
- Test: `tests/test_ib4_smoothing_inputs.py`
- Test: `tests/test_nucleus_pipeline.py`

**Interfaces:**
- Consumes: `NormalizationStats`, `posterior_from_gmm(values, normalization, components)`, the columns of `per_retina_GMM_summary.csv`, and a 2D ch02 array.
- Produces: `SavedIb4Gmm`, `load_saved_ib4_gmms(path: Path) -> dict[str, SavedIb4Gmm]`, and `write_ib4_positive_probability(values: np.ndarray, saved: SavedIb4Gmm, output: np.ndarray, tile_size: int) -> None`.

- [ ] **Step 1: Write failing adapter tests**

```python
def test_saved_gmm_adapter_writes_weak_plus_strong_probability_in_tiles(tmp_path):
    row = _saved_row("R_z00_ch02.tif")
    saved = SavedIb4Gmm.from_csv_row(row)
    values = np.arange(30, dtype=np.uint16).reshape(5, 6)
    actual = np.empty(values.shape, np.float32)
    write_ib4_positive_probability(values, saved, actual, tile_size=3)
    expected = posterior_from_gmm(values, saved.normalization, saved.components)[..., 1:].sum(axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

def test_saved_gmm_loader_rejects_duplicate_input_names(tmp_path):
    path = tmp_path / "per_retina_GMM_summary.csv"
    _write_rows(path, [_saved_row("R_z00_ch02.tif"), _saved_row("R_z00_ch02.tif")])
    with pytest.raises(ValueError, match="duplicate saved GMM"):
        load_saved_ib4_gmms(path)
```

- [ ] **Step 2: Run the focused tests and confirm the missing module failure**

Run: `python -m pytest tests/test_ib4_smoothing_inputs.py -q`

Expected: collection fails with `ModuleNotFoundError: No module named 'ib4mask.ib4_smoothing_inputs'`.

- [ ] **Step 3: Implement the typed loader and tile writer**

```python
@dataclass(frozen=True)
class SavedIb4Gmm:
    input_name: str
    normalization: dict[str, float]
    components: dict[str, tuple[float, float, float]]

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str]) -> "SavedIb4Gmm":
        roles = ("background", "weak_ib4_positive", "strong_ib4_positive")
        return cls(
            input_name=row["input_name"],
            normalization={
                "center": float(row["background_location"]),
                "scale": float(row["background_scale"]),
            },
            components={
                "means": tuple(float(row[f"{role}_mean"]) for role in roles),
                "variances": tuple(float(row[f"{role}_variance"]) for role in roles),
                "weights": tuple(float(row[f"{role}_weight"]) for role in roles),
            },
        )

def write_ib4_positive_probability(values, saved, output, tile_size):
    if values.shape != output.shape or output.dtype != np.float32:
        raise ValueError("IB4 values and float32 probability output must share shape")
    for y0 in range(0, values.shape[0], tile_size):
        y1 = min(y0 + tile_size, values.shape[0])
        posterior = posterior_from_gmm(values[y0:y1], saved.normalization, saved.components)
        output[y0:y1] = posterior[..., 1] + posterior[..., 2]
```

- [ ] **Step 4: Replace the private reconstruction in `nucleus_pipeline.py` with the adapter**

Use `load_saved_ib4_gmms(project_root / "per_retina_GMM_summary.csv")`; for each plane retrieve `saved = gmms[plane.ch02.name]`, create the existing float32 memmap plane, and call `write_ib4_positive_probability(ib4, saved, ib4_probability[plane_number], config.nuclei.prediction_tile_size)`. Preserve the existing `smooth_ib4_plane` call and progress messages.

- [ ] **Step 5: Run regression tests**

Run: `python -m pytest tests/test_ib4_smoothing_inputs.py tests/test_ib4_smoothing.py tests/test_nucleus_pipeline.py -q`

Expected: all tests pass and the nucleus pipeline produces byte-identical smoothed masks for the existing fixtures.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/ib4_smoothing_inputs.py src/ib4mask/nucleus_pipeline.py tests/test_ib4_smoothing_inputs.py tests/test_nucleus_pipeline.py
git commit -m "refactor: share saved IB4 smoothing inputs"
```

### Task 2: Build the bounded-memory 2D scientific core

**Files:**
- Create: `src/ib4mask/foxo1_ib4_union.py`
- Create: `tests/test_foxo1_ib4_union.py`

**Interfaces:**
- Consumes: ordered 2D ch01 planes, ordered 2D smoothed Boolean masks, one 2D valid ROI, and `PhysicalCalibration`.
- Produces: `Foxo1Ib4UnionMetrics`, `update_union_and_maximum(union, maximum, smooth_mask, foxo1_plane) -> None`, and `quantify_2d_union(maximum, union, valid_roi, calibration) -> Foxo1Ib4UnionMetrics`.

- [ ] **Step 1: Write exact projection tests for one, three, and five planes**

```python
@pytest.mark.parametrize("plane_count", [1, 3, 5])
def test_logical_union_and_maximum_projection_are_pixel_exact(plane_count):
    union = np.zeros((3, 4), bool)
    maximum = np.zeros((3, 4), np.uint16)
    masks, planes = [], []
    for z in range(plane_count):
        mask = np.zeros((3, 4), bool); mask[z % 3, z % 4] = True
        plane = np.full((3, 4), z + 2, np.uint16); plane[2, 3] = 20 + z
        masks.append(mask); planes.append(plane)
        update_union_and_maximum(union, maximum, mask, plane)
    np.testing.assert_array_equal(union, np.logical_or.reduce(masks))
    np.testing.assert_array_equal(maximum, np.maximum.reduce(planes))
```

- [ ] **Step 2: Write exact measurement tests**

```python
def test_metrics_use_roi_outside_union_median_and_clip_corrected_pixels():
    maximum = np.array([[2, 4, 8], [10, 20, 65535]], np.uint16)
    roi = np.array([[1, 1, 1], [1, 1, 0]], bool)
    union = np.array([[0, 0, 1], [0, 1, 1]], bool)
    result = quantify_2d_union(maximum, union, roi, PhysicalCalibration(0.5, None, None))
    assert result.background_intensity == 4.0  # median of 2, 4, 10
    assert result.ib4_positive_pixel_count == 2
    assert result.ib4_positive_area_um2 == 0.5
    assert result.raw_mean == 14.0
    assert result.raw_maximum == 20.0
    assert result.corrected_mean == 10.0
    assert result.corrected_integrated == 20.0
    assert result.saturated_pixel_count == 0

def test_no_background_pixels_is_explicit_failure():
    with pytest.raises(ValueError, match="no valid background pixels"):
        quantify_2d_union(np.ones((2, 2), np.uint16), np.ones((2, 2), bool), np.ones((2, 2), bool), PhysicalCalibration(1, None, None))
```

- [ ] **Step 3: Run tests and confirm missing symbols**

Run: `python -m pytest tests/test_foxo1_ib4_union.py -q`

Expected: collection fails because `foxo1_ib4_union` does not exist.

- [ ] **Step 4: Implement minimal projection and metric dataclass**

```python
@dataclass(frozen=True)
class Foxo1Ib4UnionMetrics:
    valid_roi_pixel_count: int
    valid_roi_area_um2: float
    ib4_positive_pixel_count: int
    ib4_positive_area_um2: float
    ib4_positive_roi_fraction: float
    raw_mean: float
    raw_median: float
    raw_maximum: float
    raw_integrated: float
    background_intensity: float
    corrected_mean: float
    corrected_median: float
    corrected_maximum: float
    corrected_integrated: float
    saturated_pixel_count: int
    saturated_pixel_fraction: float

def update_union_and_maximum(union, maximum, smooth_mask, foxo1_plane):
    if union.shape != maximum.shape or union.shape != smooth_mask.shape or union.shape != foxo1_plane.shape:
        raise ValueError("union, maximum, smoothed IB4, and FOXO1 shapes must match")
    np.logical_or(union, smooth_mask, out=union)
    np.maximum(maximum, to_analysis_uint16(foxo1_plane), out=maximum)
```

In `quantify_2d_union`, intersect `union & valid_roi`, compute the background from `valid_roi & ~union`, subtract into a float32 corrected image using `np.maximum(maximum.astype(np.float32) - background, 0)`, and compute all raw/corrected statistics only on the intersected mask. Count saturation against `np.iinfo(np.uint16).max`.

- [ ] **Step 5: Run core tests**

Run: `python -m pytest tests/test_foxo1_ib4_union.py -q`

Expected: all parameterized projection, ROI, median-background, clipping, saturation, and empty-background tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/foxo1_ib4_union.py tests/test_foxo1_ib4_union.py
git commit -m "feat: add 2D IB4 union FOXO1 core"
```

### Task 3: Resolve and validate per-Retina production inputs

**Files:**
- Create: `src/ib4mask/foxo1_ib4_union_project.py`
- Create: `tests/test_foxo1_ib4_union_project.py`

**Interfaces:**
- Consumes: `AnnotationProject`, `discover_retina_stacks`, `annotation_paths`, `output_paths`, saved GMMs, and `Ib4SmoothingConfig`.
- Produces: `Foxo1Ib4UnionConfig`, `RetinaUnionInputs`, `resolve_retina_union_inputs(project, input_dir, metadata_dir, config) -> list[RetinaUnionInputs]`, `config_hash(config) -> str`, and `input_hash(inputs) -> str`.

- [ ] **Step 1: Write resolver contract tests**

```python
def test_resolver_orders_z_and_requires_matching_ch01_mask_roi_and_gmm(project_fixture):
    resolved = resolve_retina_union_inputs(project_fixture.project, project_fixture.inputs, project_fixture.metadata, Foxo1Ib4UnionConfig())
    assert [p.z_index for p in resolved[0].planes] == [0, 2, 4]
    assert [p.ch01.name for p in resolved[0].planes] == ["R_z00_ch01.tif", "R_z02_ch01.tif", "R_z04_ch01.tif"]
    assert all(p.ib4_mask.is_file() and p.valid_roi.is_file() for p in resolved[0].planes)

@pytest.mark.parametrize("missing", ["ch01", "ib4_mask", "valid_roi", "gmm", "metadata"])
def test_resolver_reports_the_exact_missing_input(project_fixture, missing):
    project_fixture.remove(missing)
    with pytest.raises((FileNotFoundError, ValueError), match=missing.replace("_", " ")):
        resolve_retina_union_inputs(project_fixture.project, project_fixture.inputs, project_fixture.metadata, Foxo1Ib4UnionConfig())
```

- [ ] **Step 2: Run resolver tests and confirm failure**

Run: `python -m pytest tests/test_foxo1_ib4_union_project.py -k resolver -q`

Expected: import fails for the new project module.

- [ ] **Step 3: Implement exact configuration and input types**

```python
@dataclass(frozen=True)
class Foxo1Ib4UnionConfig:
    schema_version: int = 1
    probability_tile_size: int = 2048
    qc_low_percentile: float = 1.0
    qc_high_percentile: float = 99.5
    qc_corrected_high_percentile: float = 99.0
    ib4: Ib4SmoothingConfig = field(default_factory=Ib4SmoothingConfig)

@dataclass(frozen=True)
class RetinaUnionPlaneInput:
    z_index: int
    ch01: Path
    ch02: Path
    ib4_mask: Path
    valid_roi: Path
    gmm: SavedIb4Gmm

@dataclass(frozen=True)
class RetinaUnionInputs:
    retina_id: str
    planes: tuple[RetinaUnionPlaneInput, ...]
    calibration: PhysicalCalibration
    metadata_path: Path
    fingerprints: tuple[SourceFingerprint, ...]
```

Resolve selected ch02 names through `discover_retina_stacks`; map each plane to `results/<stem>_IB4_mask.tif`, `annotation_paths(...).valid_roi`, and the saved GMM keyed by exact ch02 filename. Reject repeated z, differing shapes, differing ROI content across planes, paths outside the resolved input/project roots, and nonpositive plane counts. Hash canonical sorted JSON containing source size/mtime/path, GMM values, metadata fingerprint, software version, and config.

- [ ] **Step 4: Add hash stability and invalidation tests**

```python
def test_input_hash_is_stable_but_changes_with_one_source_fingerprint(project_fixture):
    first = _one_resolved(project_fixture)
    assert input_hash(first) == input_hash(first)
    project_fixture.touch_ch01(z=2)
    second = _one_resolved(project_fixture)
    assert input_hash(second) != input_hash(first)

def test_config_hash_changes_when_smoothing_parameter_changes():
    a = Foxo1Ib4UnionConfig()
    b = replace(a, ib4=replace(a.ib4, smoothing_band_um=a.ib4.smoothing_band_um + 0.1))
    assert config_hash(a) != config_hash(b)
```

- [ ] **Step 5: Run resolver suite**

Run: `python -m pytest tests/test_foxo1_ib4_union_project.py -k "resolver or hash" -q`

Expected: all resolver and fingerprint/config invalidation tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/foxo1_ib4_union_project.py tests/test_foxo1_ib4_union_project.py
git commit -m "feat: validate FOXO1 union project inputs"
```

### Task 4: Process and atomically publish one Retina

**Files:**
- Modify: `src/ib4mask/foxo1_ib4_union_project.py`
- Modify: `src/ib4mask/foxo1_ib4_union.py`
- Test: `tests/test_foxo1_ib4_union_project.py`

**Interfaces:**
- Consumes: `RetinaUnionInputs`, `Foxo1Ib4UnionConfig`, `write_ib4_positive_probability`, `smooth_ib4_plane`, `update_union_and_maximum`, and `quantify_2d_union`.
- Produces: `RetinaUnionResult`, `process_retina_union(inputs, output_root, config, overwrite=False, progress_callback=None) -> RetinaUnionResult`, `validate_retina_output(path, expected_input_hash, expected_config_hash) -> dict`, and the complete per-Retina artifact contract.

- [ ] **Step 1: Write an end-to-end three-plane Retina test**

```python
def test_process_retina_writes_valid_atomic_artifacts(project_fixture):
    inputs = _one_resolved(project_fixture, plane_count=3)
    result = process_retina_union(inputs, project_fixture.output, Foxo1Ib4UnionConfig(probability_tile_size=2))
    retina = result.output_dir
    assert tifffile.imread(retina / "R_smooth_IB4_union_2D_mask.tif").dtype == np.uint8
    assert set(np.unique(tifffile.imread(retina / "R_smooth_IB4_union_2D_mask.tif"))) <= {0, 255}
    assert tifffile.imread(retina / "R_FOXO1_max_projection.tif").dtype == np.uint16
    assert tifffile.imread(retina / "R_FOXO1_background_corrected.tif").dtype == np.float32
    assert (retina / "R_FOXO1_IB4_union_QC.png").is_file()
    assert (retina / "R_quantification.json").is_file()
    assert (retina / "checksums.sha256").is_file()
    assert (retina / "SUCCESS").is_file()
    assert not (project_fixture.output / ".work" / "R").exists()
```

- [ ] **Step 2: Run the test and confirm `process_retina_union` is missing**

Run: `python -m pytest tests/test_foxo1_ib4_union_project.py::test_process_retina_writes_valid_atomic_artifacts -q`

Expected: import or attribute failure for `process_retina_union`.

- [ ] **Step 3: Implement incremental per-plane processing**

For each ordered plane, memory-map ch01, ch02, ROI, and original mask; allocate only 2D `uint16 maximum`, Boolean `union`, and a tile-sized float32 probability buffer. Fill a 2D float32 probability memmap under `.work/<retina>/`, call `write_ib4_positive_probability`, then `smooth_ib4_plane(strong, probability, roi, xy_um, config.ib4)`, and immediately call `update_union_and_maximum`. Close each TIFF memmap before advancing. Record every plane's topology metrics and QC reasons in JSON.

- [ ] **Step 4: Implement artifacts, QC, checksums, and atomic publication**

Write mask as uint8 0/255, maximum as uint16 analysis units, and corrected projection as float32. Build the PNG with grayscale FOXO1, green union boundary/fill, fixed yellow-to-red corrected-intensity overlay, darkened out-of-ROI pixels, and a caption containing Retina ID, z count, background, corrected mean, IB4 area, version, and config-hash prefix. Store display percentiles/limits, ordered z IDs, metrics, smoothing metrics, hashes, completion UTC, and version in JSON. SHA-256 every artifact; validate dtypes, shapes, checksums, JSON hashes, and `SUCCESS`, then rename `.work/<retina>` to `retinas/<retina>` with `Path.replace` only after the final directory does not exist.

- [ ] **Step 5: Add interruption, checksum, and overwrite tests**

```python
def test_interruption_never_publishes_success(project_fixture, monkeypatch):
    monkeypatch.setattr(project_module, "write_qc_png", Mock(side_effect=RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        process_retina_union(_one_resolved(project_fixture), project_fixture.output, Foxo1Ib4UnionConfig())
    assert not (project_fixture.output / "retinas" / "R" / "SUCCESS").exists()

def test_valid_matching_output_is_skipped_and_overwrite_is_explicit(project_fixture):
    first = process_retina_union(_one_resolved(project_fixture), project_fixture.output, Foxo1Ib4UnionConfig())
    second = process_retina_union(_one_resolved(project_fixture), project_fixture.output, Foxo1Ib4UnionConfig())
    assert second.status == "skipped"
    with pytest.raises(FileExistsError, match="--overwrite"):
        process_retina_union(_changed_inputs(project_fixture), project_fixture.output, Foxo1Ib4UnionConfig())

def test_insufficient_free_space_fails_before_publication(project_fixture, monkeypatch):
    monkeypatch.setattr(project_module.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="insufficient disk space"):
        process_retina_union(_one_resolved(project_fixture), project_fixture.output, Foxo1Ib4UnionConfig())
    assert not (project_fixture.output / "retinas" / "R" / "SUCCESS").exists()
```

Estimate the required bytes from the image dimensions and documented output dtypes, add 20% headroom plus 64 MiB, and compare it with `shutil.disk_usage(output_root).free` before creating the Retina work arrays. The error must include required and available byte counts.

- [ ] **Step 6: Run all core/project tests**

Run: `python -m pytest tests/test_foxo1_ib4_union.py tests/test_foxo1_ib4_union_project.py -q`

Expected: all tests pass, including atomic failure, checksum rejection, resume skip, changed-input protection, dtype, QC metadata, and 0/255 mask checks.

- [ ] **Step 7: Commit**

```bash
git add src/ib4mask/foxo1_ib4_union.py src/ib4mask/foxo1_ib4_union_project.py tests/test_foxo1_ib4_union_project.py
git commit -m "feat: publish atomic per-Retina FOXO1 results"
```

### Task 5: Add resumable project orchestration and aggregate outputs

**Files:**
- Modify: `src/ib4mask/foxo1_ib4_union_project.py`
- Modify: `tests/test_foxo1_ib4_union_project.py`

**Interfaces:**
- Consumes: all per-Retina interfaces from Tasks 3-4.
- Produces: `Foxo1Ib4UnionProjectResult`, `inspect_foxo1_union_run(project_dir) -> dict[str, Any]`, and `run_foxo1_ib4_union_project(project, input_dir, metadata_dir, config=None, overwrite=False, progress_callback=None) -> Foxo1Ib4UnionProjectResult`.

- [ ] **Step 1: Write orchestration and preservation tests**

```python
def test_project_runner_reports_progress_rebuilds_aggregates_and_preserves_existing_files(study_fixture):
    protected = study_fixture.snapshot(["annotations", "results", "endothelial_nuclei", "foxo1_quantification"])
    progress = []
    result = run_foxo1_ib4_union_project(study_fixture.project, study_fixture.inputs, study_fixture.metadata, progress_callback=lambda *x: progress.append(x))
    assert result.retina_count == 3
    assert progress[-1][1:3] == (3, 3)
    assert _csv_ids(result.output_dir / "retina_summary.csv") == ["R1", "R3", "R5"]
    assert json.loads((result.output_dir / "run_state.json").read_text())["state"] == "complete"
    assert study_fixture.snapshot(protected.keys()) == protected
```

- [ ] **Step 2: Run the orchestration test and verify failure**

Run: `python -m pytest tests/test_foxo1_ib4_union_project.py -k project_runner -q`

Expected: missing `run_foxo1_ib4_union_project`.

- [ ] **Step 3: Implement the runner and persisted state**

At start, atomically write `run_state.json` with `state=running`, selected Retina IDs, completed IDs discovered by `validate_retina_output`, failed mapping, hashes, and output directory. After each Retina, update state and invoke `progress_callback("2D IB4 union and FOXO1 quantification", completed, total, retina_id)`. Continue after an individual Retina error, retaining successful results. At the end rebuild `retina_summary.csv`, `run_config.json`, `input_checksums.csv`, and root `SHA256SUMS.txt` from validated per-Retina JSON only. Set state to `complete` only when all selected Retina directories validate; otherwise set `failed` and raise a summary exception after writing state.

- [ ] **Step 4: Add resume and partial-failure tests**

```python
def test_restart_skips_valid_retina_and_retries_only_failed_retina(study_fixture, monkeypatch):
    calls = []
    monkeypatch.setattr(project_module, "process_retina_union", _record_and_fail_once(calls, "R3"))
    with pytest.raises(RuntimeError, match="R3"):
        run_foxo1_ib4_union_project(study_fixture.project, study_fixture.inputs, study_fixture.metadata)
    run_foxo1_ib4_union_project(study_fixture.project, study_fixture.inputs, study_fixture.metadata)
    assert calls.count("R1") == 1
    assert calls.count("R5") == 1
    assert calls.count("R3") == 2
```

- [ ] **Step 5: Run project suite**

Run: `python -m pytest tests/test_foxo1_ib4_union_project.py -q`

Expected: all orchestration, persisted-status, resume, invalidation, aggregate, preservation, and partial-failure tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/foxo1_ib4_union_project.py tests/test_foxo1_ib4_union_project.py
git commit -m "feat: orchestrate resumable FOXO1 union runs"
```

### Task 6: Expose an independent Browser background job and result APIs

**Files:**
- Modify: `src/ib4mask/webapp.py:21-65,329-700`
- Modify: `src/ib4mask/cli.py:320-347`
- Modify: `tests/test_annotations_preview_web.py`
- Modify: `tests/test_cli.py`

**Interfaces:**
- Consumes: `inspect_foxo1_union_run`, a callback injected as `foxo1_union_callback(report, overwrite)`, persisted run state, QC/result files.
- Produces: project payload keys `foxo1_union_ready`, `foxo1_union_status`, `foxo1_union_detail`, and `foxo1_union_output_dir`; endpoints `POST /api/foxo1-union`, `GET /api/foxo1-union-status`, `GET /api/foxo1-union-results`, and `GET /foxo1-union/qc/<retina_id>.png`.

- [ ] **Step 1: Write backend endpoint tests**

```python
def test_foxo1_union_endpoint_runs_independent_background_callback(tmp_project):
    calls = []
    def quantify(report, overwrite):
        calls.append(overwrite)
        report("2D IB4 union and FOXO1 quantification", 1, 1, "R")
        _write_valid_union_result(tmp_project)
    server = create_server(tmp_project, port=0, foxo1_union_callback=quantify)
    response = _post(server, "/api/foxo1-union", {"overwrite": False})
    assert response.status == 202
    status = _wait_for_state(server, "/api/foxo1-union-status", "complete")
    assert calls == [False]
    assert status["progress"] == 100

def test_foxo1_union_rejects_not_ready_and_concurrent_requests(tmp_project):
    assert _post(tmp_project.server, "/api/foxo1-union", {}).status == 409
    _mark_ib4_results_ready(tmp_project)
    assert _post(tmp_project.server, "/api/foxo1-union", {}).status == 202
    assert _post(tmp_project.server, "/api/foxo1-union", {}).status == 409
```

- [ ] **Step 2: Run endpoint tests and confirm signature/404 failures**

Run: `python -m pytest tests/test_annotations_preview_web.py -k foxo1_union -q`

Expected: `create_server` rejects the new callback or endpoints return 404.

- [ ] **Step 3: Implement the second job state and safe file serving**

Add a separate lock/state dictionary initialized from `inspect_foxo1_union_run` so Browser restart shows persisted completed/failed counts. POST accepts only a Boolean `overwrite`, requires `_ib4_results_ready(project)`, reserves one daemon thread, and returns 409 for a concurrent run or changed valid output without overwrite. Results API parses only the validated aggregate CSV/JSON. QC route validates `retina_id` against result rows and constructs the path below the fixed output root; never accept a caller-supplied filesystem path.

- [ ] **Step 4: Wire the annotation command callback in `cli.py`**

```python
def foxo1_union_callback(progress_callback, overwrite: bool) -> None:
    run_foxo1_ib4_union_project(
        project,
        Path(project.input_dir).resolve(),
        Path(project.input_dir).resolve() / "MetaData",
        overwrite=overwrite,
        progress_callback=progress_callback,
    )

server = create_server(
    project,
    host=args.host,
    port=args.port,
    analysis_callback=analyze_callback,
    foxo1_union_callback=foxo1_union_callback,
)
```

- [ ] **Step 5: Run backend and CLI tests**

Run: `python -m pytest tests/test_annotations_preview_web.py tests/test_cli.py -q`

Expected: all tests pass; existing `/api/analyze` behavior remains unchanged and the FOXO1 job reports persisted readiness/progress/errors.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/webapp.py src/ib4mask/cli.py tests/test_annotations_preview_web.py tests/test_cli.py
git commit -m "feat: expose FOXO1 union Browser job"
```

### Task 7: Add the Browser controls, progress, QC gallery, and aggregate table

**Files:**
- Modify: `src/ib4mask/static/index.html`
- Modify: `src/ib4mask/static/app.js`
- Modify: `src/ib4mask/static/style.css`
- Modify: `tests/test_annotations_preview_web.py`

**Interfaces:**
- Consumes: Task 6 payload and endpoints.
- Produces: button `foxo1-union-run`, optional explicit overwrite checkbox `foxo1-union-overwrite`, progress region, failed-Retina list, output path, QC gallery, and sortable results table led by corrected mean.

- [ ] **Step 1: Write static asset and UI-state tests**

```python
def test_browser_assets_include_foxo1_union_workflow_and_maximum_wording():
    html = static_asset("index.html").decode()
    js = static_asset("app.js").decode()
    for control in ("foxo1-union-run", "foxo1-union-progress", "foxo1-union-gallery", "foxo1-union-table"):
        assert f'id="{control}"' in html
    assert "Generate 2D IB4 union and quantify FOXO1" in html
    assert "maximum-intensity projection" in html
    assert "/api/foxo1-union-status" in js
    assert "/api/foxo1-union-results" in js
    assert "corrected_mean" in js
    assert "nuclear FOXO1" not in html + js
```

- [ ] **Step 2: Run static tests and confirm missing controls**

Run: `python -m pytest tests/test_annotations_preview_web.py -k "browser_assets_include_foxo1_union or browser_visible_text" -q`

Expected: missing control assertions fail.

- [ ] **Step 3: Implement workflow markup and styling**

Place the new action after IB4 analysis results and before the nucleus-import section. Include readiness guidance, button, unchecked overwrite checkbox with warning, native progress element, stage/detail/error areas, output path in `<code>`, failed list, responsive QC grid, and table headings for Retina, z planes, valid area, IB4 area/fraction, background, raw mean/median/max/integrated, corrected mean/median/max/integrated, and saturation.

- [ ] **Step 4: Implement UI state and polling**

Add `foxo1UnionStatus` to state. Disable the button unless `ib4_results_ready` and no analysis/annotation/FOXO1 job is active. POST `{overwrite: checkbox.checked}`. Poll status every 1000 ms while queued/running, refresh project/results at completion, show per-Retina errors without discarding completed gallery items, and resume polling during `initialize()` when persisted state is active. Render QC URLs with cache-busting query strings and sort table rows by Retina ID while visually emphasizing `corrected_mean` as primary.

- [ ] **Step 5: Run Browser tests**

Run: `python -m pytest tests/test_annotations_preview_web.py -q`

Expected: all existing annotation/GMM/nucleus-review tests and all new FOXO1 Browser tests pass; visible text remains English-only.

- [ ] **Step 6: Commit**

```bash
git add src/ib4mask/static/index.html src/ib4mask/static/app.js src/ib4mask/static/style.css tests/test_annotations_preview_web.py
git commit -m "feat: add FOXO1 union Browser results UI"
```

### Task 8: Document, regression-test, and perform representative real-data acceptance

**Files:**
- Modify: `README.md`
- Modify: `docs/æ—¥æœ¬èªž_Biowulfç§»è¡Œã‚¬ã‚¤ãƒ‰.md`
- Modify: `é€²æ—çŠ¶æ³.md`
- Create: `docs/foxo1_ib4_union_acceptance.md`
- Test: `tests/test_foxo1_ib4_union_project.py`

**Interfaces:**
- Consumes: the complete Browser workflow and the prior Biowulf smoothed-mask outputs.
- Produces: user-facing operating/interpretation documentation and a reproducible acceptance record for one-, three-, and five-plane Retinas.

- [ ] **Step 1: Add the full preservation regression**

```python
def test_complete_union_run_changes_only_its_output_directory(study_fixture):
    before = _sha256_tree(study_fixture.project_dir, exclude={"foxo1_ib4_union_quantification"})
    run_foxo1_ib4_union_project(study_fixture.project, study_fixture.inputs, study_fixture.metadata)
    after = _sha256_tree(study_fixture.project_dir, exclude={"foxo1_ib4_union_quantification"})
    assert after == before
```

- [ ] **Step 2: Run the full automated suite**

Run: `python -m pytest -q`

Expected: all existing 343 tests plus the new tests pass with zero failures.

- [ ] **Step 3: Write exact operating and interpretation documentation**

Document: start the existing `ib4_mask.py annotate ...` Browser; complete per-Retina IB4 analysis; click `Generate 2D IB4 union and quantify FOXO1`; leave overwrite unchecked for resume; read corrected mean as the primary intensity; find outputs at the absolute project path plus `foxo1_ib4_union_quantification`; and understand that the result is FOXO1 in 2D smoothed IB4-positive territory, not nuclear, single-cell, or nucleus/cytoplasm-resolved FOXO1. Describe maximum projection, logical OR, background median, corrected clipping, TIFF dtypes, checksums, failure recovery, and overwrite semantics.

- [ ] **Step 4: Run representative one-, three-, and five-plane acceptance**

Select three real Retinas with 1, 3, and 5 available z planes. For each, independently recompute `np.logical_or.reduce(per_z_smoothed_masks)` and `np.maximum.reduce(ch01_planes)` in a read-only verification script and require pixel-exact equality with the saved union/MIP. Compare every local per-z smoothed mask against the Biowulf output made from the same source fingerprints and config hash; record file paths, SHA-256 values, differing-pixel count, and maximum absolute difference in `docs/foxo1_ib4_union_acceptance.md`. Any nonzero mismatch blocks full-study execution until its cause is written in that document and resolved or explicitly accepted.

- [ ] **Step 5: Smoke-test the real Browser workflow**

Start: `ib4-mask annotate INPUT --project PROJECT`

Expected: the page opens; readiness is accurate; the job progresses Retina by Retina; restart resumes; each QC PNG loads; corrected mean matches `retina_summary.csv`; the output directory contains only validated Retinas plus the five aggregate files.

- [ ] **Step 6: Re-run full tests and inspect repository scope**

Run: `python -m pytest -q`

Expected: zero failures.

Run: `git status --short`

Expected: only the documented implementation, tests, documentation, and representative acceptance record are changed; no generated real-data TIFF/PNG/CSV artifacts are staged.

- [ ] **Step 7: Commit**

```bash
git add README.md docs/æ—¥æœ¬èªž_Biowulfç§»è¡Œã‚¬ã‚¤ãƒ‰.md é€²æ—çŠ¶æ³.md docs/foxo1_ib4_union_acceptance.md tests/test_foxo1_ib4_union_project.py
git commit -m "docs: validate FOXO1 union workflow"
```

### Task 9: Final review gate

**Files:**
- Review: all files changed in Tasks 1-8

**Interfaces:**
- Consumes: the completed implementation and approved design.
- Produces: a review-ready branch with evidence that every acceptance criterion is met.

- [ ] **Step 1: Run targeted scientific tests**

Run: `python -m pytest tests/test_ib4_smoothing_inputs.py tests/test_foxo1_ib4_union.py tests/test_foxo1_ib4_union_project.py -q`

Expected: all tests pass.

- [ ] **Step 2: Run Browser and preservation tests**

Run: `python -m pytest tests/test_annotations_preview_web.py tests/test_cli.py -q`

Expected: all tests pass.

- [ ] **Step 3: Run the complete suite and review the diff**

Run: `python -m pytest -q`

Expected: zero failures.

Run: `git diff --check HEAD~8..HEAD`

Expected: no whitespace errors.

Run: `git log --oneline -9`

Expected: the specification commit plus eight focused implementation commits are present.

- [ ] **Step 4: Verify scientific interpretation in every surface**

Search: `rg -n "sum projection|mean projection|nuclear FOXO1|nuclear-to-cytoplasmic" src README.md docs é€²æ—çŠ¶æ³.md`

Expected: no new code or UI claims sum/mean projection, nuclear FOXO1, or nuclear-to-cytoplasmic specificity; documentation mentions excluded interpretations only as explicit limitations.

- [ ] **Step 5: Request code review**

Use `superpowers:requesting-code-review` with the approved design, this implementation plan, the test transcript, and `docs/foxo1_ib4_union_acceptance.md`. Do not start the complete-study run until review findings are resolved and the representative real-data acceptance gate passes.

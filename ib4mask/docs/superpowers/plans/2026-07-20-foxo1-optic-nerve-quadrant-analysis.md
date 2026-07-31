# FOXO1 Optic-Nerve Quadrant Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add optic-nerve point annotation and a separately runnable four-quadrant FOXO1 analysis that emits `foxo1_quadrant_summary.csv` while preserving the existing whole-Retina outputs.

**Architecture:** Extend the backward-compatible annotation document, keep geometry and quantification in a pure NumPy/SciPy module, and place filesystem validation/atomic publishing in a focused project module. The active MIP-FDR browser receives independent API state and a final UI section that reuses validated q-value, corrected-MIP, IB4-union, and valid-ROI artifacts.

**Tech Stack:** Python 3.12, NumPy, SciPy ndimage/optimize, tifffile, Pillow, vanilla JavaScript/Canvas, local HTTP server, pytest

## Global Constraints

- Two infinite straight lines must pass exactly through the annotated optic nerve point.
- Optimize the four `Retina ROI - Exclusion ROI` areas for minimum relative squared imbalance; exact equality is not promised.
- Label regions Q1-Q4 clockwise from the positive ray of line 1.
- FOXO1 candidates satisfy `q <= 0.05`; retain 8-connected components only when physical area is strictly `> 1.0 um2` before quadrant splitting.
- Use the existing nonnegative rolling-ball-corrected FOXO1 image.
- Do not change `retina_summary.csv` or `territory_foxo1_totals.csv`.
- Write the independent `<project>/foxo1_mip_fdr_quantification/foxo1_quadrant_summary.csv` atomically.
- Existing schema version 1 annotations and whole-Retina workflows remain valid.
- No analysis output is silently overwritten; conflicting hashes require explicit overwrite.

---

### Task 1: Optic nerve annotation schema

**Files:**
- Modify: `src/ib4mask/annotations.py`
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/annotations.py`
- Modify: `tests/test_annotations.py`
- Modify: `.worktrees/foxo1-mip-fdr/tests/test_annotations_preview_web.py`

**Interfaces:**
- Produces: `AnnotationDocument.optic_nerve: list[float] | None`; `load_annotation()` accepts schema 1 and 2; `save_annotation()` writes validated schema 2 when a point exists.

- [ ] Add failing tests that load schema 1 without a point, round-trip schema 2 with `[x, y]`, and reject nonfinite/out-of-image points.
- [ ] Run the focused tests and confirm failures mention the missing `optic_nerve` support.
- [ ] Implement optional point parsing/validation without changing stroke rasterization or valid-ROI TIFF generation.
- [ ] Run the focused tests and confirm they pass.
- [ ] Commit the schema slice with message `feat: persist optic nerve annotation point`.

### Task 2: Pure quadrant geometry and quantification

**Files:**
- Create: `.worktrees/foxo1-mip-fdr/src/ib4mask/foxo1_quadrants.py`
- Create: `.worktrees/foxo1-mip-fdr/tests/test_foxo1_quadrants.py`

**Interfaces:**
- Produces: `optimize_quadrant_lines(valid_roi, optic_nerve) -> QuadrantGeometry`; `quadrant_labels(shape, geometry) -> uint8 array`; `select_foxo1_components(q_values, territory, xy_um, q_threshold=0.05, minimum_area_um2=1.0) -> bool array`; `quantify_quadrants(corrected, valid_roi, ib4_union, selected_foxo1, geometry, xy_um) -> list[QuadrantMetrics]`.

- [ ] Write failing tests for deterministic Q1-Q4 labeling, asymmetric/excluded masks, off-center points, finite area-balance output, q exactly 0.05, strict component area `>1.0`, a component crossing a quadrant boundary, normalization formulas, and zero denominators.
- [ ] Run `test_foxo1_quadrants.py` and confirm import/function failures.
- [ ] Implement deterministic coarse angular search plus local refinement, tie-breaking, component filtering before quadrant splitting, and metric dataclasses.
- [ ] Run `test_foxo1_quadrants.py` and confirm all tests pass.
- [ ] Commit with message `feat: add optic nerve quadrant geometry and metrics`.

### Task 3: Quadrant project orchestration and artifacts

**Files:**
- Create: `.worktrees/foxo1-mip-fdr/src/ib4mask/foxo1_quadrant_project.py`
- Create: `.worktrees/foxo1-mip-fdr/tests/test_foxo1_quadrant_project.py`
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/foxo1_mip_fdr_project.py`

**Interfaces:**
- Consumes: the Task 2 pure functions and existing validated MIP-FDR artifacts.
- Produces: `inspect_foxo1_quadrant_run(project_dir) -> dict`; `run_foxo1_quadrant_project(project, overwrite=False, progress_callback=None) -> Path`; per-Retina JSON/QC/checksums/SUCCESS; root `foxo1_quadrant_summary.csv`.

- [ ] Write failing project tests for input resolution, missing optic points, four ordered rows per Retina, exact formulas, atomic reuse, overwrite guard, checksum validation, and unchanged `retina_summary.csv` bytes.
- [ ] Run the new project test and confirm failures.
- [ ] Implement artifact validation, input/config hashing, Retina processing, Pillow QC overlay, atomic per-Retina publishing, and final CSV publishing.
- [ ] Run project and existing MIP-FDR project tests and confirm they pass.
- [ ] Commit with message `feat: add independent FOXO1 quadrant project`.

### Task 4: Independent backend API

**Files:**
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/webapp.py`
- Modify: `.worktrees/foxo1-mip-fdr/tests/test_annotations_preview_web.py`

**Interfaces:**
- Produces: `/api/foxo1-quadrants`, `/api/foxo1-quadrants-status`, `/api/foxo1-quadrants-results`, and safe QC image routes; the state is separate from `/api/foxo1-fdr*`.

- [ ] Add failing HTTP tests for readiness, missing point messages, background execution, status isolation, results JSON, overwrite propagation, and validated QC serving.
- [ ] Run the focused web tests and confirm route/readiness failures.
- [ ] Add independent status state, callback wiring, routes, and result inspection without changing existing FDR route behavior.
- [ ] Run the focused web tests and confirm they pass.
- [ ] Commit with message `feat: expose FOXO1 quadrant browser API`.

### Task 5: Optic marker and final browser section

**Files:**
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/static/index.html`
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/static/app.js`
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/static/style.css`
- Modify: `.worktrees/foxo1-mip-fdr/tests/test_annotations_preview_web.py`

**Interfaces:**
- Consumes: annotation `optic_nerve` and Task 4 APIs.
- Produces: click/drag/clear/undo/redo marker interactions and the bottom `FOXO1 optic-nerve quadrant analysis` section with readiness, overwrite, progress, table, CSV path, and QC gallery.

- [ ] Add failing asset-contract tests for controls, canvas event paths, payload persistence, final-section text, API endpoints, and independent progress/results elements.
- [ ] Run focused asset tests and confirm failures.
- [ ] Implement the marker state/history/rendering and independent section behavior.
- [ ] Run asset tests and `node --check static/app.js` and confirm success.
- [ ] Commit with message `feat: add optic nerve quadrant browser workflow`.

### Task 6: Integration verification and documentation

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-07-20-foxo1-optic-nerve-quadrant-analysis-design.md` only if verification reveals a contract correction.

**Interfaces:**
- Produces: operator-facing launch/use/output notes and verified implementation evidence.

- [ ] Add concise README instructions covering point placement, prerequisites, fixed thresholds, formulas, CSV/QC locations, and overwrite behavior.
- [ ] Run all new focused tests, existing annotation tests, MIP-FDR project tests, compileall, JavaScript syntax check, and `git diff --check`.
- [ ] Run the full available worktree test suite; distinguish feature regressions from pre-existing broken-worktree/environment failures.
- [ ] Confirm Git status contains only intentional tracked files and no analysis outputs.
- [ ] Commit with message `docs: document FOXO1 quadrant analysis`.


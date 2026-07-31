# FOXO1 Optic-Nerve Quadrant Analysis Design

## Goal

Extend the current local Web browser interface so the annotator can mark the optic nerve center on each selected Retina MIP and, after the existing whole-Retina FOXO1 MIP-FDR analysis, run an independent four-quadrant analysis that writes `foxo1_quadrant_summary.csv` without changing `retina_summary.csv`.

## Scope and compatibility

- The existing whole-Retina annotation, GMM, MIP-FDR, `retina_summary.csv`, and `territory_foxo1_totals.csv` behavior remains unchanged.
- Existing annotation schema version 1 files remain readable.
- New or resaved annotations use schema version 2 and may contain `optic_nerve: [x, y]` in source-image pixel coordinates.
- Optic nerve marking is optional for the existing analysis and required only for the new quadrant analysis.
- Existing FOXO1 FDR artifacts are reused; rolling-ball correction, local-null estimation, and Benjamini-Hochberg correction are not rerun.
- Analysis outputs are written under the existing `<project>/foxo1_mip_fdr_quantification/` tree.

## Annotation user interface

Add an `Optic nerve` tool beside the Retina ROI and Exclusion ROI controls.

- A click places one optic nerve center.
- Dragging the marker moves it.
- The marker is drawn as a high-contrast circle and crosshair above the preview and annotation layers.
- Clear active layer clears the optic nerve only when that tool is active and asks for confirmation.
- Undo/redo and dirty-state handling include optic nerve placement and movement.
- `Complete and next` persists the point with the other annotation data.
- Loading an existing schema version 1 annotation displays no marker and does not invalidate its whole-Retina completion status.
- The quadrant-analysis section lists selected Retinas that have no optic nerve point and remains disabled until all required points and validated FDR outputs exist.

## Independent bottom section

Add a final Web UI section named `FOXO1 optic-nerve quadrant analysis` below the existing FOXO1 FDR results.

The section contains:

- a short statement of the fixed analysis contract: q <= 0.05, connected-component area > 1.0 um2, four straight-line regions through the optic nerve;
- readiness guidance, including missing optic nerve annotations or missing FDR artifacts;
- an explicit overwrite checkbox;
- a run button, progress/status display, output path, summary table, and per-Retina quadrant QC gallery;
- a separate backend start route, status route, and results route so the whole-Retina FDR state is unaffected.

The analysis writes atomically and reuses validated results when its input/config hashes match. Conflicting existing results require explicit overwrite.

## Input artifacts

For each Retina, the quadrant analysis consumes:

- selected MIP annotation JSON with optic nerve point;
- selected MIP valid ROI mask, representing `Retina ROI - Exclusion ROI`;
- `<retina>_smooth_IB4_union_2D_mask.tif`;
- `<retina>_FOXO1_corrected_max_projection.tif`;
- `<retina>_FOXO1_q_values.tif`;
- physical XY calibration;
- the validated whole-Retina `SUCCESS`, checksums, and run configuration.

Shapes must agree. The optic nerve point must be finite and within the image. A point outside the valid ROI is allowed because the anatomical center can lie in an excluded optic-disc area, but it must remain inside image bounds.

## Two-line optimization

Two infinite straight lines pass exactly through the annotated optic nerve point. Each candidate pair divides all image pixels into Q1-Q4. Optimization uses only valid ROI pixels (`Retina ROI - Exclusion ROI`).

Let `A_i` be the valid-ROI area in quadrant `i` and `T = sum(A_i)/4`. Minimize:

`sum(((A_i - T) / T) ** 2 for i in Q1..Q4)`.

The implementation uses a deterministic coarse angular search followed by local refinement at full pixel resolution. Candidate lines that are coincident are rejected. When objective values are numerically tied, choose, in order:

1. the smallest maximum absolute relative area error;
2. the line pair closest to perpendicular;
3. the smallest normalized first-line angle;
4. the smallest normalized second-line angle.

The first line angle is normalized to `[0, 180)` degrees. Q1-Q4 are assigned clockwise beginning at the positive ray of the first line, with the second line ordered within the next 180 degrees. The CSV records the angles and achieved area-balance errors; exact equality is not claimed.

## FOXO1 selection mask

The requested FOXO1 mask is recomputed from q-values rather than formed by combining the existing positive and uncertain masks:

1. candidate pixels are inside the smooth IB4 union and have `q <= 0.05`;
2. candidates are labeled with 8-connectivity across the whole Retina territory;
3. retain a component only when `component_pixels * xy_um**2 > 1.0 um2` (strictly greater than 1.0);
4. split the retained mask by the optimized Q1-Q4 labels for quantification.

Components are filtered before quadrant splitting so a biological cluster crossing a quadrant boundary is not discarded independently in each quadrant.

FOXO1 intensity is the existing nonnegative corrected value:

`max(raw ch01 MIP - 100-um rolling-ball background, 0)`.

## Per-quadrant measurements

For each Retina and Q1-Q4, compute:

- valid vascular-bed pixels and area (`Retina ROI - Exclusion ROI`);
- fraction of the Retina valid vascular-bed area;
- absolute and relative deviation from one quarter of the Retina valid area;
- IB4 union pixels and area;
- selected FOXO1 pixels and area;
- total selected FOXO1 integrated intensity;
- FOXO1 integrated intensity per 500 um2 vascular-bed area;
- FOXO1 integrated intensity per 100 um2 IB4-positive area.

Normalization formulas:

`per_500um2_vascular = total_intensity * 500 / vascular_bed_area_um2`

`per_100um2_ib4 = total_intensity * 100 / ib4_positive_area_um2`

If a denominator is zero, the normalized value is blank in CSV and the QC metadata records the reason; infinity is never written.

## Independent CSV contract

Write `<project>/foxo1_mip_fdr_quantification/foxo1_quadrant_summary.csv`, with four rows per Retina in deterministic Retina/Q1-Q4 order.

Columns:

- `schema_version`
- `retina_id`
- `quadrant`
- `optic_nerve_x_px`, `optic_nerve_y_px`
- `line_1_angle_deg`, `line_2_angle_deg`
- `vascular_bed_pixels`, `vascular_bed_area_um2`, `vascular_bed_area_fraction`
- `target_quadrant_area_um2`, `area_balance_absolute_error_um2`, `area_balance_relative_error`
- `ib4_positive_pixels`, `ib4_positive_area_um2`
- `foxo1_selected_pixels`, `foxo1_selected_area_um2`
- `foxo1_total_integrated_intensity`
- `foxo1_intensity_per_500um2_vascular_bed`
- `foxo1_intensity_per_100um2_ib4_positive_area`
- `q_threshold`
- `minimum_cluster_area_um2`
- `minimum_cluster_area_operator`
- `input_hash`, `config_hash`, `software_version`, `completed_at`

The fixed threshold fields are `q_threshold = 0.05`, `minimum_cluster_area_um2 = 1.0`, and `minimum_cluster_area_operator = >`.

## QC and provenance outputs

For each Retina, write a quadrant QC PNG showing the valid ROI, optic nerve marker, two optimized lines, Q1-Q4 labels, and selected FOXO1 pixels. Also write a JSON record containing angles, optimization objective, per-quadrant areas, input paths/fingerprints, config hash, and software version. Checksums and a `SUCCESS` marker protect reuse.

## Error handling

The run is blocked with visible, Retina-specific messages when:

- an optic nerve point is missing or invalid;
- whole-Retina FDR output is absent or fails validation;
- TIFF dimensions or calibration disagree;
- the valid ROI is empty;
- an existing quadrant result differs and overwrite was not explicitly selected.

A per-Retina failure is reported without silently substituting another mask or point. The independent CSV is published only after all selected Retinas complete and validate.

## Source organization

- Extend annotation schema and validation in `src/ib4mask/annotations.py` and the active MIP-FDR worktree copy.
- Add a focused quadrant geometry/quantification module rather than placing optimization logic in `webapp.py`.
- Add a project orchestration module responsible for resolving inputs, atomic per-Retina results, summary CSV, and validation.
- Extend the active worktree `webapp.py` and static HTML/JavaScript/CSS only for the new UI/API surface.
- Keep the computation module independently testable without a browser.

## Verification strategy

- Annotation schema v1 backward-compatibility and schema v2 optic-point round-trip tests.
- Browser UI tests for placement, dragging, clearing, persistence, readiness, routes, and independent status.
- Geometry tests using circles, asymmetric masks, exclusions, off-center optic points, deterministic tie-breaking, and area-error minimization.
- Quantification tests for strict `>1.0 um2`, q exactly 0.05, clusters crossing quadrant boundaries, both normalization formulas, and zero denominators.
- Project tests for reuse, explicit overwrite, checksum validation, four rows per Retina, ordering, and failure isolation.
- Regression tests proving `retina_summary.csv` and existing whole-Retina calculations are unchanged.


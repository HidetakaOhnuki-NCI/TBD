# Browser-based 2D IB4 union FOXO1 quantification design

Date: 2026-07-16
Status: approved design, pending implementation plan

## Objective

Add a permanent local Browser workflow that uses the existing per-z IB4 masks, applies the same smoothing algorithm and parameters used by the portable Biowulf nucleus workflow, unions every available z plane into one 2D IB4-positive mask, and quantifies ch01 FOXO1 maximum-intensity projection within that mask.

This workflow is independent of DAPI segmentation, nucleus candidates, active learning, model approval, and nucleus-versus-cytoplasm compartment analysis. Its biological output is FOXO1 fluorescence within the smoothed 2D IB4-positive territory, not nuclear FOXO1 and not a nuclear-to-cytoplasmic ratio.

## Scope

The feature shall:

1. Run from the existing local Browser interface.
2. Operate one Retina at a time in a bounded-memory background process.
3. Smooth each available z-specific IB4 mask using the existing production smoothing implementation and recorded configuration.
4. Combine all available smoothed z masks using logical OR.
5. Combine all available ch01 planes using maximum-intensity projection.
6. Quantify raw and background-corrected FOXO1 within the 2D IB4 union mask.
7. Produce per-Retina scientific outputs, visual QC, aggregate CSV, configuration, provenance, and checksums.
8. Resume safely after interruption without changing existing annotations or prior analyses.

The feature shall not:

- generate ImageJ ROI files;
- use DAPI, nucleus labels, nucleus ML predictions, or approved nucleus models;
- claim nuclear or cytoplasmic compartment specificity;
- replace or modify existing IB4 masks, annotations, the finalized endothelial-nuclei bundle, or previous FOXO1 outputs.

## Input contract

For every selected Retina, the workflow requires:

- one or more ch01 FOXO1 TIFF planes;
- the corresponding per-z IB4 masks from the completed IB4 analysis;
- a valid Retina ROI mask for background estimation and area calculations;
- physical xy calibration from the matched metadata;
- the resolved IB4 smoothing configuration.

The workflow accepts one, three, five, or another positive number of matched z planes. The number of ch01 planes and IB4 mask planes must agree. Shapes must agree plane by plane. Missing, duplicated, mismatched, unsafe, or unreadable inputs fail that Retina visibly instead of silently falling back.

## Processing pipeline

For each Retina:

1. Validate input names, z ordering, dimensions, calibration, and fingerprints.
2. Smooth every z-specific IB4 mask with the existing production smoothing function and configuration.
3. Update a 2D Boolean union mask incrementally using logical OR. Do not construct a float64 stack.
4. Update a ch01 2D maximum-intensity projection incrementally using pixelwise maximum.
5. Smooth each plane within its own valid Retina ROI. Restrict final 2D scientific measurements to the conservative intersection of all per-z valid Retina ROIs, because real per-z manual exclusions can differ.
6. Define background pixels as valid-ROI pixels outside the 2D IB4 union mask.
7. Set the Retina background intensity to the median ch01 maximum-projection intensity of those background pixels.
8. Calculate corrected intensity as `max(raw - background, 0)` per pixel.
9. Calculate the required metrics and write outputs to a temporary Retina directory.
10. Validate the temporary outputs and atomically publish the Retina directory.

If no valid background pixels exist, the Retina fails with an explicit error. If an input has one z plane, the logical union and maximum projection equal that plane.

## Quantitative outputs

The per-Retina record shall include:

- Retina identifier;
- z-plane count and ordered z identifiers;
- valid-ROI pixel count and area in square micrometres;
- IB4-positive pixel count, area in square micrometres, and valid-ROI area fraction;
- raw FOXO1 mean, median, maximum, and integrated intensity;
- background intensity;
- background-corrected FOXO1 mean, median, maximum, and integrated intensity;
- saturated-pixel count and fraction;
- smoothing configuration hash;
- input fingerprint hash and output checksum references;
- completion time and software version.

The primary reported intensity metric is background-corrected mean FOXO1 within the 2D smoothed IB4 union mask. Integrated intensity is retained as an area-dependent secondary metric. Raw metrics remain available for audit.

## Output structure

The default destination is:

```text
<project>/foxo1_ib4_union_quantification/
```

Per Retina:

```text
retinas/<Retina ID>/
  <Retina ID>_smooth_IB4_union_2D_mask.tif
  <Retina ID>_FOXO1_max_projection.tif
  <Retina ID>_FOXO1_background_corrected.tif
  <Retina ID>_FOXO1_IB4_union_QC.png
  <Retina ID>_quantification.json
  checksums.sha256
  SUCCESS
```

Aggregate files:

```text
retina_summary.csv
run_config.json
input_checksums.csv
SHA256SUMS.txt
run_state.json
```

Binary masks are uint8 TIFF with values 0 and 255. FOXO1 maximum projections preserve the analysis-compatible integer intensity representation. Corrected images use a documented type capable of representing the corrected range without wraparound.

## Visual QC

Each Retina QC PNG shall show:

- FOXO1 maximum projection as the grayscale base;
- the 2D smoothed IB4 union mask in green;
- FOXO1 intensity within the IB4 mask with a fixed, documented yellow-to-red scale;
- pixels outside the valid Retina ROI darkened;
- Retina ID, z count, background intensity, corrected mean, IB4 area, software version, and configuration hash in a legible caption.

Display scaling must not alter the numerical measurements. The applied display percentiles and colour limits are recorded in the per-Retina JSON.

## Browser workflow

After the IB4 analysis is complete, the Browser presents:

```text
Generate 2D IB4 union and quantify FOXO1
```

The Browser shall show:

- readiness and missing-input messages before execution;
- current Retina, completed Retina count, total Retina count, and overall percentage;
- resumable status after Browser restart;
- explicit failed-Retina error messages;
- output-directory link or path after completion;
- a per-Retina QC gallery and aggregate results table.

Large processing runs in the existing bounded local background-job mechanism, not in the HTTP request thread. The Browser cannot report success until every selected Retina has a valid `SUCCESS` marker and the aggregate outputs have been rebuilt.

## Resume, overwrite, and preservation

- Existing valid Retina outputs with matching input and configuration hashes are skipped on resume.
- Incomplete temporary outputs are not treated as complete.
- Changed inputs or configuration invalidate only affected Retina outputs.
- Replacing an existing valid result requires an explicit overwrite action.
- Writes occur under a `.work` directory and are atomically moved into place after validation.
- Existing annotations, original per-z IB4 masks, prior smoothed masks, nucleus results, and earlier FOXO1 results remain byte-identical.

## Error handling

The workflow fails the affected Retina with a visible error for:

- missing or mismatched z planes;
- mismatched TIFF shapes;
- missing valid ROI or calibration;
- no background pixels outside the union mask;
- unreadable or unsafe paths;
- checksum mismatch;
- insufficient disk space detected before publication;
- output validation failure.

One failed Retina does not erase successful Retina results. Aggregate status remains incomplete until all selected Retina outputs are valid.

## Validation and acceptance criteria

Automated tests shall cover:

1. One-, three-, and five-plane logical unions.
2. Pixel-exact ch01 maximum-intensity projection.
3. Reuse of the production IB4 smoothing implementation and configuration.
4. Valid-ROI restriction and background median calculation.
5. Raw and corrected metric calculations, including clipping at zero.
6. Saturated-pixel metrics.
7. TIFF dtype, shape, and 0/255 mask contract.
8. Resume, invalidation, interruption, atomic publication, and overwrite protection.
9. Preservation of existing annotations and analysis artifacts.
10. Browser readiness, progress, failure, completion, QC-gallery, and results-table states.

For representative real data, the local per-z smoothed masks must be compared with the Biowulf outputs made from matching inputs and configuration. Any mismatch must be explained before accepting the local workflow. The 2D union and ch01 maximum projection must also be independently recalculated and compared pixel for pixel.

The initial real-data acceptance run uses representative one-, three-, and five-plane Retina inputs before processing the complete study.

## Interpretation boundary

The output supports the statement:

> FOXO1 fluorescence intensity within the smoothed two-dimensional IB4-positive territory formed by the union of all available z planes.

It does not support claims about nuclear FOXO1, cytoplasmic FOXO1 excluding nuclei, single-cell FOXO1, or nuclear-to-cytoplasmic ratios.

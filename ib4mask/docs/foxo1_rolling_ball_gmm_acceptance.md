# FOXO1 Rolling-ball GMM acceptance report

Date: 2026-07-17

## Result

Software acceptance: **PASS**. Biological interpretation remains subject to per-Retina histogram and overlay review.

The implementation applies a 100 µm rolling-ball correction independently to every ch01 Z plane, creates a corrected maximum-intensity projection, fits one deterministic three-component GMM per Retina inside the valid 2D IB4 union, and reports FOXO1-positive area and integrated intensity.

## Automated verification

- Complete pytest suite: `403 passed in 211.49 s`.
- Representative synthetic Retina processing: 1 Z, 3 Z, and 5 Z all passed output validation.
- Python source import, `compileall`, JavaScript syntax, public-release scan, documentation contract, and `git diff --check`: passed.
- Histogram contract: linear-intensity panel and log1p three-component GMM panel are both present.
- CPU-only and missing-CUDA tests confirm lazy imports and visible CPU fallback.

## Isolated real-data acceptance

One three-Z Retina (`a01_2026_05_21_Control, P5, #3L_R1_Merged`) was processed in a separate acceptance project. The original project directory was not passed as an output directory. Source IB4 masks and valid ROI masks were exposed through read-only hard links; all six link/source SHA-256 comparisons matched after the run.

| Item | Observed value |
|---|---:|
| Image shape | 10,708 × 10,961 pixels |
| Z planes | 3 |
| XY calibration | 0.361103 µm/pixel |
| Rolling-ball radius | 100 µm (about 276.93 pixels) |
| Backend | CPU |
| Reason | Compatible CUDA/cuCIM GPU not available |
| Selected Z workers | 1 |
| CPU threads per worker | 9 |
| Total RAM | 16,579,715,072 bytes |
| Available RAM at planning | 1,601,089,536 bytes |
| Estimated peak per worker | 2,640,833,730 bytes |
| Total Retina time | 563.45 s (9 min 23 s) |
| IB4 smoothing time | 348.71 s |
| Rolling-ball time | 137.39 s |
| GMM fit sample | 200,000 of 12,002,403 IB4-union pixels |
| GMM convergence | Yes, 10 iterations |
| FOXO1 threshold | 18.93323644 |
| FOXO1-positive area | 678,713.331852 µm² |
| FOXO1-positive IB4 fraction | 0.433914109 |
| FOXO1-positive integrated intensity | 121,190,462.350338 |

The Retina output and aggregate output both reached `complete`; checksum validation, `SUCCESS`, histogram PNG/CSV/JSON, normalized float32 MIP, uint8 positive mask, QC PNG, quantification JSON, and aggregate CSV were present.

## Visual and scientific QC

- The two-panel histogram showed three ordered GMM components and the middle–strong boundary at the reported threshold.
- The QC overlay covered the full annotated Retina and displayed both the smoothed 2D IB4 territory and thresholded FOXO1-positive pixels.
- FOXO1-positive pixels were spatially heterogeneous across this Retina. This is visible data behavior, not a software acceptance failure, and must be assessed across the experimental groups.
- Each of the three IB4 planes carried smoothing QC reasons: maximum outward displacement, maximum area gain, and removal of multiple enclosed holes. The user should inspect the IB4 union before treating the FOXO1 result as biologically accepted.
- No CUDA-capable GPU was available, so GPU equivalence was tested with controlled backends but not accepted on physical CUDA hardware in this run.
- Real inputs contained three Z planes. The 1-Z and 5-Z contracts were therefore verified synthetically; input planes were not duplicated and presented as biological data.

## Preservation and reproducibility

The new root is `foxo1_rolling_ball_gmm_quantification`. The former `foxo1_ib4_union_quantification`, annotations, saved IB4 GMM summary, original IB4 masks, and source TIFF files are outside the publication path and are not modified. Each Retina JSON records input/config hashes, software version, hardware inventory, execution plan, backend, GMM parameters, timing, and measurement-ROI rule.

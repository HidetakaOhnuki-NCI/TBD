# ib4mask

`ib4mask` is a portable Retina image-analysis package for manual IB4 annotation, per-Retina three-component GMM masking, topology-aware IB4 smoothing, DAPI-based endothelial-nucleus candidate preparation, active-learning review, and compartment-aware FOXO1 quantification.

The Browser remains local and review-oriented. Large nucleus preparation can run as independent, resumable Retina tasks on a workstation or Slurm/Apptainer cluster. Experimental images, annotation projects, generated outputs, credentials, and trained study artifacts are excluded from this repository.

## Quick verification

```bash
python -m pip install dist/ib4mask-0.3.0.dev0-py3-none-any.whl
ib4-mask self-check
python examples/synthetic_retina/generate.py synthetic_project
ib4-mask nuclei-plan --input synthetic_project/images --metadata synthetic_project/metadata --project-inputs synthetic_project/project_inputs --run-dir synthetic_run
ib4-mask nuclei-run-local --manifest synthetic_run/manifest.json --workers 2
ib4-mask nuclei-bundle-check synthetic_run/final/endothelial_nuclei
```

For cluster execution, see `hpc/` and `containers/`. English documentation is authoritative, and the complete guide is listed below. For a Japanese translation, see [日本語版 / Japanese translation](README_ja.md).

## Documentation

1. [Overview](docs/en/00_overview.md)
2. [Installation from GitHub](docs/en/01_installation_from_github.md)
3. [Smoke test with synthetic data](docs/en/02_synthetic_data_smoke_test.md)
4. [Files to transfer to Biowulf](docs/en/03_files_to_transfer_to_biowulf.md)
5. [Submit Slurm jobs](docs/en/04_submit_slurm_jobs.md)
6. [Monitor progress and rerun failed jobs](docs/en/05_monitor_progress_and_rerun_failed_jobs.md)
7. [Return results to Windows](docs/en/06_return_results_to_windows.md)
8. [Review nucleus candidates in the Browser](docs/en/07_review_nucleus_candidates_in_browser.md)
9. [FOXO1 quantification](docs/en/08_foxo1_quantification.md)
10. [Methods and citation](docs/en/09_methods_and_citation.md)
11. [Troubleshooting](docs/en/10_troubleshooting.md)
12. [FOXO1 rolling-ball and GMM quantification](docs/en/11_foxo1_rolling_ball_gmm_quantification.md)
13. [Windows portable package](docs/en/13_windows_portable.md)

## Browser 2D IB4-union FOXO1 quantification

After per-Retina IB4 analysis, the local Browser can generate a smoothed 2D IB4-positive territory and quantify ch01 FOXO1 without DAPI or nucleus-model approval. Each z-specific IB4 mask is smoothed with the production topology-aware implementation, masks are combined by logical OR, and ch01 planes are combined by maximum-intensity projection. The primary metric is background-corrected mean FOXO1 within the valid-ROI-restricted union; background is the median maximum-projection intensity in valid Retina pixels outside that union.

Use **Generate 2D IB4 union and quantify FOXO1** in the existing annotation Browser. Results are isolated under `<project>/foxo1_ib4_union_quantification/`, include per-Retina TIFF/PNG/JSON/checksums and `retina_summary.csv`, and resume from validated `SUCCESS` markers. This output describes FOXO1 in the smoothed two-dimensional IB4-positive territory; it does not identify nuclear, single-cell, or nucleus-to-cytoplasm FOXO1.

## Optic-nerve Q1-Q4 FOXO1 quantification

The MIP-FDR Browser can store one optic-nerve center per selected Retina. Choose **Optic nerve (orange)**, click or drag the marker to the anatomical center, and use **Complete and next** to save it. Existing annotations without a marker remain valid for the original whole-Retina workflow.

After the whole-Retina FOXO1 FDR run completes, use the independent final section **FOXO1 optic-nerve quadrant analysis**. Two straight lines are constrained to pass through the marker, and their angles are optimized to minimize the area imbalance of Q1-Q4 within `Retina ROI - Exclusion ROI`. FOXO1 pixels must have `q <= 0.05` and belong to an 8-connected component with physical area strictly greater than `1.0 um2`; component filtering occurs before the mask is split into quadrants.

The independent `<project>/foxo1_mip_fdr_quantification/foxo1_quadrant_summary.csv` reports total selected FOXO1 intensity, intensity per `500 um2` valid vascular-bed area, and intensity per `100 um2` IB4-positive area for Q1-Q4. Per-Retina QC PNG and JSON provenance records are stored under `foxo1_mip_fdr_quantification/quadrants/`. Existing results with different annotation or input hashes require the explicit quadrant overwrite checkbox; `retina_summary.csv` is not modified.

## Windows portable package

The reproducible builder `scripts/build_windows_portable.py` assembles a Windows x64 folder distribution containing Python 3.12, required CPU binary dependencies, the current Browser application, relative-path launchers, provenance, and SHA-256 checksums. The generated distribution is kept outside Git and does not require an installed Python or Git, or a fixed USB drive letter. See [Windows portable package](docs/en/13_windows_portable.md) for extraction, launch, project override, and integrity instructions.

## Reproducibility boundary

Record the software version, configuration hash, manifest hash, wheel hash, and Apptainer image SHA-256 for every analysis. Candidate generation is deterministic for fixed inputs and configuration. Human labels and trained ML-model approval remain separate provenance-bearing steps; candidate status must not be presented as proven endothelial identity.

## Development

Python 3.11 and 3.12 are supported. Exact hashed locks are under `environments/`. Run `pytest` for the full test suite. This development package is version `0.3.0.dev0`; repository publication and citation metadata remain subject to the release checklist.

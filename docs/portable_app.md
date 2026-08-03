# ib4mask — IB4/FOXO1 quantification (Portable Windows app + browser UI)

[← Back to repository overview](../README.md)

`ib4mask` is a portable retina image-analysis package for manual IB4
annotation, per-Retina three-component GMM masking, topology-aware IB4
smoothing, DAPI-based endothelial-nucleus candidate preparation, and
compartment-aware FOXO1 quantification. Unlike the
[`retina-vessel-density` CLI](cli_tool.md), which measures vessel density in
ten concentric zones from clean RGBA images, `ib4mask` works directly from
raw multi-channel TIFF z-stacks and drives most of its workflow through a
local browser UI.

Source lives in this repository under [`ib4mask/`](../ib4mask). The package's
[`ib4mask/README.md`](../ib4mask/README.md) and English guides are the
authoritative references. A [Japanese translation](../ib4mask/README_ja.md)
is also available. This page summarizes how the package fits into the toolkit
and how to get started from either the Windows portable build or a source
checkout.

## Two ways to run it

| | Windows portable app | Source checkout |
|---|---|---|
| Requires Python installed | No (Python 3.12 bundled) | Yes (3.11 or 3.12) |
| Interface | Local browser UI only | Browser UI + CLI (`ib4-mask ...`) |
| Large nucleus preparation | Local only | Local, or offloaded to a workstation/Slurm+Apptainer cluster |
| Best for | Quick use on a lab Windows PC, no setup | Development, HPC-scale nucleus preparation, CI |

Large-scale endothelial-nucleus candidate preparation is designed to run as
independent, resumable per-Retina tasks; experimental images, annotation
projects, generated outputs, credentials, and trained study artifacts are
never included in the source tree (see the exclusions in
[`.gitignore`](../.gitignore)).

## Pipeline overview

1. **Per-retina GMM analysis** — a three-component Gaussian mixture builds
   the IB4 union mask and vascular-territory segmentation for each retina.
2. **Browser 2D IB4-union FOXO1 quantification** — smooths each z-specific
   IB4 mask with a topology-aware implementation, combines masks by logical
   OR and ch01 planes by maximum-intensity projection, then reports
   background-corrected mean FOXO1 within the valid-ROI-restricted union
   (background = median max-projection intensity outside the union).
3. **FOXO1 FDR quantification** — builds a raw ch01 maximum-intensity
   projection, applies a single 100 µm rolling-ball background correction,
   estimates a local null, and controls Retina-level FDR
   (positive: q ≤ 0.01, uncertain: 0.01 < q ≤ 0.05).
4. **Optic-nerve Q1–Q4 quadrant analysis** — after marking the optic nerve on
   each retina, two lines through the marker are optimized so the four
   vascular-bed sectors (`Retina ROI − Exclusion ROI`) are as close to
   equal-area as possible. FOXO1 pixels must have `q ≤ 0.05` and belong to an
   8-connected component with physical area `> 1.0 µm²` before the mask is
   split into quadrants.
5. *(Optional, HPC-scale)* **Endothelial-nucleus candidate preparation** —
   DAPI-based candidate generation for active-learning review, runnable
   locally or as resumable Slurm/Apptainer array jobs (`hpc/`, `containers/`).

```mermaid
flowchart LR
    A[Raw multi-channel TIFF z-stack] --> B[Per-retina GMM mask]
    B --> C[2D IB4-union FOXO1 quantification]
    B --> D[FOXO1 FDR quantification]
    D --> E[Optic-nerve Q1-Q4 quadrant analysis]
    B -.optional, HPC-scale.-> F[Endothelial-nucleus candidate prep]
    C --> G[CSV / XLSX summary + QC images]
    E --> G
    F --> G
```

## Workflow illustrated with screenshots

The following screenshots show how the browser workflow converts a retinal
z-stack into the IB4 vascular territory used for pixel-level FOXO1 analysis.
The displayed overlays are explanatory views and are not themselves analysis
inputs.

### Step 1 — Mark the Retina ROI and exclusions

Use the browser annotation interface to mark the vascular-bed analysis region
as the Retina ROI (cyan) and debris, cornea, or nonspecific signal as the
Exclusion ROI (red). Only the retained retinal territory proceeds to automated
segmentation.

![Manual Retina ROI and debris-exclusion annotation in the browser](images/portable_workflow_step1.png)

### Step 2 — Identify the IB4-positive area

Within the annotated vascular bed, the per-retina three-component GMM separates
background, weak IB4, and strong IB4 intensity components. The resulting
threshold defines the IB4-positive mask. A single z-plane can still contain
IB4-weak or IB4-negative openings around endothelial nuclei.

![Three-component GMM thresholding and identification of the IB4-positive area](images/portable_workflow_step2.png)

### Step 3 — Combine IB4 masks through the z-stack

The program combines the z-specific IB4 masks by logical OR. Vessel signal
present in other planes therefore fills many nuclear-region openings seen in a
single plane and produces the 2D IB4-union territory used downstream.

![Z-stack combination of IB4 masks to form the IB4-union territory](images/portable_workflow_step3.png)

### Step 4 — Identify FOXO1-positive pixels by FDR

The FOXO1 channel is background corrected, and a local-null model assigns a
q-value to each pixel using Benjamini–Hochberg FDR control. The q-value map and
intensity histogram show the `q ≤ 0.05` and `q ≤ 0.01` thresholds used to
distinguish FOXO1 signal from background noise before downstream
quantification.

![Pixel-level FOXO1 FDR map and intensity thresholds](images/portable_workflow_step4.png)

## Download the Windows portable build

Prebuilt Windows x64 portable archives are published on the
[Releases page](../../releases) as
`IB4_FOXO1_Portable_Windows_x64_<timestamp>.zip`, alongside a matching
`.sha256` file. Verify the download before use:

```powershell
Get-FileHash -Algorithm SHA256 .\IB4_FOXO1_Portable_Windows_x64_<timestamp>.zip
```

The ZIP itself is a build artifact and is not committed to version control —
only its source (`ib4mask/`) lives in this repository. See
`ib4mask/docs/ja/13_Windows_Portable版.md` and
[`ib4mask/docs/en/13_windows_portable.md`](../ib4mask/docs/en/13_windows_portable.md)
and `ib4mask/scripts/build_windows_portable.py` describe how it is assembled.

## Requirements

- **Portable build:** Windows x64, CPU-only (no CUDA/GPU packages bundled),
  with no installed Python or Git required and no fixed drive-letter dependency.
- **Source checkout:** Python 3.11 or 3.12.

  ```bash
  cd ib4mask
  python -m pip install dist/ib4mask-0.3.0.dev0-py3-none-any.whl
  ib4-mask self-check
  ```

## Usage — Windows portable build

1. Extract the ZIP into the same parent directory as your input `TIFF`
   folder:

   ```text
   <parent folder>/
     TIFF/
     IB4_FOXO1_Portable_Windows_x64_<timestamp>/
   ```

2. Double-click `launch_browser.cmd` inside the extracted folder. By
   default it opens:

   ```text
   Input:   ../TIFF
   Project: ./local_project
   Port:    8765
   ```

   `local_project` ships as an empty folder; `project.json` and all
   analysis artifacts are created there on first run and reused afterward.

3. In the browser, work through the pipeline stages in order: per-retina
   GMM mask → 2D IB4-union FOXO1 quantification and/or FOXO1 FDR
   quantification → optic-nerve marking → Q1–Q4 quadrant analysis.

To point at a different input/project directory or port, override from
PowerShell instead of double-clicking:

```powershell
.\launch_browser.ps1 `
  -InputDir <path-to-your-TIFF-folder> `
  -ProjectDir <path-to-your-project-folder> `
  -Port 8765
```

### Changing drives

If a saved `project.json` still references an old drive letter, the app
re-resolves paths at launch against the Input/Project directories given on
the command line: source images from `<InputDir>/<name>`, MIP images from
`<ProjectDir>/mip_inputs/<name>`. Annotation coordinates and analysis
results already stored on disk are not modified.

## Output data

Each pipeline stage writes CSV/XLSX summaries plus QC images into the
project folder. For example, the Q1–Q4 stage's
`foxo1_quadrant_summary.csv` reports, per retina/quadrant:

- `vascular_bed_area_um2`, `area_balance_absolute_error_um2` — how close the
  four optimized sectors are to equal vascular-bed area
- `ib4_positive_area_um2` — IB4-positive area within the sector
- `foxo1_total_integrated_intensity`
- `foxo1_intensity_per_500um2_vascular_bed`
- `foxo1_intensity_per_100um2_ib4_positive_area`

These two normalized intensity columns are the primary metrics used for
group comparisons (e.g. Control vs. Treatment), typically after an arcsinh
transform (`LN(x + SQRT(x^2 + 1))`) to stabilize variance before plotting.

## Reproducibility boundary

Record the software version, configuration hash, manifest hash, wheel hash,
and Apptainer image SHA-256 for every analysis. Candidate generation is
deterministic for fixed inputs and configuration. Human labels and trained
ML-model approval remain separate provenance-bearing steps; candidate status
must not be presented as proven endothelial identity.

## Integrity verification

Both the ZIP archive and its extracted contents can be verified:

```powershell
# Verify the ZIP itself against the published .sha256
Get-FileHash -Algorithm SHA256 .\IB4_FOXO1_Portable_Windows_x64_<timestamp>.zip

# Verify extracted files against the bundled checksums.sha256
Get-FileHash -Algorithm SHA256 -Path (Get-ChildItem -Recurse -File) |
  Compare-Object (Get-Content .\checksums.sha256)
```

## Limitations

- CUDA/GPU packages, image data, Git history, and development tests are not
  bundled in the portable ZIP.
- Large analysis result sets (tens of GB) produced locally are not part of
  the portable ZIP.
- Segmentation and FDR quality depend on imaging conditions per batch; QC
  images should be reviewed alongside the numeric summaries.
- See [`ib4mask/README.md`](../ib4mask/README.md) for the package's own
  reproducibility and provenance requirements.

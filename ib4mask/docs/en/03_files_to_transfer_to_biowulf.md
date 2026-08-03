# 03 Files to Transfer to Biowulf

`${PROJECT_ROOT}` is the working directory on Linux. `$ProjectRoot` is the staging directory created on Windows for this transfer. Do not embed personal names or fixed absolute paths in commands.

## Required files

The following files are required when generating nucleus candidates only.

```text
transfer/
├── images/                 # Matching ch00.tif (DAPI) and ch02.tif (IB4)
├── metadata/               # Leica metadata required to map Z positions
├── project_inputs/
│   ├── project.json
│   ├── annotations.json
│   ├── per_retina_GMM_summary.csv
│   └── results/            # Retina ROIs, IB4 masks, and other results used by the planner
├── dist/                   # Wheel
├── containers/             # Apptainer definition and helpers
├── environments/           # Hashed lock files
└── hpc/                    # Slurm scripts
```

If FOXO1 quantification will later be run on the HPC system, also include `ch01.tif` with the same Retina name. ch01 is not required for nucleus-candidate generation alone, which keeps that stage FOXO1-independent. Record the task and Retina counts reported by `ib4-mask nuclei-plan` as the expected file counts before transfer.

## Files not to transfer

Do not transfer the following because they can be regenerated, represent intermediate state, or are unsuitable for publication:

- Overlay images, preview images, and histogram PNGs
- `.work`, `logs`, caches, and virtual environments
- Partially generated nucleus output and old `final/endothelial_nuclei` bundles
- Temporary Browser files, credentials, and private keys

## Check staging contents and size on Windows

```powershell
$ProjectRoot = (Resolve-Path .\transfer).Path
Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Group-Object Extension | Select-Object Name,Count
(Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Measure-Object Length -Sum).Sum
Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Get-FileHash -Algorithm SHA256 |
  Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $ProjectRoot 'checksums.sha256.csv')
```

## Globus

In Globus, select the entire `transfer` directory for transfer to `${PROJECT_ROOT}/transfer`. Compare the source and destination file counts and total byte counts, and proceed only after the Globus task reports SUCCEEDED. Verify the checksums on Linux with `sha256sum` or an equivalent tool. Do not start the analysis if even one checksum differs.

The minimum result that must be returned from the HPC system is `${PROJECT_ROOT}/run/final/endothelial_nuclei`. You do not need to return all intermediate task directories.

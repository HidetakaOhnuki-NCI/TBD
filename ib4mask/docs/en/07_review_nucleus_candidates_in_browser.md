# 07 Review Nucleus Candidates in the Browser

After placing the completed bundle in the project, launch the Browser.

```powershell
$ProjectRoot = (Resolve-Path .\IB4_manual_project).Path
ib4-mask nuclei-bundle-check (Join-Path $ProjectRoot 'endothelial_nuclei')
ib4-mask annotate --project $ProjectRoot
```

The Browser's nucleus-review screen opens only `ready` bundles. Overlay DAPI, IB4, smoothed IB4, nucleus boundaries, and candidate IDs. Confirm that only nuclei are selected, background retinal nuclei inside vascular loops are excluded, and duplicate candidates in adjacent Z planes are linked appropriately.

Assign each candidate one of three labels: `endothelial`, `non-endothelial`, or `uncertain`. Active learning prioritizes candidates near the uncertain class, but ML predictions and user labels are stored separately. Preparing or importing nucleus candidates does not overwrite existing annotations. Explicitly approve the model only after obtaining sufficient three-class labels and completing visual validation.

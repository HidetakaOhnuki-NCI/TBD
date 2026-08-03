# 00 Overview

The workflow has five stages.

1. Manually annotate IB4 on Windows and create a per-Retina GMM mask.
2. Validate the inputs with `ib4-mask nuclei-plan` and create a per-Retina manifest.
3. Run DAPI segmentation and generate nucleus candidates with the local `ib4-mask nuclei-run-local` command or a Slurm array.
4. Return only the completed `final/endothelial_nuclei` bundle to Windows and review the three-class labels (endothelial / non-endothelial / uncertain) in the Browser.
5. Explicitly approve the model, then run `ib4-mask foxo1-quantify` to output aggregate intensities for the nucleus, cytoplasm, and combined compartments.

Nucleus-candidate results for each Retina are written to a temporary location, validated, and then moved into their final location. Completed tasks are skipped when the workflow is rerun. FOXO1 (ch01) is not used as a candidate-selection feature and remains isolated until quantification. Candidates are image-based estimates and do not constitute definitive proof of endothelial-cell identity.

**Prepare nuclei** in the Browser is not the place to run large-image processing. Proceed to review only when the HPC result is `ready`.

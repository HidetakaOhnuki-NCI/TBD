# Methods template: Retina IB4, endothelial-nucleus candidates, and FOXO1

Replace every bracketed field and retain the limitations sentence.

Retinal images were analyzed with ib4mask [software version]. IB4 masks were estimated independently for each Retina using a three-component Gaussian mixture model and the boundary between the middle- and highest-intensity components as the IB4-positive threshold. Weakly positive pixelation was reduced using topology-aware IB4 smoothing configured to preserve vascular loops rather than indiscriminately fill holes.

DAPI was segmented independently in each optical plane with a per-plane three-component DAPI GMM; the middle and right components provided nuclear support. Nuclear instances were separated by tiled watershed and linked across adjacent Z planes. Candidate features were FOXO1-independent: FOXO1 intensity was excluded from candidate selection and model training. Candidate endothelial nuclei, IB4-positive cytoplasm, and their union were retained as separate masks for nuclear, cytoplasmic, and total FOXO1 measurements.

Candidate review used three human-review labels (endothelial, non-endothelial, and uncertain). An ML model [model and parameters] prioritized uncertain candidates for review; human review and ML predictions were stored separately. These image-derived candidates do not establish perfect endothelial identity, and this limitation was retained during interpretation.

Reproducibility records included the software version [VERSION], configuration hash [CONFIG_HASH], manifest hash [MANIFEST_HASH], input checksums [LOCATION], and container hash [CONTAINER_SHA256]. The Apptainer image was built from [DEFINITION/BASE DIGEST]. Analyses used [CPU/SLURM SETTINGS], and [N] Retina tasks were completed. Final approval of the trained model occurred before `ib4-mask foxo1-quantify` was run.

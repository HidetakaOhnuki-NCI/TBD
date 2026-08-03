# 08 FOXO1 Quantification

Two FOXO1-quantification workflows are available for different purposes.

## A. Recommended: FOXO1 quantification within the 2D IB4 territory in the Browser

This workflow analyzes FOXO1 throughout the smoothed IB4-positive territory without using nucleus candidates, DAPI, or an ML model. After completing the IB4 analysis in the Browser, select:

```text
Generate 2D IB4 union and quantify FOXO1
```

Each ch01 Z plane undergoes local background correction with a 100 µm rolling ball before maximum-intensity projection. Intensities within the 2D IB4 union are separated with a per-Retina three-component GMM. Pixels at or above the boundary between the middle and strong components are classified as FOXO1-positive. The primary outputs are FOXO1-positive area and total intensity.

Output location:

```text
<project>/foxo1_rolling_ball_gmm_quantification/
```

For details about operation, formulas, outputs, QC, hardware, Methods, and citations, see [FOXO1 Rolling-Ball and GMM Quantification](11_foxo1_rolling_ball_gmm_quantification.md).

This analysis supports the description "locally background-corrected, FOXO1-positive signal within the smoothed IB4 union across all Z planes." It does not support claims about nuclear FOXO1, single-cell FOXO1, or nucleus-to-cytoplasm ratios.

## B. Conventional FOXO1 quantification with separate nucleus and cytoplasm compartments

If you are using an approved nucleus-candidate model, run:

```bash
ib4-mask foxo1-quantify "${PROJECT_ROOT}/IB4_manual_project" \
  --input "${PROJECT_ROOT}/images" \
  --metadata "${PROJECT_ROOT}/metadata"
```

This workflow uses accepted DAPI-derived nuclei and an approved model to distinguish nuclear, estimated cytoplasmic, and combined regions. Its outputs and interpretation differ from those of the Browser's 2D IB4-union analysis.

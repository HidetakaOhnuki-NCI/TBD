# 11 FOXO1 rolling-ball and GMM quantification

## Purpose

This workflow quantifies locally background-corrected FOXO1 signal within the smoothed 2D IB4-positive territory of each Retina. The primary metrics are **FOXO1-positive area** and **total intensity of FOXO1-positive pixels**. It does not use nucleus candidates, DAPI, or an active-learning model, and it does not separate nuclear and cytoplasmic compartments.

The workflow runs when you select **Generate 2D IB4 union and quantify FOXO1** in the Browser. It does not modify existing annotations, saved IB4 GMMs, IB4 masks, or the legacy `foxo1_ib4_union_quantification` output.

## Analysis sequence

The following steps are performed for each Retina:

1. Read the ch01 image and valid Retina ROI for each Z plane.
2. Calculate `100 µm / pixel size (µm)` from the XY calibration and apply a 100 µm rolling ball to each Z plane.
3. Correct each pixel as `max(original FOXO1 intensity - local background surface, 0)`.
4. Create a pixel-wise maximum-intensity projection from all corrected Z planes. Sum and mean projections are not used.
5. Combine the smoothed IB4 mask from each Z plane by logical OR to create a 2D IB4 union. The measurable region is the intersection of the valid ROIs across all Z planes.
6. Apply a `log1p` transformation to corrected intensities within `valid ROI intersection ∩ 2D IB4 union`, then fit a per-Retina three-component `GaussianMixture`.
7. Order the components by ascending mean as background, middle, and strong. Define the FOXO1-positive threshold as the boundary where the posterior probabilities of the middle and strong components cross.
8. For pixels at or above the threshold, output FOXO1-positive area, positive fraction within the IB4 union, and total, mean, median, and maximum intensity.

The three-component GMM uses `scikit-learn`'s `GaussianMixture(n_components=3, covariance_type="full", n_init=5, max_iter=500, reg_covar=1e-6, random_state=17)`. Up to 200,000 pixels are sampled using a reproducible seed derived from the Retina name.

## Rolling-ball implementation and acceleration

The CPU reference uses `skimage.restoration.rolling_ball` from `scikit-image`. It is based on Sternberg's rolling-ball background-estimation method. When the radius exceeds 100 pixels, the implementation follows the large-radius strategy used by ImageJ: 8-fold minimum pooling that respects the valid ROI, background estimation on the reduced image, and bilinear enlargement. Pixels outside the ROI are excluded during pooling so that dark out-of-ROI pixels do not contaminate the estimated background surface.

The primary functions and their responsibilities are:

| Module / function | Responsibility |
|---|---|
| `foxo1_background.RollingBallConfig` | Fixes the 100 µm radius, 100-pixel acceleration boundary, and reduction factor of 8 |
| `correct_foxo1_plane_cpu` | Estimates and subtracts the local background for one Z plane using the CPU reference |
| `hardware.detect_hardware` | Detects CPU cores, logical CPUs, available RAM, and CUDA GPUs |
| `hardware.choose_execution_plan` | Selects safe parallelism from image dimensions, Z count, and estimated RAM use |
| `correct_foxo1_plane_gpu` | Performs CUDA processing with CuPy/cuCIM |
| `validate_gpu_backend` | Tests numerical equivalence with the CPU implementation using synthetic gradient and spot images |
| `fit_foxo1_gmm` | Estimates the per-Retina three-component GMM and middle–strong boundary |
| `quantify_foxo1_positive` | Calculates FOXO1-positive area, total intensity, and related metrics |
| `run_foxo1_rolling_ball_project` | Manages per-Retina resume behavior, validates temporary results before moving them into their final locations, records checksums, and creates the aggregate CSV |

CPU, RAM, and GPU resources are detected at runtime. During CPU processing, Retinas are processed sequentially and only Z planes are processed in parallel. The execution plan reserves `max(25% of total RAM, 4 GiB)` from the available RAM and limits concurrent workers based on estimates for full-resolution floating-point images and working memory.

The GPU is considered only when NVIDIA CUDA, CuPy, and cuCIM are available. Numerical equivalence with the CPU reference is validated first. If results disagree, CUDA runs out of memory, or a required package is missing, processing for that Retina falls back to the CPU. Non-CUDA GPUs such as Intel Iris Xe are not used, and the reason for CPU fallback is recorded in JSON. Scientific classification criteria do not change between CPU and GPU execution.

In a CUDA 12 environment, the GPU dependencies can be added after creating the standard CPU environment:

```bash
python -m pip install ".[gpu-cu12]"
```

Use `apptainer exec --nv ...` to expose a GPU to Apptainer. The public CPU image is configured to reproduce the CPU reference. For a CUDA image, pin the same wheel and the `gpu-cu12` extra when building it.

## Output

New results are saved under:

```text
<project>/foxo1_rolling_ball_gmm_quantification/
```

Files shared across all Retinas:

- `retina_summary.csv`: per-Retina threshold, positive area, positive fraction, total intensity, backend, and timing
- `run_config.json`: run settings, hardware, software version, and configuration hash
- `run_state.json`: completed and failed Retinas and resume information
- `checksums.sha256`: checksums for aggregate files

Within `retinas/<Retina ID>/` for each Retina:

- `*_smooth_IB4_union_2D_mask.tif`: 2D IB4 mask after logical OR across Z planes (uint8, 0/255)
- `*_FOXO1_rolling_ball_normalized_max_projection.tif`: float32 maximum-intensity projection after per-Z correction
- `*_FOXO1_positive_mask.tif`: pixels at or above the per-Retina GMM threshold (uint8, 0/255)
- `*_FOXO1_GMM_histogram.png`: linear-intensity histogram, `log1p` three-component GMM, and threshold
- `*_FOXO1_GMM_histogram.csv` / `.json`: the same bins, relative frequencies, component curves, and threshold as the plot
- `*_FOXO1_IB4_union_QC.png`: overlay of the IB4 union and FOXO1-positive territory
- `*_quantification.json`: calibration, GMM parameters, hardware, backend, fallback, stage timings, and hashes
- `checksums.sha256` / `SUCCESS`: integrity and resume validation

The Browser can open the QC image and GMM histogram for each Retina. Always confirm that the FOXO1-positive mask in the QC image matches locally distinct signal and that the middle–strong boundary is positioned appropriately in the histogram.

## Interpretation limits

- The method assumes a three-component distribution and a middle–strong boundary for every Retina. Retinas with substantial component overlap require visual QC.
- Total intensity is the sum of locally background-corrected arbitrary fluorescence units. When comparing Retinas of different sizes, also report the positive area.
- Before analysis, confirm that the 100 µm rolling-ball radius is sufficiently larger than the FOXO1 foreground structures of interest.
- The result represents "FOXO1-positive signal within the 2D IB4-positive territory." It does not directly represent endothelial nuclei, single cells, or a nucleus-to-cytoplasm ratio.
- Maximum-intensity projection avoids dilution across Z planes but is also sensitive to high-intensity noise in a single Z plane. Retain the QC output and original Z images.

## Example Methods text

For each Z plane of the FOXO1 images, a local background surface with a physical radius of 100 µm was estimated using the Sternberg rolling-ball method implemented in scikit-image. Each pixel was corrected as `max(I - B, 0)`, and a maximum-intensity projection of the corrected Z planes was generated. Corrected FOXO1 intensities within the intersection of the logical union of smoothed Z-specific IB4-positive masks and the valid Retina ROI across all Z planes were transformed with `log1p` and analyzed with a three-component Gaussian mixture model separately for each Retina. The posterior-probability boundary between the middle and strong components, ordered by mean intensity, was used as the FOXO1-positive threshold. The area at or above the threshold and the sum of corrected intensities were quantified. The software version, configuration hash, input checksums, calibration, GMM parameters, and execution backend were recorded in a JSON file for each Retina.

## References

1. Sternberg SR. Biomedical Image Processing. *Computer*. 1983;16(1):22–34. https://doi.org/10.1109/MC.1983.1654163
2. van der Walt S, et al. scikit-image: image processing in Python. *PeerJ*. 2014;2:e453. https://doi.org/10.7717/peerj.453
3. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *JMLR*. 2011;12(85):2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
4. Harris CR, et al. Array programming with NumPy. *Nature*. 2020;585:357–362. https://doi.org/10.1038/s41586-020-2649-2
5. Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*. 2020;17:261–272. https://doi.org/10.1038/s41592-019-0686-2
6. Schneider CA, Rasband WS, Eliceiri KW. NIH Image to ImageJ: 25 years of image analysis. *Nature Methods*. 2012;9:671–675. https://doi.org/10.1038/nmeth.2089
7. cuCIM documentation, Rolling-ball API and GPU acceleration: https://docs.rapids.ai/api/cucim/stable/api/

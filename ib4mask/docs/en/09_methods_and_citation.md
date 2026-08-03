# 09 Methods and citation

When reporting the analysis method in a manuscript, record at least the following:

- Software version, commit, and wheel SHA-256
- Configuration hash, manifest hash, and input checksums
- Apptainer definition and container SHA-256
- Number of Retinas, the per-DAPI-plane three-component GMM, and nucleus support from the middle and rightmost components
- Topology-aware IB4 smoothing, tiled watershed, and adjacent-Z linking
- FOXO1-independent candidate features
- Three-class human review, separation from ML predictions, and model-approval criteria
- FOXO1 aggregation methods for the nucleus, cytoplasm, and union
- For 2D IB4-union analysis: the per-Z 100 µm rolling ball, corrected maximum-intensity projection, per-Retina three-component GMM, and middle–strong boundary
- FOXO1-positive area and corrected total intensity, with visual review of the per-Retina histogram and QC image

When reporting FOXO1 quantification within the 2D IB4 union, use the example Methods text and citation list in [FOXO1 Rolling-Ball and GMM Quantification](11_foxo1_rolling_ball_gmm_quantification.md). Do not describe the current method as the former approach in which "the median outside the IB4 union was subtracted uniformly from the entire Retina."

Do not state that all candidates are endothelial nuclei. Specify that image-feature-based candidates and user review were used. Do not fix a provisional citation in the manuscript until the official repository URL, DOI, authors, and license are finalized. Use the release version of `CITATION.cff` as the source of truth for citation information.

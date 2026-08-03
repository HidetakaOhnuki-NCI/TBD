# 2D IB4 union FOXO1 acceptance record

Date: 2026-07-17

## Automated acceptance

- One-, three-, and five-plane logical OR: covered by pixel-exact parameterized tests.
- ch01 maximum-intensity projection: covered by pixel-exact tests.
- Background median, ROI restriction, zero clipping, raw/corrected metrics, saturation, dtypes, validation of temporary outputs before final publication, checksums, resume, overwrite, and Browser states: covered by focused automated tests.

## Representative real-data candidates

The current selected project contains exact representatives for all required plane counts:

- 1 plane: `representative-1z`
- 3 planes: `representative-3z`
- 5 planes: `representative-5z`

Biowulf reference masks were read from the finalized private study bundle:

```text
<PRIVATE_STUDY_ROOT>/final/endothelial_nuclei/masks
```

The local-versus-Biowulf comparison used the same saved per-plane GMM inputs and production `Ib4SmoothingConfig`. Every reconstructed plane was compared pixel for pixel with the corresponding Biowulf smoothed-mask plane. All representatives passed. Per-z valid Retina ROIs differed in the real multi-z data because exclusions are plane-specific; smoothing therefore uses each plane's ROI, while final 2D measurement uses their conservative intersection.

| Retina | Planes | Input/config match | Differing pixels | Maximum absolute difference | Status |
|---|---:|---|---:|---:|---|
| representative-1z | 1 | matched | 0 | 0 | pass (361.5 s) |
| representative-3z | 3 | matched | 0 on z0/z1/z2 | 0 | pass (401.7 s) |
| representative-5z | 5 | matched | 0 on z0/z1/z2/z3/z4 | 0 | pass (1219.5 s) |

# retina-vessel-density (CLI tool)

A small, reproducible Python package for measuring vessel-positive pixels in
ten concentric zones centered on an annotated optic-nerve location. Images,
group labels, and annotation geometry are provided explicitly; no condition is
inferred from a filename.

[← Back to repository overview](../README.md)

![Workflow from annotated retinal image and JSON validation through concentric-zone analysis, CSV output, and statistical plotting](images/cli_workflow.png)

The workflow includes a reduced, metadata-free, documentation-only retinal
example. It is not an analysis input because the visible overlays change image
channels.

## Install

Python 3.11 or newer is required.

```bash
python -m venv .venv
python -m pip install -e ".[test]"
python -m pytest -q
```

## Input schema

Analysis requires a directory of clean RGBA PNG images and a directory of JSON
sidecars. Each JSON document identifies its matching image explicitly:

```json
{
  "image": "sample.png",
  "center_x": 512,
  "center_y": 500,
  "retina_r": 420,
  "px_per_mm": 210.0,
  "group": "Example A",
  "documentation_only": false
}
```

Coordinates and radius are expressed in image pixels. Calibration is optional;
when present, it must be positive. Group labels are user-supplied metadata and
must not encode private specimen information.

## Commands

Validate image and annotation pairs:

```bash
retina-vessel-density validate --images clean_images --annotations annotations
```

Analyze all valid pairs:

```bash
retina-vessel-density analyze \
  --images clean_images \
  --annotations annotations \
  --output results.csv
```

Plot an explicitly labeled two-group result table:

```bash
retina-vessel-density plot \
  --input examples/example_results.csv \
  --output example_plot.png \
  --seed 42
```

## Measurement definition

The package composites RGBA pixels on black, treats the red channel as vessel
signal and the blue channel as tissue signal, and calculates a separate
image-wide Otsu threshold for each channel. The annotated radius is divided
into ten non-overlapping annuli.

The historical density definition is preserved:

```text
100 * red-positive pixels / blue-positive pixels
```

If red-positive pixels exceed blue-positive pixels, the denominator changes to
all pixels in that annulus so the reported value remains bounded. Every output
row records `denom_type`, making this fallback visible. Review this denominator
policy for the intended scientific application before interpreting results.

The plotting command shows image-level values, mean and sample standard
deviation. It performs a two-sided Mann-Whitney U test in each zone and applies
Holm adjustment across zones. Repeated zones from the same image are not an
independent longitudinal model.

## Example data

`examples/example_results.csv` contains illustrative values, not experimental
measurements. It exists only to demonstrate deterministic plotting. See
`examples/README.md` for the role of each example file.

## Safe public release

This package does not make network connections, invoke shell commands, read
credentials, or contain remote-compute configuration. Release tooling operates
offline and reports only a relative path plus a rule name; it does not echo a
matched secret value.

Audit the public tree:

```bash
python tools/audit_public_package.py .
```

Build and audit a deterministic archive outside the package directory:

```bash
python tools/build_public_archive.py . ../retina-vessel-density-public.zip
python tools/audit_public_package.py ../retina-vessel-density-public.zip
```

Upload only this audited package directory or its audited archive. Do not upload
the surrounding workspace, version-control history from another project,
virtual environments, caches, logs, or local provenance records.

## Limitations

- Segmentation quality depends on channel preparation and per-image thresholds.
- The fallback denominator is not identical to the usual tissue-positive-area
  denominator.
- The scale calibration is recorded but cancels from the pixel-area ratio.
- Biological replication, paired samples, and repeated-zone dependence require
  a study-specific statistical model beyond this demonstration.
- The annotation GUI used to create coordinates is not bundled; annotation JSON
  can be produced with any tool that preserves image-coordinate geometry.


# Retina Vessel Density & FOXO1 Quantification Toolkit

Two complementary tools for quantifying retinal vessel density (Tool 1) and
FOXO1 protein in endothelial cells (Isolectin B4 positive cells, Tool 2).

[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](docs/cli_tool.md)
[![Windows Portable](https://img.shields.io/badge/Windows-portable%20x64-informational)](docs/portable_app.md)

## Which tool do I need?

| I want to... | Use | Details |
|---|---|---|
| Measure vessel density in ten concentric zones from whole mount retinal images by confocal microscopy | `retina-vessel-density` CLI | [docs/cli_tool.md](docs/cli_tool.md) |
| Quantification of FOXO1 protein in Isolectin B4-positive vascular regions is performed by calculating the false discovery rate of the FOXO1 signal at each individual pixel. All these quantification processes were integrated and implemented as a web browser interface that requires no coding | `ib4mask` (IB4/FOXO1 Portable App) | [docs/portable_app.md](docs/portable_app.md) |

```mermaid
flowchart LR
    A[Retinal image data] --> B{Which question?}
    B -->|Concentric-zone vessel density| C[retina-vessel-density CLI]
    B -->|IB4 vascular territory + FOXO1| D[ib4mask Portable App]
    C --> E[CSV + group-comparison plot]
    D --> F[Q1-Q4 CSV/XLSX + QC images]
```

## Tool 1: `retina-vessel-density` (CLI)

A small Python package that measures Isolectin B4-positive pixels in ten
concentric zones centered on an annotated optic-nerve location, from whole
retinal images.

![Retinal vessel-density CLI workflow](docs/images/cli_workflow.png)

```bash
python -m venv .venv
python -m pip install -e ".[test]"
retina-vessel-density analyze --images clean_images --annotations annotations --output results.csv
```

See [docs/cli_tool.md](docs/cli_tool.md) for the full input schema, all
commands, the measurement definition, and known limitations.

## Tool 2: `ib4mask` — IB4/FOXO1 quantification (Windows portable app, browser UI)

A retina image-analysis package performs the following.

1) Identify retinal vessel area in isolectin B4 images using Gaussian Mixture Model (GMM) segmentation.
2) Then, the false discovery rate (FDR) of FOXO1 signal in individual pixels is calculated to distinguish FOXO1 signals from noise.
3) FOXO1 intensity in retinal vessel cells is quantified within optic-nerve Q1–Q4 quadrants.

Ships as a self-contained Windows x64 portable build (Python bundled, no
install needed) driven entirely from a local browser UI; a source checkout
also exposes a CLI and optional High-Performance Computer (HPC)/Slurm-scale
nucleus-candidate preparation.

```powershell
# after extracting the release ZIP next to your TIFF folder
.\launch_browser.cmd
```

See [docs/portable_app.md](docs/portable_app.md) for download links, setup,
the full pipeline, and how to read the output tables.

![Pixel-level FOXO1 FDR map and intensity thresholds](docs/images/tool2_foxo1_fdr.png)

## Repository layout

```text
TBD/
├── README.md                  # this page
├── docs/
│   ├── cli_tool.md            # retina-vessel-density CLI details
│   ├── portable_app.md        # ib4mask / IB4/FOXO1 Portable App details
│   └── images/                # screenshots referenced from docs/
├── examples/                  # CLI sample images/annotations/results
├── src/retina_vessel_density/ # CLI package source
├── ib4mask/                   # ib4mask package source (see ib4mask/README.md)
│   ├── src/ib4mask/           # Flask-based browser UI + analysis pipeline
│   ├── tests/, docs/, examples/, scripts/
│   ├── containers/, hpc/      # optional Slurm/Apptainer nucleus-prep support
│   └── README.md, README_ja.md, LICENSE, CITATION.cff
├── tools/                     # offline public-release audit scripts (CLI tool)
└── tests/                     # CLI package tests
```

`ib4mask` is vendored as a self-contained subproject: it keeps its own
license, citation metadata, and test suite (`.github/workflows/ib4mask-*.yml`
run them independently of the CLI package's CI).

## Safe public release

This toolkit does not make network connections, invoke remote shell
commands, or read credentials at analysis time. Upload only an audited
package directory or its audited archive. Do not upload the surrounding
workspace, version-control history from another project, virtual
environments, caches, logs, or local provenance records.

## License

Both tools are MIT-licensed. The CLI package's terms are in [LICENSE](LICENSE);
`ib4mask` carries its own identical-terms [`ib4mask/LICENSE`](ib4mask/LICENSE)
and [`ib4mask/CITATION.cff`](ib4mask/CITATION.cff).

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff).

This tool was used in "Cereblon-dependent degradation of FOXO1 by selected
next-generation CelMoDs inhibits angiogenesis" (Li, Ohnuki, et al.,
Laboratory of Cellular Oncology, Center for Cancer Research, National Cancer
Institute, National Institutes of Health), currently under submission; the
full citation will be published after acceptance.


# Web Interface Recovery Documentation Design

## Objective

Create a durable Git restoration point and two timestamped operational documents for the current FOXO1 MIP-FDR browser interface.

## Restoration point

- Repository: `F:\For FOXO1 quantification in retina with without CC-90009\ib4mask-public`
- Commit: `90255a7 chore: create restoration point before FOXO1 normalization changes`
- Annotated tag: `restore-20260720-185709`
- The restoration point follows the IB4 overexpansion fix in commit `fa7df9a`.

## Required documents

Create these files under `organized_web_interface_20260719_173254`:

1. `web_browser_interface_launch_20260720_185709.md`
2. `system_architecture_web_interface_20260720_185709.md`

## Launch document content

The launch guide will contain the verified PowerShell command for the current F: drive, the current project directory, port 8765, browser URL, shutdown instructions, and common path/runtime errors. It will explicitly set `PYTHONPATH` to the `foxo1-mip-fdr` worktree source so the repaired code is used.

## Architecture document content

The architecture guide will identify the frontend, HTTP backend, CLI entry point, MIP-FDR orchestration, IB4 smoothing, local-null/FDR, and quantification modules. It will describe the current data flow from selected MIP annotation through IB4 territory construction, FOXO1 raw MIP, rolling-ball background subtraction, local-null p/q values, cluster filtering, and CSV/TIFF/PNG/JSON outputs. It will document the overexpansion fix and the Git restoration commands.

## Verification

- Confirm both requested files exist and are nonempty.
- Confirm all F: paths used by the launch command exist.
- Run `annotate --help` with the documented Python executable and entry point.
- Confirm the Git tag resolves to commit `90255a7`.
- Scan the documents for stale D: drive launch paths and unresolved placeholders.


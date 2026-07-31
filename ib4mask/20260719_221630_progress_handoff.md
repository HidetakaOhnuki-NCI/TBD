# FOXO1 development progress handoff

Timestamp: 2026-07-19 22:16:30

## Current state

- The MIP-oriented browser workflow is in place.
- Analyze section histograms were made less vertically cramped.
- FOXO1 union quantification now falls back from raw z-plane names to the selected MIP artifact when the per-z mask/ROI is missing.
- The project model now preserves `retina_group` and `source_names` so MIP provenance survives reloads.

## Important files

- [src/ib4mask/project.py](src/ib4mask/project.py)
- [src/ib4mask/foxo1_ib4_union_project.py](src/ib4mask/foxo1_ib4_union_project.py)
- [src/ib4mask/static/style.css](src/ib4mask/static/style.css)
- [src/ib4mask/static/gallery.css](src/ib4mask/static/gallery.css)
- [tests/test_foxo1_ib4_union_project.py](tests/test_foxo1_ib4_union_project.py)

## Verified so far

- Syntax checks passed for the edited Python files.
- `git diff --check` passed.
- The local Python venv in this workspace is still broken when invoked through the venv executable path, so direct pytest execution was blocked.

## Next likely step

- Re-run the relevant FOXO1 resolver and MIP tests once the Python interpreter path issue is fixed, then commit the current state.

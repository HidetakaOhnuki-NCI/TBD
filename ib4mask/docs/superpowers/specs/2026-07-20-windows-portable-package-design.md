# Windows Portable Package Design

## Goal

Create a separate Windows x64 package that launches the current IB4/FOXO1 Browser on another computer without Git, Codex, an installed Python, or a fixed USB drive letter.

## Distribution model

Use a folder distribution rather than a single executable. The package contains a relocatable Python 3.12 runtime, the exact application source, required binary Python distributions, launchers, configuration, provenance, licenses, and checksums. Experimental TIFFs and analysis projects remain outside the package.

The generated package is not committed to Git. Git stores the reproducible builder, launch templates, tests, and documentation.

## Layout

```text
IB4_FOXO1_Portable_Windows_x64_<timestamp>/
  launch_browser.cmd
  launch_browser.ps1
  portable_config.json
  app/ib4_mask.py
  app/src/ib4mask/
  runtime/python.exe
  runtime/Lib/site-packages/
  README_portable_ja.md
  VERSION.json
  checksums.sha256
```

## Path behavior

The launcher resolves its own directory at runtime. Configuration paths are relative to the portable package directory and may contain `..`; command-line `-InputDir` and `-ProjectDir` values override the configuration. No launcher or packaged application file contains an F: or D: drive dependency.

When an existing project is opened after its drive letter changes, `create_or_load_project()` rebases the project root, input root, source image paths, and generated MIP paths to the explicitly supplied current directories. The migrated manifest is saved atomically in the current project directory. Annotation coordinates and analysis results are not altered.

## Builder

`scripts/build_windows_portable.py` accepts explicit runtime, site-packages, application-source, output, input-relative, and project-relative paths. It copies the Python standard runtime without its original site-packages, copies only the required runtime distributions and their metadata, copies the current application without Git/worktree metadata, writes launch/config/provenance files, performs an import smoke test, and writes SHA-256 checksums last.

The initially supported target is Windows x64 with Python 3.12. GPU/CUDA packages are excluded; CPU analysis remains available on machines without NVIDIA software.

## Failure handling

The builder refuses to overwrite an existing output directory unless `--overwrite` is supplied. The launcher displays actionable errors for missing runtime, input directory, project directory, malformed configuration, or an occupied/invalid port. Build failure removes only the incomplete staging directory created by that build.

## Verification

Automated tests cover project-drive rebasing, relative launcher/config generation, overwrite protection, dependency selection, checksum creation, and a package assembled from a fake runtime. The final real package must pass `python -c` imports for NumPy, SciPy, scikit-image, scikit-learn, tifffile, Pillow, psutil, and `ib4mask`, plus `ib4_mask.py --help` from a directory whose absolute path differs from the source tree.

## Scope boundary

This package targets Windows x64 only. It does not bundle image data, existing project results, CUDA, Git, development tests, or the source worktree. A separate Linux/macOS build would require a platform-specific runtime and binary dependencies.

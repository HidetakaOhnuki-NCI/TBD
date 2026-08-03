# 13 Windows Portable Package

## Deliverable

The portable edition is a ZIP package for launching the IB4/FOXO1 Browser on a Windows x64 PC without an installed copy of Python. It does not depend on Git, Codex, a `.venv`, or a fixed drive letter.

```text
IB4_FOXO1_Portable_Windows_x64_20260721_140347.zip
```

Extract the ZIP into the same parent directory as the `TIFF` folder containing the input images. The USB drive may be assigned D:, F:, G:, or another drive letter.

```text
<USB root>/For FOXO1 quantification in retina with without CC-90009/
  TIFF/
  IB4_FOXO1_Portable_Windows_x64_20260721_140347/
```

## Launch

Double-click `launch_browser.cmd` in the extracted folder. By default, it opens:

```text
Input:   ../TIFF
Project: ./local_project
Port:    8765
```

`local_project` is included as an empty folder. On the first launch, `project.json` and related files are created in this folder. The same project is reused on subsequent launches. Image data and the approximately 76.8 GB of analysis results generated in the original development environment are not included in the portable ZIP.

To use a different project, override the paths from PowerShell:

```powershell
.\launch_browser.ps1 `
  -InputDir <path-to-your-TIFF-folder> `
  -ProjectDir <path-to-your-project-folder> `
  -Port 8765
```

## Changing drives

Even if the saved `project.json` contains an old drive letter, paths are rebound at launch to the current Input and Project directories shown by the launcher. Original images are resolved from `<InputDir>/<name>`, and MIP images are resolved from `<ProjectDir>/mip_inputs/<name>`. Coordinates in the annotation JSON and existing analysis results are not changed.

## Integrity verification

Record the SHA-256 of the ZIP separately when it is distributed. After extraction, each file can be verified against the package's `checksums.sha256` file.

Example PowerShell command for verifying the ZIP:

```powershell
Get-FileHash -Algorithm SHA256 ".\IB4_FOXO1_Portable_Windows_x64_20260721_140347.zip"
```

## Supported scope

- Windows x64
- CPU analysis
- Bundled Python 3.12
- The current Browser, including optic-nerve marking and Q1–Q4 FOXO1 analysis

The package does not include CUDA/GPU packages, image data, Git history, or development tests.

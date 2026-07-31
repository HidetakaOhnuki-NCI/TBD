# Windows Portable Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a relocatable Windows x64 IB4/FOXO1 Browser package that runs without installed Python, Git, Codex, or a fixed drive letter.

**Architecture:** Add project-path rebasing at the existing project-load boundary, then add a deterministic Python builder that assembles a folder distribution from an explicit Python 3.12 runtime and installed binary distributions. PowerShell and CMD launchers resolve all paths from their own location and pass the current input/project directories to the unchanged Browser CLI.

**Tech Stack:** Python 3.12, PowerShell 5+, Windows CMD, pathlib/shutil/importlib.metadata/hashlib, pytest.

## Global Constraints

- Windows x64 and Python 3.12 are the only initial portable target.
- The generated distribution must not require Git, Codex, an installed Python, or a fixed drive letter.
- Existing annotations and quantitative outputs must not be modified by path rebasing.
- GPU/CUDA packages and experimental image data are excluded.
- Generated distribution directories are not committed to Git.

---

### Task 1: Rebase moved project paths

**Files:**
- Modify: `.worktrees/foxo1-mip-fdr/src/ib4mask/project.py`
- Create: `.worktrees/foxo1-mip-fdr/tests/test_project_portability.py`

**Interfaces:**
- Consumes: `create_or_load_project(input_dir, project_dir)` and the schema-1 `project.json` structure.
- Produces: `rebase_project_paths(project, input_dir, project_dir) -> bool`.

- [ ] Write a test that moves a manifest containing old-drive source and MIP paths to a new temporary root.
- [ ] Run the test and confirm that the loaded project still reports the old paths.
- [ ] Implement rebasing to explicit current roots, preferring `<input>/<name>` for source entries and `<project>/mip_inputs/<name>` for MIP entries.
- [ ] Save the migrated manifest in the current project directory and verify the original annotation JSON is byte-identical.
- [ ] Run the portability and existing project tests, then commit.

### Task 2: Generate launcher and package metadata

**Files:**
- Create: `scripts/build_windows_portable.py`
- Create: `tests/test_windows_portable_builder.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces: `render_launcher_ps1()`, `render_launcher_cmd()`, `write_config()`, `write_version()`, and `write_checksums()`.

- [ ] Write tests for relative config values, launcher self-location, command-line overrides, version provenance, deterministic checksum ordering, and output exclusion.
- [ ] Run the tests and confirm the builder module/functions are missing.
- [ ] Implement the minimal rendering and metadata functions.
- [ ] Run the focused tests and commit.

### Task 3: Assemble a portable Python runtime

**Files:**
- Modify: `scripts/build_windows_portable.py`
- Modify: `tests/test_windows_portable_builder.py`

**Interfaces:**
- Consumes: explicit `--runtime`, `--site-packages`, `--source`, and `--output` paths.
- Produces: `build_portable_package(options) -> pathlib.Path`.

- [ ] Add failing tests using fake runtime, source, distributions, and an output path containing spaces.
- [ ] Verify failures for missing runtime, missing required distributions, and existing output without overwrite.
- [ ] Implement staging, filtered runtime copy, required-distribution copy, application copy, atomic publication, and staging cleanup.
- [ ] Add checksum generation after all payload files exist.
- [ ] Run focused tests and commit.

### Task 4: Build and smoke-test the real package

**Files:**
- Create: `docs/ja/13_Windows_Portable版.md`
- Modify: `README.md`

**Interfaces:**
- Produces: a timestamped `IB4_FOXO1_Portable_Windows_x64_*` folder outside Git.

- [ ] Run the builder using the current Python 3.12 runtime, current venv site-packages, and the FOXO1 worktree source.
- [ ] Run the packaged interpreter import smoke test and `app/ib4_mask.py --help` from a relocated working directory.
- [ ] Verify the package contains no absolute F: or D: path in launcher/config/application text files.
- [ ] Document double-click launch, PowerShell overrides, drive changes, and troubleshooting.
- [ ] Run focused tests, compile checks, `git diff --check`, and commit documentation/build tooling.

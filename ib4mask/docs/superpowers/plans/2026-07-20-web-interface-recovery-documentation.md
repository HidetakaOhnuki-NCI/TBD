# Web Interface Recovery Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create two timestamped, verified documents that allow the current FOXO1 MIP-FDR browser interface and its repaired architecture to be understood and recovered on the F: drive.

**Architecture:** The launch guide is a concise operator runbook. The architecture guide is a provenance and recovery reference tied to the current source files, output directories, commit, and tag.

**Tech Stack:** Markdown, PowerShell, Python 3.12, Git, local `ib4mask` CLI

## Global Constraints

- Use timestamp `20260720_185709` in both requested filenames.
- Use current F: paths in executable commands; do not leave D: paths as active commands.
- Use project `IB4_manual_project_fresh_20260720_004239` and port `8765`.
- Document restoration commit `90255a7`, tag `restore-20260720-185709`, and IB4 expansion fix `fa7df9a`.
- Do not overwrite or regenerate analysis TIFF, CSV, PNG, or JSON outputs.

---

### Task 1: Browser launch runbook

**Files:**
- Create: `F:\For FOXO1 quantification in retina with without CC-90009\organized_web_interface_20260719_173254\web_browser_interface_launch_20260720_185709.md`

**Interfaces:**
- Consumes: current F: paths, `.venv` Python, `ib4_mask.py annotate`
- Produces: one copy/paste-ready PowerShell launch procedure

- [ ] **Step 1: Create the launch document**

Include prerequisites, verified paths, a multiline PowerShell command that sets `PYTHONPATH`, browser URL `http://127.0.0.1:8765/`, Ctrl+C shutdown, and troubleshooting for stale D: paths, occupied port, missing overlay, and wrong interpreter.

- [ ] **Step 2: Verify the documented executable and CLI**

```powershell
& "F:\For FOXO1 quantification in retina with without CC-90009\organized_web_interface_20260719_173254\TIFF\.venv\Scripts\python.exe" `
  "F:\For FOXO1 quantification in retina with without CC-90009\ib4mask-public\.worktrees\foxo1-mip-fdr\ib4_mask.py" annotate --help
```

Expected: exit code 0 and help containing `--project`, `--port`, and positional `input`.

### Task 2: Architecture and recovery reference

**Files:**
- Create: `F:\For FOXO1 quantification in retina with without CC-90009\organized_web_interface_20260719_173254\system_architecture_web_interface_20260720_185709.md`

**Interfaces:**
- Consumes: current source tree, output tree, commits `fa7df9a` and `90255a7`
- Produces: module map, data-flow explanation, output contract, and restoration procedure

- [ ] **Step 1: Create the architecture document**

Identify `ib4_mask.py`, `cli.py`, `webapp.py`, frontend assets, `foxo1_mip_fdr_project.py`, `ib4_smoothing.py`, `foxo1_background.py`, `foxo1_local_null.py`, and `foxo1_fdr_artifacts.py`. Describe selected MIP mask handling, raw ch01 MIP, 100-um rolling-ball subtraction, robust local-null standardization, one-sided p-values, Retina-level BH FDR, cluster filtering, and result artifacts.

- [ ] **Step 2: Document recovery commands**

```powershell
Set-Location "F:\For FOXO1 quantification in retina with without CC-90009\ib4mask-public"
git status --short
git show --stat restore-20260720-185709
git switch --detach restore-20260720-185709
```

Explain that `git switch --detach` should only be run when the worktree is clean and that returning to current development uses `git switch master`.

- [ ] **Step 3: Validate both documents**

```powershell
$docRoot = "F:\For FOXO1 quantification in retina with without CC-90009\organized_web_interface_20260719_173254"
Get-Item -LiteralPath "$docRoot\web_browser_interface_launch_20260720_185709.md"
Get-Item -LiteralPath "$docRoot\system_architecture_web_interface_20260720_185709.md"
Select-String -LiteralPath "$docRoot\web_browser_interface_launch_20260720_185709.md","$docRoot\system_architecture_web_interface_20260720_185709.md" -Pattern 'D:\\|TBD|TODO'
git rev-list -n 1 restore-20260720-185709
```

Expected: both files are nonempty; no active D: command or placeholder is found; the tag resolves to commit `90255a7`.


from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from packaging.requirements import Requirement


DEFAULT_REQUIRED_DISTRIBUTIONS = (
    "numpy",
    "scipy",
    "scikit-image",
    "scikit-learn",
    "tifffile",
    "pillow",
    "psutil",
    "imageio",
    "networkx",
    "packaging",
    "lazy-loader",
    "joblib",
    "threadpoolctl",
)


@dataclass(frozen=True)
class BuildOptions:
    runtime: Path
    site_packages: Path
    source: Path
    output: Path
    input_dir: str = "../organized_web_interface_20260719_173254/TIFF"
    project_dir: str = "../organized_web_interface_20260719_173254/TIFF/IB4_manual_project_fresh_20260720_004239"
    port: int = 8765
    version: str = "0.3.0.dev0"
    commit: str = "unknown"
    required_distributions: tuple[str, ...] = DEFAULT_REQUIRED_DISTRIBUTIONS
    overwrite: bool = False
    smoke_test: bool = True


def render_launcher_ps1() -> str:
    return r'''param(
    [string]$InputDir = "",
    [string]$ProjectDir = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$ConfigPath = Join-Path $PSScriptRoot "portable_config.json"
if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "Portable configuration not found: $ConfigPath"
}
$Config = Get-Content -Raw -LiteralPath $ConfigPath | ConvertFrom-Json

function Resolve-PortablePath([string]$Value) {
    if ([System.IO.Path]::IsPathRooted($Value)) {
        return [System.IO.Path]::GetFullPath($Value)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Value))
}

if (-not $InputDir) { $InputDir = Resolve-PortablePath $Config.input_dir }
else { $InputDir = [System.IO.Path]::GetFullPath($InputDir) }
if (-not $ProjectDir) { $ProjectDir = Resolve-PortablePath $Config.project_dir }
else { $ProjectDir = [System.IO.Path]::GetFullPath($ProjectDir) }
if ($Port -eq 0) { $Port = [int]$Config.port }

$Python = Join-Path $PSScriptRoot "runtime\python.exe"
$Application = Join-Path $PSScriptRoot "app\ib4_mask.py"
foreach ($Required in @($Python, $Application)) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Required path not found: $Required" }
}
if ($Port -lt 1 -or $Port -gt 65535) { throw "Port must be between 1 and 65535: $Port" }

if (-not (Test-Path -LiteralPath $ProjectDir)) {
    New-Item -ItemType Directory -Path $ProjectDir -Force | Out-Null
}

if (-not (Test-Path -LiteralPath $InputDir)) {
    New-Item -ItemType Directory -Path $InputDir -Force | Out-Null
    Write-Host ""
    Write-Host "The input image folder did not exist, so it was created for you:"
    Write-Host "  $InputDir"
    Write-Host ""
    Write-Host "Copy your multi-channel TIFF z-stack images into that folder, then"
    Write-Host "double-click launch_browser.cmd again to start the browser UI."
    Write-Host ""
    Write-Host "[JA] 入力画像フォルダーが見つからなかったため、以下の場所に作成しました:"
    Write-Host "  $InputDir"
    Write-Host "[JA] このフォルダーに解析したいTIFF画像をコピーしてから、"
    Write-Host "[JA] もう一度 launch_browser.cmd をダブルクリックしてください。"
    Write-Host ""
    exit 1
}

$env:PYTHONPATH = Join-Path $PSScriptRoot "app\src"
Write-Host "Starting IB4/FOXO1 Browser on http://127.0.0.1:$Port"
Write-Host "Input:   $InputDir"
Write-Host "Project: $ProjectDir"
& $Python $Application annotate --project $ProjectDir --port $Port $InputDir
exit $LASTEXITCODE
'''


def render_launcher_cmd() -> str:
    return """@echo off\r
setlocal\r
powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%~dp0launch_browser.ps1\" %*\r
if errorlevel 1 pause\r
exit /b %errorlevel%\r
"""


def write_config(path: Path, *, input_dir: str, project_dir: str, port: int) -> None:
    if not 1 <= int(port) <= 65535:
        raise ValueError(f"port must be between 1 and 65535: {port}")
    payload = {
        "input_dir": input_dir.replace("\\", "/"),
        "project_dir": project_dir.replace("\\", "/"),
        "port": int(port),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_version(path: Path, *, version: str, commit: str) -> None:
    payload = {
        "package": "IB4_FOXO1_Portable_Windows_x64",
        "version": version,
        "git_commit": commit,
        "python_target": "3.12",
        "platform_target": "Windows x64",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_checksums(root: Path, destination: Path) -> None:
    root = root.resolve()
    destination = destination.resolve()
    entries: list[tuple[str, str]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.resolve() == destination:
            continue
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        entries.append((relative, digest.hexdigest()))
    entries.sort(key=lambda item: item[0].casefold())
    destination.write_text(
        "".join(f"{digest}  {relative}\n" for relative, digest in entries),
        encoding="utf-8",
    )


def _normalized_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _copy_runtime(runtime: Path, destination: Path) -> None:
    if not (runtime / "python.exe").is_file():
        raise FileNotFoundError(f"Python runtime does not contain python.exe: {runtime}")

    runtime_lib = (runtime / "Lib").resolve()

    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored = {name for name in names if name == "__pycache__" or name.endswith((".pyc", ".pyo"))}
        current = Path(directory).resolve()
        if current == runtime.resolve():
            ignored.update(name for name in names if name in {"Scripts", "include", "libs"})
        if current == runtime_lib:
            ignored.update(name for name in names if name == "site-packages")
        return ignored

    shutil.copytree(runtime, destination, ignore=ignore)


def _installed_distributions(site_packages: Path) -> dict[str, importlib.metadata.Distribution]:
    return {
        _normalized_distribution_name(dist.metadata["Name"]): dist
        for dist in importlib.metadata.distributions(path=[str(site_packages)])
        if dist.metadata.get("Name")
    }


def _copy_required_distributions(
    site_packages: Path,
    destination: Path,
    required: tuple[str, ...],
) -> None:
    installed = _installed_distributions(site_packages)
    missing = [name for name in required if _normalized_distribution_name(name) not in installed]
    if missing:
        raise RuntimeError("required distributions are not installed: " + ", ".join(missing))

    selected: set[str] = set()
    pending = [_normalized_distribution_name(name) for name in required]
    while pending:
        normalized = pending.pop()
        if normalized in selected:
            continue
        distribution = installed.get(normalized)
        if distribution is None:
            raise RuntimeError(f"required transitive distribution is not installed: {normalized}")
        selected.add(normalized)
        for requirement_text in distribution.requires or ():
            requirement = Requirement(requirement_text)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            dependency = _normalized_distribution_name(requirement.name)
            if dependency not in installed:
                raise RuntimeError(
                    f"required transitive distribution is not installed: {requirement.name} "
                    f"(required by {distribution.metadata['Name']})"
                )
            if dependency not in selected:
                pending.append(dependency)

    destination.mkdir(parents=True, exist_ok=True)
    source_root = site_packages.resolve()
    copied: set[str] = set()
    for normalized in sorted(selected):
        distribution = installed[normalized]
        requested = distribution.metadata["Name"]
        if distribution.files is None:
            raise RuntimeError(f"installed distribution has no file manifest: {requested}")
        for relative in distribution.files:
            source = (site_packages / relative).resolve()
            if not source.is_relative_to(source_root) or not source.is_file():
                continue
            key = source.relative_to(source_root).as_posix().casefold()
            if key in copied:
                continue
            target = destination / source.relative_to(source_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.add(key)


def _copy_application(source: Path, destination: Path) -> None:
    entrypoint = source / "ib4_mask.py"
    package = source / "src" / "ib4mask"
    if not entrypoint.is_file() or not package.is_dir():
        raise FileNotFoundError(f"application source must contain ib4_mask.py and src/ib4mask: {source}")
    destination.mkdir(parents=True)
    shutil.copy2(entrypoint, destination / "ib4_mask.py")
    shutil.copytree(
        package,
        destination / "src" / "ib4mask",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _portable_readme() -> str:
    return """# IB4/FOXO1 Windows Portable版

`launch_browser.cmd` をダブルクリックして起動します。USBのドライブ文字は固定されていません。

既定のデータ位置は `portable_config.json` に、Portableフォルダーからの相対パスで保存されています。
別の場所を使用する場合はPowerShellから次のように上書きできます。

```powershell
.\\launch_browser.ps1 -InputDir <path-to-your-TIFF-folder> -ProjectDir <path-to-your-project-folder> -Port 8765
```

対応環境: Windows x64。Python、Git、Codexの別途インストールは不要です。
"""


def smoke_environment(package: Path, *, base: dict[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    environment["PYTHONPATH"] = str(package / "app" / "src")
    return environment


def _run_smoke_test(package: Path) -> None:
    python = package / "runtime" / "python.exe"
    app = package / "app" / "ib4_mask.py"
    environment = smoke_environment(package)
    import_code = (
        "import numpy, scipy, skimage, sklearn, tifffile, PIL, psutil, ib4mask; "
        "print('portable imports ok')"
    )
    subprocess.run(
        [str(python), "-c", import_code],
        cwd=package,
        env=environment,
        check=True,
    )
    subprocess.run(
        [str(python), str(app), "--help"],
        cwd=package,
        env=environment,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def build_portable_package(options: BuildOptions) -> Path:
    runtime = options.runtime.resolve()
    site_packages = options.site_packages.resolve()
    source = options.source.resolve()
    output = options.output.resolve()
    if not site_packages.is_dir():
        raise FileNotFoundError(f"site-packages directory not found: {site_packages}")
    if output.exists() and not options.overwrite:
        raise FileExistsError(f"portable output already exists: {output}")
    if output.parent == output or not output.name:
        raise ValueError(f"unsafe portable output path: {output}")

    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    try:
        _copy_runtime(runtime, staging / "runtime")
        _copy_required_distributions(
            site_packages,
            staging / "runtime" / "Lib" / "site-packages",
            options.required_distributions,
        )
        _copy_application(source, staging / "app")
        (staging / "launch_browser.ps1").write_text(render_launcher_ps1(), encoding="utf-8-sig")
        (staging / "launch_browser.cmd").write_text(render_launcher_cmd(), encoding="utf-8")
        write_config(
            staging / "portable_config.json",
            input_dir=options.input_dir,
            project_dir=options.project_dir,
            port=options.port,
        )
        write_version(staging / "VERSION.json", version=options.version, commit=options.commit)
        (staging / "README_portable_ja.md").write_text(_portable_readme(), encoding="utf-8")
        if options.smoke_test:
            _run_smoke_test(staging)
        write_checksums(staging, staging / "checksums.sha256")
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)
        return output
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Windows x64 IB4/FOXO1 portable folder")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-dir", default=BuildOptions.input_dir)
    parser.add_argument("--project-dir", default=BuildOptions.project_dir)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--version", default="0.3.0.dev0")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-smoke-test", action="store_true")
    arguments = parser.parse_args(argv)
    result = build_portable_package(BuildOptions(
        runtime=arguments.runtime,
        site_packages=arguments.site_packages,
        source=arguments.source,
        output=arguments.output,
        input_dir=arguments.input_dir,
        project_dir=arguments.project_dir,
        port=arguments.port,
        version=arguments.version,
        commit=arguments.commit,
        overwrite=arguments.overwrite,
        smoke_test=not arguments.no_smoke_test,
    ))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

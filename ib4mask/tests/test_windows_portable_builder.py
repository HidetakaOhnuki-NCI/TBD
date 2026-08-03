from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.build_windows_portable import (
    BuildOptions,
    build_portable_package,
    render_launcher_cmd,
    render_launcher_ps1,
    smoke_environment,
    write_checksums,
    write_config,
    write_version,
)
import pytest


def _contains_japanese_script(text: str) -> bool:
    return any(
        0x3040 <= ord(character) <= 0x30FF or 0x4E00 <= ord(character) <= 0x9FFF
        for character in text
    )


def test_launchers_resolve_from_package_location_and_accept_overrides():
    powershell = render_launcher_ps1()
    cmd = render_launcher_cmd()

    assert "$PSScriptRoot" in powershell
    assert "[string]$InputDir" in powershell
    assert "[string]$ProjectDir" in powershell
    assert "[int]$Port" in powershell
    assert 'runtime\\python.exe' in powershell
    assert "F:\\" not in powershell and "D:\\" not in powershell
    assert "%~dp0launch_browser.ps1" in cmd
    assert "%*" in cmd


def test_config_paths_are_stored_relative_to_the_package(tmp_path: Path):
    destination = tmp_path / "portable_config.json"
    write_config(
        destination,
        input_dir="../organized/TIFF",
        project_dir="../organized/TIFF/project",
        port=8765,
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload == {
        "input_dir": "../organized/TIFF",
        "project_dir": "../organized/TIFF/project",
        "port": 8765,
    }


def test_version_and_checksums_are_deterministic(tmp_path: Path):
    write_version(tmp_path / "VERSION.json", version="0.3.0.dev0", commit="abc123")
    (tmp_path / "z.txt").write_text("z", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    checksum_path = tmp_path / "checksums.sha256"
    write_checksums(tmp_path, checksum_path)

    version = json.loads((tmp_path / "VERSION.json").read_text(encoding="utf-8"))
    assert version["version"] == "0.3.0.dev0"
    assert version["git_commit"] == "abc123"
    lines = checksum_path.read_text(encoding="utf-8").splitlines()
    names = [line.split("  ", 1)[1] for line in lines]
    assert names == sorted(names, key=str.casefold)
    assert "checksums.sha256" not in names
    expected = hashlib.sha256(b"a").hexdigest()
    assert f"{expected}  a.txt" in lines


def test_generated_portable_directories_are_git_ignored():
    ignore = Path(".gitignore").read_text(encoding="utf-8")
    assert "portable_dist/" in ignore


def test_smoke_environment_preserves_windows_runtime_variables(tmp_path: Path):
    original = {"SystemRoot": r"C:\Windows", "PATH": r"C:\Windows\System32"}
    environment = smoke_environment(tmp_path, base=original)

    assert environment["SystemRoot"] == original["SystemRoot"]
    assert environment["PATH"] == original["PATH"]
    assert environment["PYTHONPATH"] == str(tmp_path / "app" / "src")


def _fake_distribution(
    site_packages: Path,
    name: str,
    module: str,
    *,
    requires: tuple[str, ...] = (),
) -> None:
    package = site_packages / module
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"NAME = {name!r}\n", encoding="utf-8")
    metadata = site_packages / f"{name}-1.0.dist-info"
    metadata.mkdir()
    metadata_text = f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
    metadata_text += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    (metadata / "METADATA").write_text(metadata_text, encoding="utf-8")
    (metadata / "RECORD").write_text(
        f"{module}/__init__.py,,\n{name}-1.0.dist-info/METADATA,,\n{name}-1.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )


def _fake_build_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    runtime = tmp_path / "source runtime"
    (runtime / "Lib" / "site-packages").mkdir(parents=True)
    (runtime / "python.exe").write_bytes(b"python")
    (runtime / "python312.dll").write_bytes(b"dll")
    (runtime / "Lib" / "os.py").write_text("", encoding="utf-8")
    (runtime / "Lib" / "site-packages" / "do_not_copy.txt").write_text("junk", encoding="utf-8")

    site_packages = tmp_path / "installed packages"
    site_packages.mkdir()
    _fake_distribution(site_packages, "numpy", "numpy")

    source = tmp_path / "application source"
    (source / "src" / "ib4mask").mkdir(parents=True)
    (source / "ib4_mask.py").write_text("print('portable')\n", encoding="utf-8")
    (source / "src" / "ib4mask" / "__init__.py").write_text("", encoding="utf-8")
    return runtime, site_packages, source


def test_builder_assembles_package_in_path_with_spaces(tmp_path: Path):
    runtime, site_packages, source = _fake_build_inputs(tmp_path)
    output = tmp_path / "portable output with spaces"
    result = build_portable_package(BuildOptions(
        runtime=runtime,
        site_packages=site_packages,
        source=source,
        output=output,
        input_dir="../data/TIFF",
        project_dir="../data/TIFF/project",
        required_distributions=("numpy",),
        smoke_test=False,
    ))

    assert result == output.resolve()
    assert (output / "runtime" / "python.exe").read_bytes() == b"python"
    assert (output / "runtime" / "Lib" / "site-packages" / "numpy" / "__init__.py").is_file()
    assert not (output / "runtime" / "Lib" / "site-packages" / "do_not_copy.txt").exists()
    assert (output / "app" / "src" / "ib4mask" / "__init__.py").is_file()
    assert (output / "launch_browser.cmd").is_file()
    portable_readme = output / "README_portable.md"
    assert portable_readme.is_file()
    assert not (output / "README_portable_ja.md").exists()
    assert not _contains_japanese_script(portable_readme.read_text(encoding="utf-8"))
    assert (output / "checksums.sha256").is_file()


def test_builder_refuses_existing_output_without_overwrite(tmp_path: Path):
    runtime, site_packages, source = _fake_build_inputs(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        build_portable_package(BuildOptions(
            runtime=runtime,
            site_packages=site_packages,
            source=source,
            output=output,
            required_distributions=("numpy",),
            smoke_test=False,
        ))


def test_builder_reports_missing_required_distribution(tmp_path: Path):
    runtime, site_packages, source = _fake_build_inputs(tmp_path)

    with pytest.raises(RuntimeError, match="scipy"):
        build_portable_package(BuildOptions(
            runtime=runtime,
            site_packages=site_packages,
            source=source,
            output=tmp_path / "output",
            required_distributions=("numpy", "scipy"),
            smoke_test=False,
        ))
    assert not (tmp_path / "output").exists()


def test_builder_includes_transitive_runtime_distributions(tmp_path: Path):
    runtime, site_packages, source = _fake_build_inputs(tmp_path)
    _fake_distribution(site_packages, "parent-package", "parent_package", requires=("child-package>=1",))
    _fake_distribution(site_packages, "child-package", "child_package")
    output = tmp_path / "transitive output"

    build_portable_package(BuildOptions(
        runtime=runtime,
        site_packages=site_packages,
        source=source,
        output=output,
        required_distributions=("parent-package",),
        smoke_test=False,
    ))

    packaged = output / "runtime" / "Lib" / "site-packages"
    assert (packaged / "parent_package" / "__init__.py").is_file()
    assert (packaged / "child_package" / "__init__.py").is_file()

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LOCKS = (
    ROOT / "environments/requirements-linux-py312.lock.txt",
    ROOT / "environments/requirements-windows-py312.lock.txt",
    ROOT / "environments/requirements-dev.lock.txt",
)


def test_pyproject_declares_release_metadata_and_package_data():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.0.dev0"' in text
    assert 'license = "MIT"' in text
    assert 'readme = "README.md"' in text
    assert 'license = "MIT"' in text
    assert "Programming Language :: Python :: 3.11" in text
    assert "Programming Language :: Python :: 3.12" in text
    assert 'ib4-mask = "ib4mask.cli:main"' in text
    assert 'static/*.html' in text and 'static/*.js' in text and 'static/*.css' in text


def test_lock_inputs_and_generated_hash_locks_exist():
    for name in (
        "requirements-linux-py312.in",
        "requirements-windows-py312.in",
        "requirements-dev.in",
        "environment.yml",
    ):
        assert (ROOT / "environments" / name).is_file()
    for lock in LOCKS:
        text = lock.read_text(encoding="utf-8")
        requirements = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "--", "\\"))
        ]
        assert requirements
        assert all("==" in line or line.startswith("-") for line in requirements)
        assert "--hash=sha256:" in text


def test_conda_environment_pins_python_and_uses_linux_lock_and_wheel():
    text = (ROOT / "environments/environment.yml").read_text(encoding="utf-8")
    installer = (ROOT / "environments/install_linux_environment.sh").read_text(encoding="utf-8")
    assert re.search(r"python=3\.12\.\d+", text)
    assert "requirements-linux-py312.lock.txt" not in text
    assert "--require-hashes" in installer
    assert "requirements-linux-py312.lock.txt" in installer
    assert "--no-deps" in installer
    assert "ib4mask-0.3.0.dev0" in installer


def test_linux_shell_helpers_are_executable_in_git():
    import subprocess

    paths = (
        "containers/build.sh",
        "containers/verify_container.sh",
        "environments/install_linux_environment.sh",
        "hpc/biowulf/submit_example.sh",
        "hpc/biowulf/swarm_example.sh",
        "hpc/biowulf/verify_release_job.sh",
        "hpc/slurm/nuclei_array.sh",
        "hpc/slurm/nuclei_finalize.sh",
    )
    modes = subprocess.check_output(
        ["git", "ls-files", "--stage", "--", *paths], cwd=ROOT, text=True
    )
    for path in paths:
        assert re.search(rf"^100755 [0-9a-f]+ 0\s+{re.escape(path)}$", modes, re.MULTILINE)


def test_shell_scripts_are_forced_to_lf_for_windows_to_linux_transfer():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attributes
    for path in ROOT.rglob("*.sh"):
        assert b"\r\n" not in path.read_bytes(), path


def test_apptainer_definition_is_digest_pinned_and_self_checks():
    text = (ROOT / "containers/Apptainer.def").read_text(encoding="utf-8")
    assert re.search(r"From: python:3\.12[^\s]*@sha256:[0-9a-f]{64}", text)
    assert "pip install --require-hashes" in text
    assert "pip install --no-deps" in text
    assert "ib4-mask self-check" in text
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f"{variable}=1" in text


def test_container_helpers_verify_synthetic_workflow():
    build = (ROOT / "containers/build.sh").read_text(encoding="utf-8")
    verify = (ROOT / "containers/verify_container.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in build and "set -euo pipefail" in verify
    assert "python -m build" in build
    assert "ib4-mask self-check" in verify
    assert "examples/synthetic_retina/generate.py" in verify
    assert "nuclei-run-local" in verify
    assert "nuclei-bundle-check" in verify
    assert "sha256sum" in verify

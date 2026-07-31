from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import zipfile


@dataclass(frozen=True, order=True)
class ReleaseFinding:
    path: str
    reason: str


_BINARY_EXTENSIONS = {
    ".tif", ".tiff", ".czi", ".lif", ".nd2", ".svs", ".scn", ".vsi",
}
_PROJECT_COMPONENTS = {
    "ib4_manual_project", "endothelial_nuclei", ".work", "annotations_backup",
}
_TREATMENT_FILENAME_TOKENS = {
    "control", "vehicle", "treated", "treatment", "drug", "cc-90009", "cc90009",
}
_SELF_REFERENTIAL = {
    "scripts/check_public_release.py",
    "tests/test_public_release_scan.py",
    "tests/test_synthetic_end_to_end.py",
    "tests/test_nucleus_manifest.py",
    "tests/test_nucleus_plan.py",
    "tests/test_hpc_scripts.py",
    "tests/test_windows_portable_builder.py",
}
_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
_UNC_PATH = re.compile(r"\\\\[A-Za-z0-9._-]+[\\/]")
_HPC_USER_PATH = re.compile(r"/(?:data|home)/[A-Za-z0-9._-]+(?:/|\b)")
_CREDENTIALS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(r"(?im)^\s*(?:password|passwd|api[_-]?key|access[_-]?token)\s*[:=]\s*\S+"),
)


def _tracked_files(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files", "-z"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    )
    return sorted(item.decode("utf-8") for item in result.stdout.split(b"\0") if item)


def _path_findings(relative: str) -> list[ReleaseFinding]:
    path = PurePosixPath(relative)
    lowered = relative.lower()
    findings: list[ReleaseFinding] = []
    if path.suffix.lower() in _BINARY_EXTENSIONS:
        findings.append(ReleaseFinding(relative, "experimental binary image is tracked"))
    if any(part.lower() in _PROJECT_COMPONENTS for part in path.parts):
        findings.append(ReleaseFinding(relative, "generated project output is tracked"))
    if any(token in lowered for token in _TREATMENT_FILENAME_TOKENS):
        findings.append(ReleaseFinding(relative, "treatment/sample token appears in filename"))
    if path.name.lower() in {"id_rsa", "id_ed25519", ".env", "credentials", "credentials.json"}:
        findings.append(ReleaseFinding(relative, "credential or private-key file is tracked"))
    return findings


def _content_findings(relative: str, data: bytes) -> list[ReleaseFinding]:
    if any(relative == path or relative.endswith(f"/{path}") for path in _SELF_REFERENTIAL):
        return []
    if b"\x00" in data[:8192]:
        return []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return []
    findings: list[ReleaseFinding] = []
    if _WINDOWS_PATH.search(text) or _UNC_PATH.search(text):
        findings.append(ReleaseFinding(relative, "Windows absolute path or UNC path is embedded"))
    if _HPC_USER_PATH.search(text):
        findings.append(ReleaseFinding(relative, "literal HPC user path is embedded"))
    if any(pattern.search(text) for pattern in _CREDENTIALS):
        findings.append(ReleaseFinding(relative, "credential-like content is embedded"))
    return findings


def scan_repository(root: Path | str) -> list[ReleaseFinding]:
    root = Path(root).resolve()
    findings: list[ReleaseFinding] = []
    for relative in _tracked_files(root):
        findings.extend(_path_findings(relative))
        path = root / relative
        if path.is_file() and path.stat().st_size <= 5_000_000:
            findings.extend(_content_findings(relative, path.read_bytes()))
    return sorted(set(findings))


def scan_release_artifacts(root: Path | str) -> list[ReleaseFinding]:
    root = Path(root).resolve()
    findings: list[ReleaseFinding] = []
    for archive in sorted((root / "dist").glob("ib4mask-*")) if (root / "dist").is_dir() else ():
        members: list[tuple[str, bytes | None]]
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as stream:
                members = [
                    (info.filename, stream.read(info) if info.file_size <= 5_000_000 else None)
                    for info in stream.infolist()
                    if not info.is_dir()
                ]
        elif archive.name.endswith((".tar.gz", ".tar.bz2")):
            with tarfile.open(archive) as stream:
                members = []
                for info in stream.getmembers():
                    if not info.isfile():
                        continue
                    extracted = stream.extractfile(info)
                    members.append(
                        (info.name, extracted.read() if extracted and info.size <= 5_000_000 else None)
                    )
        else:
            continue
        for name, data in members:
            normalized = PurePosixPath(name).as_posix()
            for finding in _path_findings(normalized):
                findings.append(ReleaseFinding(f"{archive.name}:{normalized}", finding.reason))
            if data is not None:
                for finding in _content_findings(normalized, data):
                    findings.append(ReleaseFinding(f"{archive.name}:{normalized}", finding.reason))
    return sorted(set(findings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Block private or experimental files from a public release")
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args(argv)
    findings = scan_repository(args.root) + scan_release_artifacts(args.root)
    for finding in sorted(set(findings)):
        print(f"{finding.path}: {finding.reason}")
    if findings:
        print(f"Release scan failed: {len(set(findings))} finding(s)", file=sys.stderr)
        return 1
    print("Release scan passed: zero findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline auditing and deterministic packaging for a public release."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

from PIL import Image


TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".csv", ".txt"}
ALLOWED_SUFFIXES = TEXT_SUFFIXES | {".png"}
ALLOWED_SPECIAL_FILES = {"LICENSE", ".gitignore"}
PROHIBITED_PARTS = {
    ".git",
    ".venv",
    ".local_release",
}
REPOSITORY_METADATA_PARTS = {".git"}
GENERATED_PARTS = {".pytest_cache", "__pycache__", "build", "dist"}
SENSITIVE_TOKEN_HASHES = {
    "6183842e9dfc52f4347dc185a133b872b1a29104990d2c9f2bb6b40f01ad6945",
    "fa8c32c375e28203b7ed394010c8abb04099f8b25ef9032c01d98f72d64a652a",
    "f7eddddd337009c487b9cbf630e21657de7afa4825344086dcce15f76911f70b",
    "3899d1399cb462032c0dc4c12888e1f0a549f185902914034bc9217f9402ff8a",
    "f23d9ddc114c84a6ab30adffdd788b92a961825d58149a80b820ee3e0b9dd608",
    "d4f6178d8b932bd1fe4c96c9084809ee1bab18c3a5f6adcf8c0390945f1491ba",
    "e729a1d2be336ee1e424e9d5ca66a8d7cb8b12e4643d2839de3757b723693c68",
    "536c351ae15e5f5e3dc37bcc5dea8ab641e70fc0431a088a1d684aef2ebf3e5b",
}
TEXT_RULES = {
    "absolute_windows_path": re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:[\\/][^\r\n\"']+"),
    "unc_path": re.compile(r"\\\\[A-Za-z0-9._-]+[\\/][^\r\n\"']+"),
    "absolute_home_path": re.compile(r"(?i)/(?:home|users)/[^\s\"']+"),
    "email_address": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "ip_address": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    "private_key": re.compile(r"-{5}BEGIN(?: [A-Z0-9]+)* PRIVATE KEY-{5}"),
    "secret_assignment": re.compile(
        r"(?i)\b(?:api[_-]?(?:key|token)|access[_-]?token|secret|password)"
        r"\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{12,}"
    ),
}


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    rule: str

    def __str__(self) -> str:
        return f"{self.path}: {self.rule}"


def _safe_relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _audit_text(text: str, display_path: str) -> list[Finding]:
    findings = [Finding(display_path, name) for name, pattern in TEXT_RULES.items() if pattern.search(text)]
    tokens = re.findall(r"[a-z0-9_-]+", text.casefold())
    if any(sha256(token.encode("utf-8")).hexdigest() in SENSITIVE_TOKEN_HASHES for token in tokens):
        findings.append(Finding(display_path, "internal_or_experimental_identifier"))
    return findings


def _audit_png_bytes(data: bytes, display_path: str) -> list[Finding]:
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            if image.info:
                return [Finding(display_path, "png_metadata")]
    except Exception:
        return [Finding(display_path, "invalid_png")]
    return []


def _path_findings(relative: str) -> list[Finding]:
    pure = PurePosixPath(relative)
    findings: list[Finding] = []
    if pure.is_absolute() or ".." in pure.parts:
        findings.append(Finding(relative, "unsafe_path"))
    if any(part.casefold() in (PROHIBITED_PARTS | GENERATED_PARTS) for part in pure.parts):
        findings.append(Finding(relative, "prohibited_path"))
    name = pure.name
    suffix = Path(name).suffix.casefold()
    if name not in ALLOWED_SPECIAL_FILES and suffix not in ALLOWED_SUFFIXES:
        findings.append(Finding(relative, "unexpected_file_type"))
    return findings


def audit_tree(
    root: Path | str,
    *,
    ignore_repository_metadata: bool = False,
    ignore_dirs: frozenset[str] = frozenset(),
    ignore_paths: frozenset[str] = frozenset(),
) -> list[Finding]:
    base = Path(root).resolve()
    if not base.is_dir():
        return [Finding(".", "missing_public_root")]
    findings: list[Finding] = []
    for path in sorted(base.rglob("*")):
        relative = _safe_relative(path, base)
        if ignore_repository_metadata and any(
            part.casefold() in REPOSITORY_METADATA_PARTS
            for part in PurePosixPath(relative).parts
        ):
            continue
        if any(part.casefold() in GENERATED_PARTS for part in PurePosixPath(relative).parts):
            continue
        if ignore_dirs and any(
            part.casefold() in ignore_dirs for part in PurePosixPath(relative).parts
        ):
            continue
        if ignore_paths and relative in ignore_paths:
            continue
        if path.is_symlink():
            findings.append(Finding(relative, "symlink"))
            continue
        if path.is_dir():
            if path.name.casefold() in PROHIBITED_PARTS:
                findings.append(Finding(relative, "prohibited_path"))
            continue
        findings.extend(_path_findings(relative))
        suffix = path.suffix.casefold()
        if suffix in TEXT_SUFFIXES or path.name in ALLOWED_SPECIAL_FILES:
            try:
                findings.extend(_audit_text(path.read_text(encoding="utf-8"), relative))
            except UnicodeDecodeError:
                findings.append(Finding(relative, "invalid_utf8"))
        elif suffix == ".png":
            findings.extend(_audit_png_bytes(path.read_bytes(), relative))
    return sorted(set(findings))


def audit_archive(path: Path | str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = info.filename
                pure = PurePosixPath(name)
                if info.is_dir():
                    continue
                unix_mode = info.external_attr >> 16
                if info.create_system == 3 and stat.S_IFMT(unix_mode) == stat.S_IFLNK:
                    findings.append(Finding(name, "symlink_archive_member"))
                    continue
                if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                    findings.append(Finding(name, "unsafe_archive_member"))
                    continue
                findings.extend(_path_findings(name))
                data = archive.read(info)
                suffix = Path(name).suffix.casefold()
                if suffix in TEXT_SUFFIXES or Path(name).name in ALLOWED_SPECIAL_FILES:
                    try:
                        findings.extend(_audit_text(data.decode("utf-8"), name))
                    except UnicodeDecodeError:
                        findings.append(Finding(name, "invalid_utf8"))
                elif suffix == ".png":
                    findings.extend(_audit_png_bytes(data, name))
    except (OSError, zipfile.BadZipFile):
        findings.append(Finding(Path(path).name, "invalid_archive"))
    return sorted(set(findings))


def build_public_archive(
    root: Path | str,
    output: Path | str,
    *,
    ignore_dirs: frozenset[str] = frozenset(),
    ignore_paths: frozenset[str] = frozenset(),
) -> Path:
    base = Path(root).resolve()
    destination = Path(output).resolve()
    if destination == base or base in destination.parents:
        raise ValueError("Archive output must be outside the public tree")
    findings = audit_tree(
        base, ignore_repository_metadata=True, ignore_dirs=ignore_dirs, ignore_paths=ignore_paths
    )
    if findings:
        raise ValueError(f"Public tree audit failed with {len(findings)} finding(s)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        files = (
            item
            for item in base.rglob("*")
            if item.is_file()
            and not any(
                part.casefold() in (GENERATED_PARTS | REPOSITORY_METADATA_PARTS | ignore_dirs)
                for part in PurePosixPath(_safe_relative(item, base)).parts
            )
            and _safe_relative(item, base) not in ignore_paths
        )
        for path in sorted(files):
            relative = _safe_relative(path, base)
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    archive_findings = audit_archive(destination)
    if archive_findings:
        destination.unlink(missing_ok=True)
        raise ValueError(f"Archive audit failed with {len(archive_findings)} finding(s)")
    return destination

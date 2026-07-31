import zipfile

import pytest
from PIL import Image, PngImagePlugin

from retina_vessel_density.release import audit_archive, audit_tree, build_public_archive


@pytest.mark.parametrize(
    ("payload", "rule"),
    [
        ("Z:" + chr(92) + "private" + chr(92) + "file", "absolute_windows_path"),
        (chr(92) * 2 + "server" + chr(92) + "share", "unc_path"),
        ("person" + "@example.org", "email_address"),
        ("192" + ".0.2.25", "ip_address"),
        ("-----BEGIN " + "PRIVATE KEY-----", "private_key"),
        ("api_" + "token = abcdefghijklmnopqrstuvwxyz", "secret_assignment"),
    ],
)
def test_audit_rejects_sensitive_text_without_echoing_it(tmp_path, payload, rule):
    (tmp_path / "README.md").write_text(payload, encoding="utf-8")

    findings = audit_tree(tmp_path)

    assert rule in {finding.rule for finding in findings}
    assert all(payload not in str(finding) for finding in findings)


def test_audit_rejects_png_metadata(tmp_path):
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "not public")
    Image.new("RGB", (2, 2)).save(tmp_path / "example.png", pnginfo=metadata)

    assert "png_metadata" in {finding.rule for finding in audit_tree(tmp_path)}


def test_audit_rejects_repository_and_cache_directories(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("local", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "module.pyc").write_bytes(b"cache")

    rules = {finding.rule for finding in audit_tree(tmp_path)}

    assert "prohibited_path" in rules


def test_audit_can_ignore_repository_metadata_for_checked_out_source(tmp_path):
    (tmp_path / "README.md").write_text("Generic image-analysis example.\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("local", encoding="utf-8")

    assert audit_tree(tmp_path, ignore_repository_metadata=True) == []


def test_archive_rejects_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../outside.txt", "safe words")

    assert "unsafe_archive_member" in {finding.rule for finding in audit_archive(archive)}


def test_archive_rejects_symbolic_link_members(tmp_path):
    archive = tmp_path / "link.zip"
    info = zipfile.ZipInfo("link.txt")
    info.create_system = 3
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(info, "target")

    assert "symlink_archive_member" in {finding.rule for finding in audit_archive(archive)}


def test_clean_tree_builds_deterministic_audited_archive(tmp_path):
    root = tmp_path / "public"
    root.mkdir()
    (root / "README.md").write_text("Generic image-analysis example.\n", encoding="utf-8")
    output_one = tmp_path / "one.zip"
    output_two = tmp_path / "two.zip"

    build_public_archive(root, output_one)
    build_public_archive(root, output_two)

    assert output_one.read_bytes() == output_two.read_bytes()
    assert audit_archive(output_one) == []
    with zipfile.ZipFile(output_one) as handle:
        assert handle.namelist() == ["README.md"]


def test_archive_builder_excludes_repository_metadata(tmp_path):
    root = tmp_path / "public"
    root.mkdir()
    (root / "README.md").write_text("Generic image-analysis example.\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("local", encoding="utf-8")
    output = tmp_path / "public.zip"

    build_public_archive(root, output)

    assert audit_archive(output) == []
    with zipfile.ZipFile(output) as handle:
        assert handle.namelist() == ["README.md"]

from pathlib import Path
import subprocess

from scripts.check_public_release import scan_release_artifacts, scan_repository


ROOT = Path(__file__).resolve().parents[1]


def _tracked_repo(root: Path, files: dict[str, bytes | str]) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    return root


def test_scanner_reports_each_public_release_boundary(tmp_path):
    root = _tracked_repo(tmp_path, {
        "experimental/sample.tif": b"II*\x00private-image",
        "notes/windows.txt": "input = C:\\Users\\alice\\retina.tif\n",
        "notes/linux.txt": "input = /data/alice/retina.tif\n",
        "secrets.txt": "aws_access_key_id = AKIAABCDEFGHIJKLMNOP\n",
        "drug-treated-retina.csv": "value\n1\n",
        "IB4_manual_project/results/output.json": "{}\n",
    })
    findings = scan_repository(root)
    paths = {finding.path for finding in findings}
    reasons = "\n".join(finding.reason for finding in findings)
    assert "experimental/sample.tif" in paths and "experimental binary" in reasons
    assert "notes/windows.txt" in paths and "Windows absolute path" in reasons
    assert "notes/linux.txt" in paths and "literal HPC user path" in reasons
    assert "secrets.txt" in paths and "credential" in reasons
    assert "drug-treated-retina.csv" in paths and "treatment/sample token" in reasons
    assert "IB4_manual_project/results/output.json" in paths and "project output" in reasons


def test_neutral_synthetic_repository_is_clean(tmp_path):
    root = _tracked_repo(tmp_path, {
        "examples/synthetic_retina/README.md": "neutral deterministic fixture\n",
        "examples/synthetic_retina/invariants.json": '{"retina_id":"retina_orbit"}\n',
    })
    assert scan_repository(root) == []


def test_current_tracked_repository_is_clean():
    assert scan_repository(ROOT) == []


def test_release_artifact_content_is_scanned(tmp_path):
    import zipfile

    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "ib4mask-0.3.0.dev0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as stream:
        stream.writestr("ib4mask/private.txt", "api_key = secret-value\n")
        stream.writestr("ib4mask/sample.tif", b"II*\x00")
    findings = scan_release_artifacts(tmp_path)
    reasons = "\n".join(finding.reason for finding in findings)
    assert "credential" in reasons
    assert "experimental binary" in reasons

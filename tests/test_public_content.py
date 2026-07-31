from pathlib import Path

from retina_vessel_density.release import audit_tree


ROOT = Path(__file__).parents[1]


def test_required_public_documents_exist():
    assert (ROOT / "README.md").is_file()
    assert (ROOT / "LICENSE").is_file()


def test_entire_public_tree_passes_release_audit():
    assert audit_tree(ROOT, ignore_repository_metadata=True) == []


def test_readme_defines_safe_upload_boundary_and_scientific_limits():
    text = (ROOT / "README.md").read_text(encoding="utf-8").casefold()
    assert "upload only" in text
    assert "documentation-only" in text
    assert "denominator" in text
    assert "does not make network connections" in text

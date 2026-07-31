from pathlib import Path

from retina_vessel_density.release import audit_tree


ROOT = Path(__file__).parents[1]

# ib4mask is a vendored, self-contained subproject with its own release
# boundary scanner (ib4mask/scripts/check_public_release.py) and its own
# licensing/citation metadata; it is intentionally excluded from this
# package's audit rather than duplicated here.
VENDORED_SUBPROJECTS = frozenset({"ib4mask"})

# GitHub Actions only triggers workflows placed under the repo-root
# .github/workflows/ directory, so ib4mask's CI config lives there (prefixed
# ib4mask-*) instead of inside ib4mask/. Treat those two files as part of the
# vendored subproject for audit purposes.
VENDORED_PATHS = frozenset(
    {
        ".github/workflows/ib4mask-test.yml",
        ".github/workflows/ib4mask-release-check.yml",
    }
)


def test_required_public_documents_exist():
    assert (ROOT / "README.md").is_file()
    assert (ROOT / "LICENSE").is_file()


def test_entire_public_tree_passes_release_audit():
    assert (
        audit_tree(
            ROOT,
            ignore_repository_metadata=True,
            ignore_dirs=VENDORED_SUBPROJECTS,
            ignore_paths=VENDORED_PATHS,
        )
        == []
    )


def test_readme_defines_safe_upload_boundary_and_scientific_limits():
    text = (ROOT / "README.md").read_text(encoding="utf-8").casefold()
    assert "upload only" in text
    assert "does not make network connections" in text


def test_cli_tool_doc_defines_scientific_limits():
    text = (ROOT / "docs" / "cli_tool.md").read_text(encoding="utf-8").casefold()
    assert "documentation-only" in text
    assert "denominator" in text

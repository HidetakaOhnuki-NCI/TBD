from pathlib import Path
import re

from ib4mask.cli import build_manual_parser


ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "docs" / "en"
ENGLISH_GUIDES = (
    "00_overview.md",
    "01_installation_from_github.md",
    "02_synthetic_data_smoke_test.md",
    "03_files_to_transfer_to_biowulf.md",
    "04_submit_slurm_jobs.md",
    "05_monitor_progress_and_rerun_failed_jobs.md",
    "06_return_results_to_windows.md",
    "07_review_nucleus_candidates_in_browser.md",
    "08_foxo1_quantification.md",
    "09_methods_and_citation.md",
    "10_troubleshooting.md",
    "11_foxo1_rolling_ball_gmm_quantification.md",
    "13_windows_portable.md",
)
REQUIRED = [
    ROOT / "README.md",
    *(EN / name for name in ENGLISH_GUIDES),
]


def _contains_japanese_script(text: str) -> bool:
    return any(
        0x3040 <= ord(character) <= 0x30FF or 0x4E00 <= ord(character) <= 0x9FFF
        for character in text
    )


def test_all_required_documentation_exists():
    assert not [str(path.relative_to(ROOT)) for path in REQUIRED if not path.is_file()]


def test_public_documentation_excludes_internal_working_context():
    repository_root = ROOT.parent
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in repository_root.rglob("*.md")
        if ".git" not in path.parts
    ).casefold()
    for phrase in (
        "codex",
        "corrected by the user",
        "explicitly approved history rewrite",
        "separately authorized publication",
        "the user should inspect",
        "original development environment",
        "76.8 gb",
        "for foxo1 quantification in retina with without cc-90009",
    ):
        assert phrase not in text
    assert not re.search(r"\batomic(?:ally)?\b", text)


def test_english_documentation_is_linked_and_contains_no_japanese_text():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ENGLISH_GUIDES:
        assert f"docs/en/{name}" in readme
        text = (EN / name).read_text(encoding="utf-8")
        assert not _contains_japanese_script(text)


def test_documentation_has_no_japanese_translation_links_or_files():
    repository_root = ROOT.parent
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    toolkit_guide = (repository_root / "docs" / "portable_app.md").read_text(encoding="utf-8")
    assert "Japanese translation" not in readme
    assert "README_ja" not in readme
    assert "README_ja" not in toolkit_guide
    assert "docs/ja" not in toolkit_guide
    assert not (ROOT / "README_ja.md").exists()
    assert not (ROOT / "docs" / "ja").exists()


def test_documented_cli_commands_are_real():
    parser = build_manual_parser()
    assert not re.search(r"\batomic(?:ally)?\b", parser.format_help(), flags=re.IGNORECASE)
    commands = next(action for action in parser._actions if action.dest == "command").choices
    documented = set()
    for path in REQUIRED:
        if path.is_file():
            documented.update(re.findall(r"ib4-mask\s+([a-z][a-z0-9-]+)", path.read_text(encoding="utf-8")))
    assert documented
    assert documented <= set(commands)


def test_english_transfer_guide_is_complete_and_private_path_free():
    text = (EN / "03_files_to_transfer_to_biowulf.md").read_text(encoding="utf-8")
    for term in (
        "Required files", "Files not to transfer", "ch00", "ch01", "ch02", "metadata", "annotations",
        "IB4", "GMM", "Globus", "checksum", "final/endothelial_nuclei",
        "Overlay", "preview", "histogram", ".work", "logs",
    ):
        assert term in text
    assert "${PROJECT_ROOT}" in text and "$ProjectRoot" in text
    assert not re.search(r"[A-Za-z]:\\", text)
    assert not re.search(r"/data/[A-Za-z0-9._-]+", text)


def test_slurm_guides_document_safe_monitoring_and_resume():
    text = "\n".join((EN / name).read_text(encoding="utf-8") for name in (
        "04_submit_slurm_jobs.md", "05_monitor_progress_and_rerun_failed_jobs.md"
    ))
    for term in ("afterany", "squeue", "120", "OOM", "walltime", "index"):
        assert term in text


def test_english_rolling_ball_documentation_has_required_scientific_contract():
    text = (EN / "11_foxo1_rolling_ball_gmm_quantification.md").read_text(encoding="utf-8")
    for term in (
        "100 µm", "Sternberg", "scikit-image", "cuCIM", "GaussianMixture",
        "middle", "strong", "FOXO1-positive area", "total intensity", "maximum-intensity projection",
        "CPU", "RAM", "GPU", "fallback", "foxo1_rolling_ball_gmm_quantification",
    ):
        assert term in text

    for citation in (
        "10.1109/MC.1983.1654163",
        "10.7717/peerj.453",
        "https://jmlr.org/papers/v12/pedregosa11a.html",
        "10.1038/s41592-019-0686-2",
        "10.1038/s41586-020-2649-2",
    ):
        assert citation in text

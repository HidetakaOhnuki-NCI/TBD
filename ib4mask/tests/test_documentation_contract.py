from pathlib import Path
import re

from ib4mask.cli import build_manual_parser


ROOT = Path(__file__).resolve().parents[1]
JA = ROOT / "docs" / "ja"
REQUIRED = [
    ROOT / "README.md",
    ROOT / "README_ja.md",
    ROOT / "docs" / "methods_template.md",
    *(JA / name for name in (
        "00_概要.md",
        "01_GitHubからのインストール.md",
        "02_合成データでの動作確認.md",
        "03_Biowulfへ移動するファイル.md",
        "04_Slurmジョブ投入.md",
        "05_進捗確認と失敗ジョブ再実行.md",
        "06_結果をWindowsへ戻す.md",
        "07_Browserで核候補を確認.md",
        "08_FOXO1定量.md",
        "09_論文Methodsと引用方法.md",
        "10_トラブルシューティング.md",
        "11_FOXO1_RollingBall_GMM定量.md",
    )),
]


def test_all_required_documentation_exists():
    assert not [str(path.relative_to(ROOT)) for path in REQUIRED if not path.is_file()]


def test_documented_cli_commands_are_real():
    parser = build_manual_parser()
    commands = next(action for action in parser._actions if action.dest == "command").choices
    documented = set()
    for path in REQUIRED:
        if path.is_file():
            documented.update(re.findall(r"ib4-mask\s+([a-z][a-z0-9-]+)", path.read_text(encoding="utf-8")))
    assert documented
    assert documented <= set(commands)


def test_japanese_transfer_guide_is_complete_and_private_path_free():
    text = (JA / "03_Biowulfへ移動するファイル.md").read_text(encoding="utf-8")
    for term in (
        "必要", "移動しない", "ch00", "ch01", "ch02", "metadata", "annotations",
        "IB4", "GMM", "Globus", "checksum", "final/endothelial_nuclei",
        "overlay", "preview", "histogram", ".work", "logs",
    ):
        assert term in text
    assert "${PROJECT_ROOT}" in text and "$ProjectRoot" in text
    assert not re.search(r"[A-Za-z]:\\", text)
    assert not re.search(r"/data/[A-Za-z0-9._-]+", text)


def test_methods_records_reproducibility_and_identity_limitations():
    text = (ROOT / "docs" / "methods_template.md").read_text(encoding="utf-8").lower()
    for term in (
        "three-component", "middle and right", "topology-aware", "tiled watershed",
        "adjacent z", "foxo1-independent", "software version", "configuration hash",
        "container hash", "human review", "ml", "endothelial identity",
    ):
        assert term in text


def test_slurm_guides_document_safe_monitoring_and_resume():
    text = "\n".join((JA / name).read_text(encoding="utf-8") for name in (
        "04_Slurmジョブ投入.md", "05_進捗確認と失敗ジョブ再実行.md"
    ))
    for term in ("afterany", "squeue", "120", "OOM", "walltime", "index"):
        assert term in text


def test_japanese_rolling_ball_documentation_has_required_scientific_contract():
    text = (JA / "11_FOXO1_RollingBall_GMM定量.md").read_text(encoding="utf-8")
    for term in (
        "100 µm", "Sternberg", "scikit-image", "cuCIM", "GaussianMixture",
        "middle", "strong", "FOXO1陽性面積", "合計輝度", "最大値投影",
        "CPU", "RAM", "GPU", "fallback", "foxo1_rolling_ball_gmm_quantification",
    ):
        assert term in text

    for citation in (
        "10.1109/MC.1983.1654163",
        "10.7717/peerj.453",
        "10.5555/1953048.2078195",
        "10.1038/s41592-019-0686-2",
        "10.1038/s41586-020-2649-2",
    ):
        assert citation in text

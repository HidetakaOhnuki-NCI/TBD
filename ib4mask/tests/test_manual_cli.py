import pytest

from ib4mask.cli import build_manual_parser, main


def test_manual_cli_supports_annotation_and_analysis_commands():
    parser = build_manual_parser()
    annotate = parser.parse_args(["annotate", "input", "--project", "project", "--no-browser"])
    analyze = parser.parse_args(["analyze", "project", "--workers", "3", "--overwrite"])
    assert annotate.command == "annotate"
    assert annotate.no_browser is True
    assert analyze.command == "analyze"
    assert analyze.workers == 3
    assert analyze.overwrite is True


def test_old_automatic_pipeline_requires_explicit_legacy_auto_command():
    with pytest.raises(SystemExit):
        main(["some-input-directory"])

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ib4mask import cli


class _FakeServer:
    server_address = ("127.0.0.1", 8765)

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        return None


def test_annotate_browser_has_no_nucleus_preparation_callback(monkeypatch, tmp_path):
    input_dir = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    metadata_dir = input_dir / "MetaData"
    input_dir.mkdir()
    metadata_dir.mkdir()
    project = type("Project", (), {"input_dir": str(input_dir), "project_dir": str(project_dir)})()
    monkeypatch.setattr(cli, "create_or_load_project", lambda source, destination: project)

    def fake_create_server(actual_project, **kwargs):
        assert actual_project is project
        assert "nucleus_prepare_callback" not in kwargs
        return _FakeServer()

    monkeypatch.setattr(cli, "create_server", fake_create_server)

    assert cli._run_manual(["annotate", str(input_dir), "--project", str(project_dir), "--no-browser"]) == 0


def test_browser_analysis_callback_reports_partial_ib4_failure(monkeypatch, tmp_path):
    input_dir = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    input_dir.mkdir()
    project = type("Project", (), {"input_dir": str(input_dir), "project_dir": str(project_dir)})()
    captured = []
    monkeypatch.setattr(cli, "create_or_load_project", lambda source, destination: project)
    monkeypatch.setattr(
        cli,
        "run_per_retina_analysis",
        lambda *args, **kwargs: SimpleNamespace(successful_images=3, failed_images=1),
    )

    def fake_create_server(actual_project, **kwargs):
        with pytest.raises(RuntimeError, match="1 Retina image") as error:
            kwargs["analysis_callback"](lambda stage, completed, total, detail: None)
        captured.append(str(error.value))
        return _FakeServer()

    monkeypatch.setattr(cli, "create_server", fake_create_server)
    assert cli._run_manual(["annotate", str(input_dir), "--project", str(project_dir), "--no-browser"]) == 0
    assert captured == ["IB4 analysis failed for 1 Retina image(s)"]


def test_annotate_browser_wires_foxo1_union_callback(monkeypatch, tmp_path):
    input_dir = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    (input_dir / "MetaData").mkdir(parents=True)
    project = type("Project", (), {"input_dir": str(input_dir), "project_dir": str(project_dir)})()
    calls = []
    monkeypatch.setattr(cli, "create_or_load_project", lambda source, destination: project)
    monkeypatch.setattr(
        cli,
        "run_foxo1_rolling_ball_project",
        lambda actual_project, source, metadata, **kwargs: calls.append(
            (actual_project, source, metadata, kwargs["overwrite"], kwargs["progress_callback"])
        ),
    )

    def fake_create_server(actual_project, **kwargs):
        report = lambda stage, completed, total, detail: None
        kwargs["foxo1_union_callback"](report, True)
        return _FakeServer()

    monkeypatch.setattr(cli, "create_server", fake_create_server)
    assert cli._run_manual(["annotate", str(input_dir), "--project", str(project_dir), "--no-browser"]) == 0
    assert calls[0][:4] == (project, input_dir.resolve(), (input_dir / "MetaData").resolve(), True)

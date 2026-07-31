from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import pytest
import tifffile

from ib4mask.annotations import (
    AnnotationDocument,
    Stroke,
    annotation_paths,
    load_annotation,
    rasterize_annotation,
    save_annotation,
    validate_annotation,
)
from ib4mask.preview_cache import generate_preview
from ib4mask.project import create_or_load_project
from ib4mask.webapp import (
    _preview_path,
    analysis_allowed,
    create_server,
    project_payload,
    static_asset,
)


def _document() -> AnnotationDocument:
    return AnnotationDocument(
        image_id="abc",
        image_width=100,
        image_height=80,
        input_size=123,
        input_mtime_ns=456,
        strokes=[
            Stroke(layer="retina", mode="paint", width=20, points=[[10, 40], [90, 40]]),
            Stroke(layer="exclude", mode="paint", width=10, points=[[50, 10], [50, 70]]),
        ],
        complete=True,
    )


def _wait_annotation_job(base: str, image_id: str) -> dict:
    for _ in range(200):
        with urlopen(base + f"/api/annotation-status/{image_id}", timeout=5) as response:
            status = json.load(response)
        if status["state"] in {"complete", "failed"}:
            return status
        time.sleep(0.01)
    raise AssertionError("annotation job did not finish")


def test_annotation_json_roundtrip_is_versioned_and_atomic(tmp_path):
    path = tmp_path / "annotation.json"
    save_annotation(path, _document())
    loaded = load_annotation(path)
    assert loaded == _document()
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 2


def test_invalid_stroke_outside_image_is_rejected():
    doc = _document()
    doc.strokes[0].points.append([101, 40])
    with pytest.raises(ValueError, match="outside image"):
        validate_annotation(doc)


def test_rasterized_masks_use_source_coordinates_and_exclusion_wins(tmp_path):
    paths = rasterize_annotation(_document(), tmp_path, "sample_ch02.tif", tile_size=32)
    roi = tifffile.imread(paths.retina_roi)
    exclude = tifffile.imread(paths.manual_exclude)
    valid = tifffile.imread(paths.valid_roi)
    assert roi.shape == (80, 100)
    assert roi.dtype == np.uint8
    assert roi[40, 20] == 255
    assert exclude[40, 50] == 255
    assert valid[40, 50] == 0
    assert valid[40, 20] == 255


def test_rasterization_reports_stage_and_monotonic_progress(tmp_path):
    events = []
    rasterize_annotation(
        _document(),
        tmp_path,
        "sample_ch02.tif",
        tile_size=32,
        progress_callback=lambda stage, completed, total: events.append(
            (stage, completed, total)
        ),
    )
    assert {event[0] for event in events} == {
        "Rasterizing exclusion mask",
        "Rasterizing retina ROI mask",
        "Building valid ROI mask",
    }
    assert [event[1] for event in events] == sorted(event[1] for event in events)
    assert events[-1][1] == events[-1][2]


def test_eraser_affects_only_its_annotation_layer(tmp_path):
    doc = _document()
    doc.strokes.append(
        Stroke(layer="retina", mode="erase", width=8, points=[[50, 35], [50, 45]])
    )
    paths = rasterize_annotation(doc, tmp_path, "sample_ch02.tif", tile_size=32)
    roi = tifffile.imread(paths.retina_roi)
    exclude = tifffile.imread(paths.manual_exclude)
    assert roi[40, 50] == 0
    assert exclude[40, 50] == 255


def test_annotation_output_names_do_not_collide_with_old_outputs(tmp_path):
    paths = annotation_paths("sample_ch02.tif", tmp_path)
    assert paths.retina_roi.name == "sample_retina_roi_mask.tif"
    assert paths.manual_exclude.name == "sample_manual_exclude_mask.tif"
    assert paths.valid_roi.name == "sample_valid_roi_mask.tif"


def test_preview_preserves_aspect_and_records_source_mapping(tmp_path):
    source = tmp_path / "wide_ch02.tif"
    image = np.arange(200 * 400, dtype=np.uint16).reshape(200, 400)
    tifffile.imwrite(source, image)
    record = generate_preview(source, tmp_path / "preview.png", max_dimension=100)
    assert (record.preview_width, record.preview_height) == (100, 50)
    assert (record.source_width, record.source_height) == (400, 200)
    assert record.source_x_per_preview_pixel == pytest.approx(4.0)
    assert record.source_y_per_preview_pixel == pytest.approx(4.0)


def test_preview_preserves_rgb_overlay_channels(tmp_path):
    source = tmp_path / "sample_overlay.tif"
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    image[..., 0] = 17
    image[..., 1] = 83
    image[..., 2] = 241
    tifffile.imwrite(source, image, photometric="rgb")

    record = generate_preview(source, tmp_path / "preview.png", max_dimension=64)

    preview = np.asarray(Image.open(record.path).convert("RGB"))
    assert preview.shape == (12, 16, 3)
    assert tuple(preview[0, 0]) == (17, 83, 241)


def _write_rgb_overlay(path: Path, shape=(8, 8), color=(11, 79, 233)) -> None:
    image = np.zeros((*shape, 3), dtype=np.uint8)
    image[...] = color
    tifffile.imwrite(path, image, photometric="rgb")


def test_annotation_preview_uses_exact_sibling_overlay(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", np.zeros((8, 8), np.uint16))
    _write_rgb_overlay(inputs / "sample_overlay.tif")
    project = create_or_load_project(inputs, tmp_path / "project")

    preview = np.asarray(Image.open(_preview_path(project, project.images[0].image_id)).convert("RGB"))

    assert tuple(preview[0, 0]) == (11, 79, 233)


def test_annotation_preview_requires_overlay(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", np.zeros((8, 8), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")

    with pytest.raises(ValueError, match=r"sample_overlay\.tif.*not found"):
        _preview_path(project, project.images[0].image_id)


@pytest.mark.parametrize(
    ("overlay", "message"),
    [
        (np.zeros((8, 8), np.uint8), "must be RGB or RGBA"),
        (np.zeros((7, 8, 3), np.uint8), "dimensions.*do not match"),
    ],
)
def test_annotation_preview_rejects_invalid_overlay(tmp_path, overlay, message):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", np.zeros((8, 8), np.uint16))
    tifffile.imwrite(inputs / "sample_overlay.tif", overlay)
    project = create_or_load_project(inputs, tmp_path / "project")

    with pytest.raises(ValueError, match=message):
        _preview_path(project, project.images[0].image_id)


def test_annotation_preview_regenerates_when_overlay_changes(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "sample_ch02.tif", np.zeros((8, 8), np.uint16))
    overlay_path = inputs / "sample_overlay.tif"
    _write_rgb_overlay(overlay_path, color=(1, 2, 3))
    project = create_or_load_project(inputs, tmp_path / "project")
    image_id = project.images[0].image_id
    preview_path = _preview_path(project, image_id)
    assert tuple(np.asarray(Image.open(preview_path).convert("RGB"))[0, 0]) == (1, 2, 3)

    _write_rgb_overlay(overlay_path, color=(201, 202, 203))
    stat = overlay_path.stat()
    overlay_path.touch()
    assert overlay_path.stat().st_mtime_ns >= stat.st_mtime_ns
    regenerated = _preview_path(project, image_id)

    assert tuple(np.asarray(Image.open(regenerated).convert("RGB"))[0, 0]) == (201, 202, 203)


def test_browser_assets_include_required_two_layer_controls():
    html = static_asset("index.html").decode("utf-8")
    javascript = static_asset("app.js").decode("utf-8")
    for control in ["exclude-tool", "retina-tool", "brush-width", "undo", "redo", "show-exclude", "show-retina", "clear-layer"]:
        assert f'id="{control}"' in html
    assert "sourceX" in javascript
    assert "annotation_complete" in javascript
    assert "layerCanvases" in javascript
    assert "ctx.globalCompositeOperation=s.mode" not in javascript
    assert 'id="completion-progress"' in html
    assert 'id="processing-stage"' in html
    assert "pollAnnotationCompletion" in javascript


def test_browser_reports_preview_load_error_details():
    javascript = static_asset("app.js").decode("utf-8")
    assert "state.image.onerror" in javascript
    assert "Preview error:" in javascript


def test_browser_assets_include_rgb_gain_controls():
    html = static_asset("index.html").decode("utf-8")
    for channel in ("red", "green", "blue"):
        assert (
            f'id="{channel}-gain" type="range" min="0" max="3" '
            'step="0.1" value="1"'
        ) in html
        assert f'id="{channel}-gain-value"' in html
    assert 'id="reset-rgb"' in html


def test_browser_applies_and_persists_preview_only_rgb_gains():
    javascript = static_asset("app.js").decode("utf-8")
    assert "previewSourceCanvas" in javascript
    assert "function applyRgbGains" in javascript
    assert "Math.min(255" in javascript
    assert "ib4-preview-rgb:" in javascript
    assert "localStorage.getItem" in javascript
    assert "localStorage.setItem" in javascript
    assert "requestAnimationFrame" in javascript
    assert "$('reset-rgb').onclick" in javascript
    assert javascript.index("applyRgbGains") < javascript.index("for (const layer of ['retina', 'exclude'])")


def test_browser_assets_include_visible_workflow_and_analysis_progress():
    html = static_asset("index.html").decode("utf-8")
    css = static_asset("style.css").decode("utf-8")
    javascript = static_asset("app.js").decode("utf-8")
    for control in [
        "workflow-nav",
        "step-select",
        "step-annotate",
        "step-analyze",
        "step-results",
        "analysis-action",
        "analysis-progress",
        "analysis-stage",
        "analysis-percent",
    ]:
        assert f'id="{control}"' in html
    assert "analysis-ready" in css
    assert "setAnalysisStatus" in javascript
    assert html.index('id="analyze"') > html.index('id="workflow-nav"')
    assert 'id="histogram-results"' in html
    assert 'id="histogram-gallery"' in html
    assert "project?.histograms" in javascript
    assert "Shared GMM" not in html + javascript


def test_browser_assets_include_foxo1_union_workflow_and_maximum_wording():
    html = static_asset("index.html").decode("utf-8")
    javascript = static_asset("app.js").decode("utf-8")
    for control in (
        "step-foxo1-union",
        "foxo1-union-run",
        "foxo1-union-progress",
        "foxo1-union-gallery",
        "foxo1-union-table",
    ):
        assert f'id="{control}"' in html
    assert "Generate 2D IB4 union and quantify FOXO1" in html
    assert "100 &micro;m rolling-ball per Z" in html
    assert "maximum-intensity projection" in html
    assert "per-Retina 3-component GMM" in html
    assert "/api/foxo1-union-status" in javascript
    assert "/api/foxo1-union-results" in javascript
    assert "foxo1_positive_integrated_intensity" in javascript
    assert "foxo1_positive_area_um2" in javascript
    assert "corrected_mean" not in javascript
    assert "nuclear FOXO1" not in html + javascript


def test_browser_assets_exclude_retired_nucleus_workflow():
    html = static_asset("index.html").decode("utf-8")
    javascript = static_asset("app.js").decode("utf-8")
    for control in [
        "step-prepare-nuclei",
        "step-review-nuclei",
        "nuclei-import-steps",
        "review-nuclei",
        "nuclei-action",
    ]:
        assert f'id="{control}"' not in html
    assert 'id="prepare-nuclei"' not in html
    assert "/api/nuclei-prepare" not in javascript
    assert "nuclei_status" not in javascript


def test_browser_visible_text_is_english_only():
    html = static_asset("index.html").decode("utf-8")
    javascript = static_asset("app.js").decode("utf-8")
    for expected in ["Exclusion", "Retina ROI", "Brush size", "Complete and next"]:
        assert expected in html
    assert "Save draft" not in html
    assert 'id="save"' not in html
    assert "save(false)" not in javascript
    assert "Draft saved" not in javascript
    assert "completeAnnotation" in javascript
    assert not any("\u3040" <= character <= "\u9fff" for character in html + javascript)


def test_incomplete_annotation_post_is_rejected_without_writing_draft(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((8, 8), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    item = project.images[0]
    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + f"/api/annotation/{item.image_id}", timeout=5) as response:
            payload = json.load(response)
        payload["strokes"] = [
            {"layer": "retina", "mode": "paint", "width": 2, "points": [[2, 2], [6, 6]]}
        ]
        request = Request(
            base + f"/api/annotation/{item.image_id}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)
        assert error.value.code == 400
        assert "only Complete and next can save annotations" in error.value.read().decode("utf-8")
        paths = annotation_paths(item.name, project_dir / "annotations")
        assert not paths.annotation_json.exists()
        assert item.annotation_status == "not_started"
    finally:
        server.shutdown()
        server.server_close()


def test_analysis_gate_requires_every_selected_image_complete(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    tifffile.imwrite(inputs / "b_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    assert not analysis_allowed(project)
    for item in project.images:
        item.annotation_status = "complete"
    assert analysis_allowed(project)
    payload = project_payload(project)
    assert payload["analysis_allowed"] is True
    assert payload["histograms"] == []
    histogram_dir = project_dir / "results" / "histograms"
    histogram_dir.mkdir(parents=True)
    (histogram_dir / "a_IB4_intensity_histogram.png").write_bytes(b"histogram")
    payload = project_payload(project)
    assert payload["histograms"] == [
        {
            "image_id": project.images[0].image_id,
            "name": "a_ch02.tif",
            "url": f"/histograms/{project.images[0].image_id}.png",
        }
    ]


def test_analysis_endpoint_runs_callback_in_background_and_reports_status(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    project.images[0].annotation_status = "complete"
    calls = []

    def analyze(report):
        calls.append("ran")
        report("Normalizing images", 1, 4, "Prepared 1 of 1 images")
        report("Fitting per-retina GMMs", 2, 4, "Fitting 3 components")
        report("Generating masks", 3, 4, "Generated 1 of 1 masks")

    server = create_server(project, port=0, analysis_callback=analyze)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(base + "/api/analyze", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            assert json.load(response)["started"] is True
        for _ in range(50):
            with urlopen(base + "/api/analysis-status", timeout=5) as response:
                status = json.load(response)
            if status["state"] == "complete":
                break
            time.sleep(0.01)
        assert calls == ["ran"]
        assert status["state"] == "complete"
        assert status["stage"] == "Analysis complete"
        assert status["progress"] == 100
        assert status["detail"] == "All per-retina GMM outputs are ready."
    finally:
        server.shutdown()
        server.server_close()


def _mark_ib4_results_ready(project) -> None:
    root = Path(project.project_dir)
    (root / "per_retina_GMM_summary.csv").write_text("input_name\n", encoding="utf-8")
    (root / "normalization_summary.csv").write_text("input_name\n", encoding="utf-8")
    (root / "results").mkdir(exist_ok=True)
    (root / "annotations").mkdir(exist_ok=True)
    for item in project.images:
        stem = item.name.removesuffix("_ch02.tif")
        tifffile.imwrite(root / "results" / f"{stem}_IB4_mask.tif", np.zeros((4, 4), np.uint8))
        tifffile.imwrite(root / "annotations" / f"{stem}_valid_roi_mask.tif", np.ones((4, 4), np.uint8) * 255)


def test_project_payload_reports_validated_nucleus_readiness(monkeypatch, tmp_path):
    from ib4mask import webapp
    from ib4mask.nucleus_readiness import NucleusReadiness

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")

    monkeypatch.setattr(
        webapp,
        "inspect_project_nucleus_bundle",
        lambda _path: NucleusReadiness("not_found", "No bundle", None, ()),
    )
    payload = project_payload(project)
    assert payload["nuclei_status"] == "not_found"
    assert payload["nuclei_status_detail"] == "No bundle"
    assert payload["nuclei_candidates_ready"] is False

    monkeypatch.setattr(
        webapp,
        "inspect_project_nucleus_bundle",
        lambda _path: NucleusReadiness("ready", "Ready", "hash", ()),
    )
    payload = project_payload(project)
    assert payload["nuclei_status"] == "ready"
    assert payload["nuclei_candidates_ready"] is True


def test_browser_nucleus_preparation_endpoint_is_not_found(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(base + "/api/nuclei-prepare", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_successful_browser_analysis_does_not_start_nucleus_preparation(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    project.images[0].annotation_status = "complete"
    calls = []

    def analyze(report):
        calls.append("analysis")
        _mark_ib4_results_ready(project)

    server = create_server(project, port=0, analysis_callback=analyze)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(base + "/api/analyze", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
        urlopen(request, timeout=5).close()
        for _ in range(100):
            with urlopen(base + "/api/analysis-status", timeout=5) as response:
                status = json.load(response)
            if status["state"] in {"complete", "failed"}:
                break
            time.sleep(0.01)
        assert calls == ["analysis"]
        assert status["state"] == "complete"
    finally:
        server.shutdown()
        server.server_close()


def test_project_payload_reports_foxo1_union_readiness(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    payload = project_payload(project)
    assert payload["foxo1_union_ready"] is False
    assert payload["foxo1_union_status"] == "not_started"
    assert payload["foxo1_union_output_dir"].endswith("foxo1_rolling_ball_gmm_quantification")


def test_browser_serves_per_retina_foxo1_gmm_histogram(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    root = Path(project.project_dir) / "foxo1_rolling_ball_gmm_quantification"
    retina = root / "retinas" / "R1"
    retina.mkdir(parents=True)
    (root / "retina_summary.csv").write_text("retina_id,total_seconds\nR1,12.5\n", encoding="utf-8-sig")
    expected = b"\x89PNG\r\n\x1a\nfixture"
    (retina / "R1_FOXO1_GMM_histogram.png").write_bytes(expected)

    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/api/foxo1-union-results", timeout=5) as response:
            payload = json.load(response)
        assert payload["rows"][0]["histogram_url"] == "/foxo1-union/histogram/R1.png"
        with urlopen(base + payload["rows"][0]["histogram_url"], timeout=5) as response:
            assert response.headers.get_content_type() == "image/png"
            assert response.read() == expected
    finally:
        server.shutdown()
        server.server_close()


def test_foxo1_union_endpoint_runs_callback_in_background(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    _mark_ib4_results_ready(project)
    calls = []

    def quantify(report, overwrite):
        calls.append(overwrite)
        report("2D IB4 union and FOXO1 quantification", 1, 1, "a")

    server = create_server(project, port=0, foxo1_union_callback=quantify)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(
            base + "/api/foxo1-union",
            data=json.dumps({"overwrite": False}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 202
        for _ in range(100):
            with urlopen(base + "/api/foxo1-union-status", timeout=5) as response:
                status = json.load(response)
            if status["state"] in {"complete", "failed"}:
                break
            time.sleep(0.01)
        assert calls == [False]
        assert status["state"] == "complete"
        assert status["progress"] == 100
    finally:
        server.shutdown()
        server.server_close()


def test_foxo1_union_status_shows_live_stage_detail_and_visible_progress(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    _mark_ib4_results_ready(project)
    reported = threading.Event()
    release = threading.Event()

    def quantify(report, overwrite):
        report("Computing IB4 GMM probability tiles", 0, 100, "R1: z=0; probability tile 1/25")
        reported.set()
        release.wait(timeout=5)

    server = create_server(project, port=0, foxo1_union_callback=quantify)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(
            base + "/api/foxo1-union",
            data=b'{"overwrite":false}',
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5):
            pass
        assert reported.wait(timeout=5)
        with urlopen(base + "/api/foxo1-union-status", timeout=5) as response:
            status = json.load(response)
        assert status["state"] == "running"
        assert status["progress"] == 1
        assert status["stage"] == "Computing IB4 GMM probability tiles"
        assert status["detail"] == "R1: z=0; probability tile 1/25"
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_foxo1_union_endpoint_requires_completed_ib4_analysis(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((4, 4), np.uint16))
    project = create_or_load_project(inputs, tmp_path / "project")
    server = create_server(project, port=0, foxo1_union_callback=lambda report, overwrite: None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_address[1]}/api/foxo1-union",
            data=b'{"overwrite":false}',
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)
        assert error.value.code == 409
        assert "IB4 analysis" in error.value.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_annotation_http_roundtrip_preserves_nanosecond_identity_as_string(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((8, 8), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    item = project.images[0]
    assert item.mtime_ns > 2**53
    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + f"/api/annotation/{item.image_id}", timeout=5) as response:
            payload = json.load(response)
        assert payload["input_mtime_ns"] == str(item.mtime_ns)
        payload["strokes"] = [
            {"layer": "retina", "mode": "paint", "width": 2, "points": [[2, 2], [6, 6]]}
        ]
        payload["complete"] = True
        request = Request(
            base + f"/api/annotation/{item.image_id}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 202
        assert _wait_annotation_job(base, item.image_id)["state"] == "complete"
        assert project.images[0].annotation_status == "complete"

        # A page loaded by the previous version may still hold the timestamp as
        # a rounded JavaScript Number. It must remain saveable after restart.
        payload["input_mtime_ns"] = int(float(item.mtime_ns))
        request = Request(
            base + f"/api/annotation/{item.image_id}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 202
        assert _wait_annotation_job(base, item.image_id)["state"] == "complete"
    finally:
        server.shutdown()
        server.server_close()


def test_annotation_endpoint_clamps_pointer_capture_coordinates_to_image(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((20, 30), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    item = project.images[0]
    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + f"/api/annotation/{item.image_id}", timeout=5) as response:
            payload = json.load(response)
        payload["strokes"] = [
            {
                "layer": "retina",
                "mode": "paint",
                "width": 5,
                "points": [[10, -3.5], [35, 25]],
            }
        ]
        payload["complete"] = True
        request = Request(
            base + f"/api/annotation/{item.image_id}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 202
        assert _wait_annotation_job(base, item.image_id)["state"] == "complete"
        saved = load_annotation(
            annotation_paths(item.name, project_dir / "annotations").annotation_json
        )
        assert saved.strokes[0].points == [[10.0, 0.0], [30.0, 20.0]]
    finally:
        server.shutdown()
        server.server_close()


def test_complete_annotation_runs_as_background_job_with_progress(tmp_path):
    inputs = tmp_path / "inputs"
    project_dir = tmp_path / "project"
    inputs.mkdir()
    tifffile.imwrite(inputs / "a_ch02.tif", np.zeros((64, 64), np.uint16))
    project = create_or_load_project(inputs, project_dir)
    item = project.images[0]
    server = create_server(project, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + f"/api/annotation/{item.image_id}", timeout=5) as response:
            payload = json.load(response)
        payload["complete"] = True
        payload["strokes"] = [
            {"layer": "retina", "mode": "paint", "width": 40, "points": [[12, 32], [52, 32]]},
            {"layer": "exclude", "mode": "paint", "width": 5, "points": [[32, 20], [32, 44]]},
        ]
        request = Request(
            base + f"/api/annotation/{item.image_id}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            started = json.load(response)
            assert response.status == 202
        assert started["started"] is True

        statuses = []
        for _ in range(200):
            with urlopen(base + f"/api/annotation-status/{item.image_id}", timeout=5) as response:
                status = json.load(response)
            statuses.append(status)
            if status["state"] in {"complete", "failed"}:
                break
            time.sleep(0.01)
        assert status["state"] == "complete", status
        assert status["progress"] == 100
        assert project.images[0].annotation_status == "complete"
        assert any(entry["state"] == "running" for entry in statuses)
        paths = annotation_paths(item.name, project_dir / "annotations")
        assert paths.valid_roi.exists()
    finally:
        server.shutdown()
        server.server_close()

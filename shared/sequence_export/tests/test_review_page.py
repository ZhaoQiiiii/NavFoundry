import json

from shared.sequence_export import (
    REVIEW_TEMPLATE_PATH,
    render_review_page,
)


def test_shared_review_template_has_viewer_slot_without_renderer():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    for marker in ("original-3dgs-canvas", "scene3dgsViewer"):
        assert marker in text
    for forbidden in (
        "load-3dgs", "MAX_3DGS_POINTS", "parsePly", "OrbitControls",
        "cdn.jsdelivr.net", "3dgs.ply", "fetch(",
    ):
        assert forbidden not in text


def test_shared_review_template_has_review_controls_and_both_modes():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    for marker in (
        'data-decision="keep"', 'data-decision="reject"',
        "localStorage", "sceneMediaLoader", "sequence.fetch_base",
        'id="review-panel"', 'id="source-notes"',
    ):
        assert marker in text


def test_render_review_page_fills_title_text_data_and_script():
    template = (
        "<title>__TITLE__</title>"
        "<input placeholder=\"__SEARCH_PLACEHOLDER__\">"
        "<script id=\"page-text\" type=\"application/json\">__PAGE_TEXT__</script>"
        "<script id=\"review-data\" type=\"application/json\">__REVIEW_DATA__</script>"
        "__PIPELINE_SCRIPT__"
        "__TITLE__"
    )
    html = render_review_page(
        template,
        {"dataset_id": "ds", "sources": [{"name": "<x>"}]},
        title="Title <1>",
        text={"search_placeholder": "Search & find",
              "rgb_placeholder": "missing"},
        pipeline_script="<script>window.sceneMediaLoader={};</script>",
    )
    assert "<title>Title &lt;1&gt;</title>" in html
    assert 'placeholder="Search &amp; find"' in html
    assert "window.sceneMediaLoader={};" in html
    assert "__" not in html
    assert "\\u003cx\\u003e" in html


def test_render_review_page_keeps_json_valid_and_escaped():
    template = (
        "<script id=\"review-data\" type=\"application/json\">"
        "__REVIEW_DATA__</script>"
        "<script id=\"page-text\" type=\"application/json\">"
        "__PAGE_TEXT__</script>"
    )
    html = render_review_page(
        template,
        {"note": "</script><script>alert(1)</script>",
         "text": "a & b"},
        title="t", text={},
    )
    assert "</script><script>alert" not in html
    start = html.index(">", html.index("review-data")) + 1
    end = html.index("</script>", start)
    payload = json.loads(html[start:end])
    assert payload["note"] == "</script><script>alert(1)</script>"
    assert payload["text"] == "a & b"


def test_shared_review_template_renders_z_up_subject_basis_trajectory():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "upWorld = [0, 0, 1]" in text
    assert "upWorld = [0, -1, 0]" not in text
    assert "position[2]" in text
    assert "-position[1]" not in text
    assert "subjectBasis" in text
    assert "setView" in text


def test_render_sequence_clears_3dgs_view_when_no_sequence_is_selected():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    start = text.index("function renderSequence() {")
    end = text.index("function renderSequenceMedia", start)
    branch = text[start:end]
    assert "scene3dgsViewer.setView(null)" in branch


def test_shared_review_template_formats_fps_and_centers_trajectory_plot():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "function formatFps" in text
    assert "formatFps(media.fps)" in text
    assert "formatFps(meta.fps)" in text
    assert "Array.isArray(source.facts)" in text
    assert "function trajectoryPlotOrigin" in text
    assert "trajectoryView.plotOrigin" in text
    assert "function toPlotPoint" in text
    assert "gridCenter = [0, 0, gridZ]" in text
    assert "Math.min(boundsMin[0], 0)" not in text
    assert 'queueAxisLabel([0, 0, 0], "0"' not in text


def test_shared_review_template_reports_missing_3dgs_file():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'error.code === "missing_3dgs"' in text
    assert 'textValue("missing_3dgs", "未找到 3DGS 文件")' in text


def test_shared_review_template_has_caption_panel():
    text = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="caption-panel"' in text
    assert "__CAPTION_PLACEHOLDER__" in text
    assert "renderSequenceCaption" in text

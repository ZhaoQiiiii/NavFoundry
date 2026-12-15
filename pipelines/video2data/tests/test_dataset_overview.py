"""Dataset overview and per-video review page renderers."""

import json
import shutil
from pathlib import Path

import pytest

from video2data.tasks.conversion.dataset_export.dataset_overview import (
    build_video_overview,
    render_video_overview,
    render_video_review,
)
from video2data.web.backend.resources import asset_path, page_path

SHA_A = "a" * 64
SHA_B = "b" * 64


def overview_index():
    return {
        "schema_version": "zero-foundry/sequence-index-v2",
        "dataset_id": "dataset_" + "0" * 24,
        "counts": {"inputs": 3, "videos": 2, "sequences": 2, "frames": 7},
        "sources": [
            {"video_id": SHA_A, "sha256": SHA_A,
             "aliases": ["/data/a.mp4", "/data/a-copy.mp4"],
             "origin_name": "a.mp4", "split": "train",
             "source_path": "video_%s/source.json" % SHA_A,
             "review_path": "video_%s/review/index.html" % SHA_A,
             "reports": {"summary": "video_%s/reports/summary.json" % SHA_A,
                         "stages": []},
             "status": "succeeded", "reasons": [],
             "counts": {"sequences": 2, "frames": 7}},
            {"video_id": SHA_B, "sha256": SHA_B,
             "aliases": ["/data/<script>alert(1)</script>.mp4"],
             "origin_name": "<script>alert(1)</script>.mp4", "split": "train",
             "source_path": "video_%s/source.json" % SHA_B,
             "review_path": "video_%s/review/index.html" % SHA_B,
             "reports": {"summary": "video_%s/reports/summary.json" % SHA_B,
                         "stages": []},
             "status": "failed", "reasons": ["vipe_process_failed"],
             "counts": {"sequences": 0, "frames": 0}},
        ],
    }


def review_resources():
    return {
        "index_template": page_path("dataset_index.html"),
        "review_template": page_path("dataset_review.html"),
        "assets": {
            "dataset_index.js": asset_path("dataset_index.js"),
            "dataset_review.js": asset_path("dataset_review.js"),
            "dataset_review.css": asset_path("dataset_review.css"),
        },
    }


def test_build_video_overview_lists_all_declared_sources():
    overview = build_video_overview(overview_index(), "2026-12-14T12:00:00")
    assert overview["schema"] == "zero-foundry/sequence-dataset-overview-v1"
    assert overview["dataset_id"] == "dataset_" + "0" * 24
    assert overview["generated_at"] == "2026-12-14T12:00:00"
    assert overview["frozen"] is True
    assert overview["counts"] == {"inputs": 3, "videos": 2,
                                  "sequences": 2, "frames": 7}
    sources = {row["video_id"]: row for row in overview["sources"]}
    assert set(sources) == {SHA_A, SHA_B}
    assert sources[SHA_A]["name"] == "a.mp4"
    assert sources[SHA_A]["status"] == "succeeded"
    assert sources[SHA_A]["sequences"] == 2
    assert sources[SHA_A]["frames"] == 7
    assert sources[SHA_B]["status"] == "failed"
    assert sources[SHA_B]["reasons"] == ["vipe_process_failed"]
    assert sources[SHA_B]["review_path"] == (
        "video_%s/review/index.html" % SHA_B)


def test_overview_html_escapes_names_and_links_only_declared_sources():
    overview = build_video_overview(overview_index(), "now")
    template = review_resources()["index_template"].read_text(encoding="utf-8")
    rendered = render_video_overview(overview, template)
    assert "__OVERVIEW__" not in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert "\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in rendered
    assert "dataset_index.js" in rendered
    assert "assets/dataset_review.css" in rendered
    assert "video_%s/review/index.html" % SHA_A in rendered
    assert "video_%s/review/index.html" % SHA_B in rendered


def test_render_video_review_injects_api_prefix_and_relative_assets():
    template = review_resources()["review_template"].read_text(
        encoding="utf-8")
    rendered = render_video_review(SHA_A, template)
    assert ('data-api-prefix="/api/videos/video_%s"' % SHA_A) in rendered
    assert "../../assets/dataset_review.js" in rendered
    assert "../../assets/dataset_review.css" in rendered
    assert "sample-select" not in rendered
    assert "state-goal-panel" not in rendered
    with pytest.raises(ValueError):
        render_video_review("not-a-sha", template)


def test_review_resources_map_safe_asset_basenames():
    resources = review_resources()
    assert set(resources) == {"index_template", "review_template", "assets"}
    assert resources["index_template"].is_file()
    assert resources["review_template"].is_file()
    for name, path in resources["assets"].items():
        assert name == Path(name).name
        assert path.is_file()


def test_packaged_pages_reference_shared_assets(tmp_path):
    resources = review_resources()
    staging = tmp_path / "package"
    staging.mkdir()
    overview = build_video_overview(overview_index(), "now")
    (staging / "index.html").write_text(
        render_video_overview(
            overview, resources["index_template"].read_text(encoding="utf-8")),
        encoding="utf-8")
    (staging / "assets").mkdir()
    for name, path in resources["assets"].items():
        shutil.copyfile(path, staging / "assets" / name)
    index = overview_index()
    for source in index["sources"]:
        review = staging / ("video_%s" % source["video_id"]) / "review"
        review.mkdir(parents=True)
        (review / "index.html").write_text(
            render_video_review(
                source["video_id"],
                resources["review_template"].read_text(encoding="utf-8")),
            encoding="utf-8")

    assert (staging / "index.html").is_file()
    assert (staging / "assets" / "dataset_index.js").is_file()
    for source in index["sources"]:
        page = staging / source["review_path"]
        assert page.is_file()
        text = page.read_text(encoding="utf-8")
        assert "../../assets/dataset_review.js" in text
        assert ('data-api-prefix="/api/videos/video_%s"'
                % source["video_id"]) in text

"""Web pages and assets resolve from the repository, not the process cwd."""
import http.client
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from video2data.core.web.backend import resources


def test_page_and_asset_resolve_to_absolute_repository_paths():
    page = resources.page_path("manual.html")
    asset = resources.asset_path("dataset_review.js")
    assert page.is_absolute() and page.is_file()
    assert asset.is_absolute() and asset.is_file()
    assert (page.parent.name, page.parent.parent.name) == ("pages", "frontend")
    assert (asset.parent.name, asset.parent.parent.name) == ("assets", "frontend")


def test_resources_ignore_current_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "<" in resources.page_path("lineage.html").read_text(encoding="utf-8")
    assert resources.asset_path("dataset_review.css").read_text(encoding="utf-8")


def test_missing_page_and_asset_report_clear_error():
    with pytest.raises(FileNotFoundError, match="missing.html"):
        resources.page_path("missing.html")
    with pytest.raises(FileNotFoundError, match="missing.js"):
        resources.asset_path("missing.js")


@pytest.mark.parametrize("name", ["", ".", "..", "../manual.html", "/tmp/manual.html",
                                  "pages/manual.html", "sub/manual.html", "manual.html\x00"])
def test_page_rejects_names_outside_pages_directory(name):
    with pytest.raises(ValueError):
        resources.page_path(name)


@pytest.mark.parametrize("name", ["", ".", "..", "../manual.html", "/tmp/x.js",
                                  "assets/x.js", "sub/x.js", "x.js\x00"])
def test_asset_rejects_names_outside_assets_directory(name):
    with pytest.raises(ValueError):
        resources.asset_path(name)


def test_removed_pages_and_assets_are_absent():
    for name in ("index.html", "results.html", "overview.html",
                 "intermediates.html", "timing.html", "feedback_review.html"):
        with pytest.raises(FileNotFoundError):
            resources.page_path(name)
    for name in ("feedback_review.js", "feedback_book.js", "feedback_book.css"):
        with pytest.raises(FileNotFoundError):
            resources.asset_path(name)


def test_server_serves_current_pages_and_assets(tmp_path):
    from video2data.core.web.backend.server import handler
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(tmp_path, "run"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
        for route in ("/", "/manual", "/lineage"):
            conn.request("GET", route)
            response = conn.getresponse()
            body = response.read()
            assert response.status == 200, route
            assert response.getheader("Content-Type") == "text/html; charset=utf-8"
            assert b"<html" in body.lower()
        for route in ("/results", "/overview", "/timing", "/intermediates"):
            conn.request("GET", route)
            response = conn.getresponse()
            assert response.status == 404, route
            response.read()
        for asset, content_type in [
                ("/dataset_review.js", "text/javascript; charset=utf-8"),
                ("/dataset_review.css", "text/css; charset=utf-8"),
                ("/dataset_index.js", "text/javascript; charset=utf-8")]:
            conn.request("GET", asset)
            response = conn.getresponse()
            body = response.read()
            assert response.status == 200, asset
            assert response.getheader("Content-Type") == content_type
            assert body
        conn.request("GET", "/missing_asset.js")
        response = conn.getresponse()
        assert response.status == 404
        assert response.read()
    finally:
        server.shutdown()
        server.server_close()


def test_pages_do_not_link_removed_routes():
    for name in ("manual.html", "lineage.html", "dataset_index.html",
                 "dataset_review.html"):
        text = resources.page_path(name).read_text(encoding="utf-8")
        for removed in ("/results", "/overview", "/timing",
                        "/intermediates", "/api/catalog", "/api/trace",
                        "/api/review", "/api/publish"):
            assert removed not in text, (name, removed)


def test_retained_browser_scripts_target_current_run_viewer():
    tests = Path(__file__).resolve().parent
    manual = (tests / "manual_browser.cjs").read_text(encoding="utf-8")
    assert "/api/stages" in manual
    assert "#stage-quality" in manual
    assert "state.published" not in manual
    framework = (tests / "framework_browser.cjs").read_text(encoding="utf-8")
    assert "/api/stages" in framework
    assert "/api/lineage-view" in framework
    for removed in ("data.rows", "#timeline", "#traceResult", "/api/trace"):
        assert removed not in framework
    managed = (tests / "managed_review_browser.cjs").read_text(encoding="utf-8")
    assert "/api/videos/video_" in managed

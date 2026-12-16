"""Web pages resolve from the repository, not the process cwd."""
import http.client
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from video2data.core.web.backend.server import handler, page_path


def test_page_resolves_to_absolute_repository_path():
    page = page_path("manual.html")
    assert page.is_absolute() and page.is_file()
    assert (page.parent.name, page.parent.parent.name) == ("pages", "frontend")


def test_page_ignores_current_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "<" in page_path("lineage.html").read_text(encoding="utf-8")


def test_missing_page_reports_clear_error():
    with pytest.raises(FileNotFoundError, match="missing.html"):
        page_path("missing.html")


@pytest.mark.parametrize("name", ["", ".", "..", "../manual.html", "/tmp/manual.html",
                                  "pages/manual.html", "sub/manual.html", "manual.html\x00"])
def test_page_rejects_names_outside_pages_directory(name):
    with pytest.raises(ValueError):
        page_path(name)


def test_removed_pages_are_absent():
    for name in ("index.html", "results.html", "overview.html",
                 "intermediates.html", "timing.html", "feedback_review.html"):
        with pytest.raises(FileNotFoundError):
            page_path(name)


def test_server_serves_current_pages_and_not_removed_assets(tmp_path):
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
        for asset in ("/dataset_review.js", "/dataset_review.css",
                      "/dataset_index.js", "/missing_asset.js"):
            conn.request("GET", asset)
            response = conn.getresponse()
            assert response.status == 404, asset
            assert response.read()
    finally:
        server.shutdown()
        server.server_close()


def test_pages_do_not_link_removed_routes():
    for name in ("manual.html", "lineage.html"):
        text = page_path(name).read_text(encoding="utf-8")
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

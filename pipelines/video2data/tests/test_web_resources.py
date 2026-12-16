"""Web pages and assets resolve from the repository, not the process cwd."""
import http.client
import threading
from http.server import ThreadingHTTPServer

import pytest

from video2data.core.web.backend import resources


def test_page_and_asset_resolve_to_absolute_repository_paths():
    page = resources.page_path("index.html")
    asset = resources.asset_path("feedback_review.js")
    assert page.is_absolute() and page.is_file()
    assert asset.is_absolute() and asset.is_file()
    assert (page.parent.name, page.parent.parent.name) == ("pages", "frontend")
    assert (asset.parent.name, asset.parent.parent.name) == ("assets", "frontend")


def test_resources_ignore_current_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "<" in resources.page_path("index.html").read_text(encoding="utf-8")
    assert resources.asset_path("feedback_review.js").read_text(encoding="utf-8")


def test_missing_page_and_asset_report_clear_error():
    with pytest.raises(FileNotFoundError, match="missing.html"):
        resources.page_path("missing.html")
    with pytest.raises(FileNotFoundError, match="missing.js"):
        resources.asset_path("missing.js")


@pytest.mark.parametrize("name", ["", ".", "..", "../index.html", "/tmp/index.html",
                                  "pages/index.html", "sub/index.html", "index.html\x00"])
def test_page_rejects_names_outside_pages_directory(name):
    with pytest.raises(ValueError):
        resources.page_path(name)


@pytest.mark.parametrize("name", ["", ".", "..", "../index.html", "/tmp/x.js",
                                  "assets/x.js", "sub/x.js", "x.js\x00"])
def test_asset_rejects_names_outside_assets_directory(name):
    with pytest.raises(ValueError):
        resources.asset_path(name)


def test_results_page_has_no_removed_collection_ui():
    page = resources.page_path("results.html").read_text(encoding="utf-8")
    assert "/api/collections" not in page
    assets = resources.asset_path("feedback_review.js").parent
    for name in ("original_live_review.js", "prompt_human_models.js",
                 "terra_luna_compare.js"):
        assert not (assets / name).exists(), name


def test_feedback_book_assets_are_served_with_the_book_module():
    for name in ("feedback_book.js", "feedback_book.css"):
        assert resources.asset_path(name).is_file()


def test_server_serves_migrated_pages_and_assets(tmp_path):
    from video2data.core.web.backend.server import handler
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(tmp_path, "run"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
        for route in ("/manual", "/results"):
            conn.request("GET", route)
            response = conn.getresponse()
            body = response.read()
            assert response.status == 200, route
            assert response.getheader("Content-Type") == "text/html; charset=utf-8"
            assert b"<html" in body.lower()
        for asset, content_type in [("/feedback_review.js", "text/javascript; charset=utf-8"),
                                    ("/feedback_book.css", "text/css; charset=utf-8")]:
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

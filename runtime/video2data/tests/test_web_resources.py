"""Web pages and assets resolve from the repository, not the process cwd."""
import http.client
import threading
from http.server import ThreadingHTTPServer

import pytest

from video2data.web.backend import resources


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


def test_generated_page_exports_from_migrated_template(tmp_path):
    from video2data.web.backend.dense_review import publish
    root = tmp_path / "run"; root.mkdir()
    output = tmp_path / "out"; output.mkdir()
    (root / "index.json").write_text("{}")
    (root / "execution.json").write_text("{}")
    (output / "live_human_compare.json").write_text('{"rows": []}')
    publish(root, output, once=True)
    page = output / "dense_review.html"
    assert page.is_file()
    assert "live_execution.html" in page.read_text(encoding="utf-8")


def test_server_serves_migrated_pages_and_assets(tmp_path):
    from video2data.web.backend.server import handler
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

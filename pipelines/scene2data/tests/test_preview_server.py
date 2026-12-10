import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))

from preview_server import create_server  # noqa: E402


class PreviewServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "record.json").write_text(
            json.dumps({"status": "ok"}), encoding="utf-8")
        self.server = create_server(self.root, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def request(self, method, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read()
        headers = dict(response.getheaders())
        connection.close()
        return response.status, headers, body

    def test_options_preflight_is_supported_with_cors_headers(self):
        status, headers, _body = self.request("OPTIONS", "/record.json")

        self.assertEqual(status, 204)
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        self.assertIn("OPTIONS", headers["Access-Control-Allow-Methods"])

    def test_get_json_has_cors_and_no_store(self):
        status, headers, body = self.request("GET", "/record.json")

        self.assertEqual(status, 200)
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(json.loads(body), {"status": "ok"})

    def test_binary_assets_are_cacheable(self):
        (self.root / "depth.npy").write_bytes(b"npy")
        status, headers, _body = self.request("GET", "/depth.npy")

        self.assertEqual(status, 200)
        self.assertIn("max-age", headers["Cache-Control"])

    def test_get_missing_file_is_404(self):
        status, _headers, _body = self.request("GET", "/missing.json")

        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()

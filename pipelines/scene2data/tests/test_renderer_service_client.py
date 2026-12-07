import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CLIENT = REPO_ROOT / "pipelines/scene2data/runtime/renderer_service/client.py"


class FakeRendererHandler(BaseHTTPRequestHandler):
    responses = {}
    calls = []

    def log_message(self, format, *args):
        return

    def _respond(self, method, body=None):
        key = (method, self.path)
        FakeRendererHandler.calls.append(key)
        status, payload = FakeRendererHandler.responses.get(
            key, (404, {"error": "not found", "code": "not_found"}))
        encoded = json.dumps(payload).encode("utf-8") if payload is not None else b""
        self.send_response(status)
        if encoded:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if encoded:
            self.wfile.write(encoded)

    def do_GET(self):
        self._respond("GET")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self._respond("POST")

    def do_DELETE(self):
        self._respond("DELETE")


class RendererServiceClientTests(unittest.TestCase):
    def setUp(self):
        FakeRendererHandler.responses = {}
        FakeRendererHandler.calls = []
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), FakeRendererHandler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_client(self, *args):
        return subprocess.run(
            [sys.executable, str(CLIENT), *args],
            capture_output=True, text=True,
        )

    def test_create_prints_session_json(self):
        FakeRendererHandler.responses[("POST", "/v1/sessions")] = (
            201,
            {
                "session_id": "s1",
                "state": "loading",
                "ports": {"gsplat": {"pose": 19080, "frame": 19081}},
                "error": "",
            },
        )
        result = self.run_client(
            "create", "--server", self.url, "--scene-dir", "/data/scene")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["session_id"], "s1")

    def test_create_reports_server_error(self):
        FakeRendererHandler.responses[("POST", "/v1/sessions")] = (
            404, {"error": "missing scene", "code": "scene_not_found"})
        result = self.run_client(
            "create", "--server", self.url, "--scene-dir", "/data/scene")
        self.assertEqual(result.returncode, 1)
        self.assertIn("scene_not_found", result.stderr)
        self.assertIn("missing scene", result.stderr)

    def test_wait_returns_0_when_ready(self):
        FakeRendererHandler.responses[("GET", "/v1/sessions/s1")] = (
            200,
            {"session_id": "s1", "state": "ready", "ports": {}, "error": ""},
        )
        result = self.run_client(
            "wait", "--server", self.url, "--session", "s1",
            "--timeout", "1")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wait_returns_1_on_failed_state(self):
        FakeRendererHandler.responses[("GET", "/v1/sessions/s1")] = (
            200,
            {
                "session_id": "s1",
                "state": "failed",
                "ports": {},
                "error": "renderer exited with code 7",
            },
        )
        result = self.run_client(
            "wait", "--server", self.url, "--session", "s1",
            "--timeout", "1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("failed", result.stderr)
        self.assertIn("code 7", result.stderr)

    def test_wait_fails_fast_when_session_is_lost(self):
        FakeRendererHandler.responses[("GET", "/v1/sessions/s1")] = (
            404, {"error": "unknown session: s1", "code": "session_not_found"})
        result = self.run_client(
            "wait", "--server", self.url, "--session", "s1",
            "--timeout", "30")
        self.assertEqual(result.returncode, 1)
        self.assertIn("session_not_found", result.stderr)

    def test_status_returns_1_when_service_unreachable(self):
        result = self.run_client(
            "status", "--server", "http://127.0.0.1:1", "--session", "s1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("unreachable", result.stderr)

    def test_status_prints_ready_state(self):
        FakeRendererHandler.responses[("GET", "/v1/sessions/s1")] = (
            200,
            {"session_id": "s1", "state": "ready", "ports": {}, "error": ""},
        )
        result = self.run_client(
            "status", "--server", self.url, "--session", "s1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ready")

    def test_heartbeat_and_close_return_0(self):
        FakeRendererHandler.responses[("POST", "/v1/sessions/s1/heartbeat")] = (
            204, None)
        FakeRendererHandler.responses[("DELETE", "/v1/sessions/s1")] = (
            204, None)
        heartbeat = self.run_client(
            "heartbeat", "--server", self.url, "--session", "s1")
        self.assertEqual(heartbeat.returncode, 0, heartbeat.stderr)
        close = self.run_client(
            "close", "--server", self.url, "--session", "s1")
        self.assertEqual(close.returncode, 0, close.stderr)

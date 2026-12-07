import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = REPO_ROOT / "pipelines/scene2data/runtime"
sys.path.insert(0, str(RUNTIME))

from renderer_service.protocol import SessionRequest  # noqa: E402
from renderer_service.service import create_server  # noqa: E402
from renderer_service.session import (  # noqa: E402
    RendererSession,
    SessionConfig,
    SessionManager,
)

FAKE_RENDERER = r'''
import signal
import socket
import sys
import time

args = sys.argv[1:]
delay = 0.0
if args and args[0] == "--delay":
    delay = float(args[1])
    args = args[2:]
ports = [int(value) for value in args]

stop = False
def handle(signum, frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)

if delay:
    time.sleep(delay)
sockets = []
for port in ports:
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    sockets.append(sock)
while not stop:
    time.sleep(0.02)
'''


class RendererServiceHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.datasets = self.root / "datasets"
        self.scene = self.datasets / "InteriorGS" / "scene_a"
        (self.scene / "output").mkdir(parents=True)
        (self.scene / "output" / "3dgs.ply").write_bytes(b"ply")
        (self.scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        self.fake_renderer = self.root / "fake_renderer.py"
        self.fake_renderer.write_text(FAKE_RENDERER, encoding="utf-8")
        self.config = SessionConfig(
            datasets_dir=str(self.datasets),
            log_dir=str(self.root / "logs"),
            max_sessions=1,
            readiness_timeout=5.0,
        )

        def builder(request, ports, config):
            flat = []
            for group in ports.values():
                flat.extend(str(port) for port in group.values())
            return [[
                sys.executable, str(self.fake_renderer),
                "--delay", "0.3", *flat,
            ]]

        def factory(session_id, request, cfg):
            return RendererSession(
                session_id, request, cfg, command_builder=builder)

        self.manager = SessionManager(self.config, session_factory=factory)
        self.addCleanup(self.manager.close_all)
        self.server = create_server(self.manager, "127.0.0.1", 0)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, method, path, payload=None):
        data = None
        headers = {}
        if payload is not None:
            if isinstance(payload, str):
                data = payload.encode("utf-8")
            else:
                data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                body = response.read()
                if not body:
                    return response.status, None
                return response.status, json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read()
            parsed = json.loads(body.decode("utf-8")) if body else None
            return error.code, parsed

    def post(self, path, payload):
        return self.request("POST", path, payload)

    def get(self, path):
        return self.request("GET", path)

    def delete(self, path):
        return self.request("DELETE", path)

    def create(self):
        status, body = self.post(
            "/v1/sessions", {"scene_dir": str(self.scene), "lidar": False})
        self.assertEqual(status, 201, body)
        return body

    def wait_ready(self, session_id):
        deadline = time.time() + 5
        while time.time() < deadline:
            status, body = self.get("/v1/sessions/%s" % session_id)
            self.assertEqual(status, 200, body)
            if body["state"] == "ready":
                return body
            time.sleep(0.05)
        self.fail("session did not become ready")

    def test_create_returns_201_with_loading_state(self):
        status, body = self.post(
            "/v1/sessions", {"scene_dir": str(self.scene), "lidar": False})
        self.assertEqual(status, 201)
        self.assertEqual(body["state"], "loading")
        self.assertIn("gsplat", body["ports"])

    def test_get_returns_ready_state(self):
        body = self.create()
        ready = self.wait_ready(body["session_id"])
        self.assertEqual(ready["state"], "ready")
        self.assertEqual(set(ready["ports"]["gsplat"]), {"pose", "frame"})

    def test_capacity_returns_429(self):
        self.create()
        status, _ = self.post(
            "/v1/sessions", {"scene_dir": str(self.scene), "lidar": False})
        self.assertEqual(status, 429)

    def test_unknown_session_returns_404(self):
        status, _ = self.get("/v1/sessions/not-found")
        self.assertEqual(status, 404)

    def test_healthz_reports_session_count(self):
        status, body = self.get("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(body["sessions"], 0)

    def test_heartbeat_returns_204(self):
        body = self.create()
        status, payload = self.post(
            "/v1/sessions/%s/heartbeat" % body["session_id"], {})
        self.assertEqual(status, 204)
        self.assertIsNone(payload)

    def test_delete_returns_204(self):
        body = self.create()
        status, payload = self.delete(
            "/v1/sessions/%s" % body["session_id"])
        self.assertEqual(status, 204)
        self.assertIsNone(payload)

    def test_malformed_json_returns_400(self):
        status, body = self.post("/v1/sessions", "{bad json")
        self.assertEqual(status, 400)
        self.assertIn("error", body)

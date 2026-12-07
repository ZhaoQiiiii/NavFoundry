import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = REPO_ROOT / "pipelines/scene2data/runtime"
sys.path.insert(0, str(RUNTIME))

from renderer_service.protocol import (  # noqa: E402
    CapacityError,
    SessionRequest,
)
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

ports = [int(value) for value in sys.argv[1:]]
stop = False
def handle(signum, frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)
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


class ParallelSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.datasets = self.root / "datasets"
        self.scene_a = self.make_scene("scene_a")
        self.scene_b = self.make_scene("scene_b")
        self.fake_renderer = self.root / "fake_renderer.py"
        self.fake_renderer.write_text(FAKE_RENDERER, encoding="utf-8")
        self.config = SessionConfig(
            datasets_dir=str(self.datasets),
            log_dir=str(self.root / "logs"),
            max_sessions=2,
            readiness_timeout=5.0,
        )
        self.manager = SessionManager(
            self.config, session_factory=self.factory)
        self.addCleanup(self.manager.close_all)

    def tearDown(self):
        self.tmp.cleanup()

    def make_scene(self, name):
        scene = self.datasets / "InteriorGS" / name
        (scene / "output").mkdir(parents=True)
        (scene / "output" / "3dgs.ply").write_bytes(b"ply")
        (scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        return scene

    def builder(self, request, ports, config):
        flat = []
        for group in ports.values():
            flat.extend(str(port) for port in group.values())
        return [[sys.executable, str(self.fake_renderer), *flat]]

    def factory(self, session_id, request, config):
        return RendererSession(
            session_id, request, config, command_builder=self.builder)

    def wait_ready(self, session_id, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.manager.get(session_id).state == "ready":
                return
            time.sleep(0.02)
        self.fail("session %s did not become ready" % session_id)

    def test_two_sessions_get_distinct_ports_and_close_independently(self):
        first = self.manager.create(
            SessionRequest(str(self.scene_a), lidar=False))
        second = self.manager.create(
            SessionRequest(str(self.scene_b), lidar=False))
        self.wait_ready(first.session_id)
        self.wait_ready(second.session_id)
        self.assertNotEqual(first.ports, second.ports)

        self.manager.close(first.session_id)
        self.assertEqual(
            self.manager.get(second.session_id).state, "ready")
        self.assertEqual(self.manager.active_count(), 1)

    def test_third_session_is_rejected(self):
        self.manager.create(SessionRequest(str(self.scene_a), lidar=False))
        self.manager.create(SessionRequest(str(self.scene_b), lidar=False))
        with self.assertRaises(CapacityError):
            self.manager.create(
                SessionRequest(str(self.scene_a), lidar=False))

    def test_same_scene_gets_independent_sessions(self):
        first = self.manager.create(
            SessionRequest(str(self.scene_a), lidar=False))
        second = self.manager.create(
            SessionRequest(str(self.scene_a), lidar=False))
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertNotEqual(first.ports, second.ports)
        self.wait_ready(first.session_id)
        self.wait_ready(second.session_id)

    def test_healthz_reports_parallel_session_count(self):
        self.manager.create(SessionRequest(str(self.scene_a), lidar=False))
        self.manager.create(SessionRequest(str(self.scene_b), lidar=False))
        server = create_server(self.manager, "127.0.0.1", 0)
        thread = threading.Thread(
            target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:%d/healthz" % server.server_address[1]
        with urllib.request.urlopen(url, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(response.status, 200)
        self.assertEqual(body["sessions"], 2)

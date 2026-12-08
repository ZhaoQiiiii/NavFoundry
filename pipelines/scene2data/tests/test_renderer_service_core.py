import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = REPO_ROOT / "pipelines/scene2data/runtime"
sys.path.insert(0, str(RUNTIME))

from renderer_service.protocol import (  # noqa: E402
    CapacityError,
    ProtocolError,
    SessionRequest,
)
from renderer_service.ports import reserve_ports  # noqa: E402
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
exit_after = None
if args and args[0] == "--delay":
    delay = float(args[1])
    args = args[2:]
if args and args[0] == "--exit-after":
    exit_after = float(args[1])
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

deadline = time.time() + exit_after if exit_after else None
while not stop:
    if deadline is not None and time.time() >= deadline:
        sys.exit(7)
    time.sleep(0.02)
'''

FAKE_ACCEPTING_RENDERER = r'''
import socket
import sys
import time

log_path = sys.argv[1]
ports = [int(value) for value in sys.argv[2:]]
sockets = []
for port in ports:
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    sock.settimeout(0.05)
    sockets.append(sock)

accepted = 0
deadline = time.time() + 10
while time.time() < deadline:
    for sock in sockets:
        try:
            client, _ = sock.accept()
        except socket.timeout:
            continue
        client.close()
        accepted += 1
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write(str(accepted))
    time.sleep(0.01)
'''


class RendererServiceCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.datasets = self.root / "datasets"
        self.scene = self.datasets / "InteriorGS" / "scene_a"
        (self.scene / "output").mkdir(parents=True)
        (self.scene / "output" / "3dgs.ply").write_bytes(b"ply")
        (self.scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        self.other_scene = self.datasets / "InteriorGS" / "scene_b"
        (self.other_scene / "output").mkdir(parents=True)
        (self.other_scene / "output" / "3dgs.ply").write_bytes(b"ply")
        (self.other_scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        self.logs = self.root / "logs"
        self.fake_renderer = self.root / "fake_renderer.py"
        self.fake_renderer.write_text(FAKE_RENDERER, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **overrides):
        values = {
            "datasets_dir": str(self.datasets),
            "log_dir": str(self.logs),
            "readiness_timeout": 5.0,
            "session_ttl": 300.0,
            "max_sessions": 2,
        }
        values.update(overrides)
        return SessionConfig(**values)

    def fake_builder(self, request, ports, config):
        flat = []
        for group in ports.values():
            flat.extend(str(port) for port in group.values())
        return [[sys.executable, str(self.fake_renderer), *flat]]

    def make_session(self, lidar=False, builder=None, config=None,
                     scene=None):
        session = RendererSession(
            "s1",
            SessionRequest(str(scene or self.scene), lidar=lidar),
            config or self.config(),
            command_builder=builder or self.fake_builder,
        )
        self.addCleanup(session.close)
        return session

    def make_manager(self, config=None, builder=None):
        active_config = config or self.config()
        factory = lambda session_id, request, cfg: RendererSession(
            session_id, request, cfg,
            command_builder=builder or self.fake_builder,
        )
        manager = SessionManager(active_config, session_factory=factory)
        self.addCleanup(manager.close_all)
        return manager

    def wait_for_state(self, session, state, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if session.state == state:
                return True
            time.sleep(0.02)
        return False

    def test_request_rejects_relative_scene_dir(self):
        with self.assertRaises(ProtocolError):
            SessionRequest.from_json(
                {"scene_dir": "relative/path", "lidar": False})

    def test_request_rejects_non_bool_lidar(self):
        with self.assertRaises(ProtocolError):
            SessionRequest.from_json(
                {"scene_dir": "/tmp/scene", "lidar": "yes"})

    def test_reserve_ports_returns_listenable_ports(self):
        ports = reserve_ports(2)
        self.assertEqual(len(ports), 2)
        self.assertEqual(len(set(ports)), 2)
        for port in ports:
            sock = socket.socket()
            sock.bind(("127.0.0.1", port))
            sock.close()

    def test_session_becomes_ready_when_ports_accept(self):
        session = self.make_session(lidar=False)
        session.start()
        self.assertTrue(self.wait_for_state(session, "ready", timeout=5))
        self.assertEqual(set(session.ports["gsplat"]), {"pose", "frame"})

    def test_session_allocates_lidar_ports_when_enabled(self):
        session = self.make_session(lidar=True)
        session.start()
        self.assertTrue(self.wait_for_state(session, "ready", timeout=5))
        self.assertEqual(
            set(session.ports["gsplat"]), {"pose", "frame"})
        self.assertEqual(
            set(session.ports["lidar"]), {"pose", "cloud"})
        all_ports = [
            port
            for group in session.ports.values()
            for port in group.values()
        ]
        self.assertEqual(len(all_ports), len(set(all_ports)))

    def test_session_fails_when_renderer_exits(self):
        def builder(request, ports, config):
            return [[sys.executable, "-c", "import sys; sys.exit(7)"]]

        session = self.make_session(builder=builder)
        session.start()
        self.assertTrue(self.wait_for_state(session, "failed", timeout=5))
        self.assertIn("7", session.error)

    def test_session_fails_after_ready_when_renderer_exits(self):
        def builder(request, ports, config):
            flat = []
            for group in ports.values():
                flat.extend(str(port) for port in group.values())
            return [[
                sys.executable, str(self.fake_renderer),
                "--exit-after", "0.5", *flat,
            ]]

        session = self.make_session(builder=builder, lidar=False)
        session.start()
        self.assertTrue(self.wait_for_state(session, "ready", timeout=5))
        self.assertTrue(self.wait_for_state(session, "failed", timeout=5))

    def test_scene_outside_datasets_root_is_rejected(self):
        manager = self.make_manager()
        with self.assertRaises(ProtocolError) as ctx:
            manager.create(SessionRequest("/tmp/outside", lidar=False))
        self.assertEqual(ctx.exception.code, "scene_outside_datasets")

    def test_readiness_probe_does_not_consume_renderer_connections(self):
        accepting = self.root / "accepting_renderer.py"
        accepting.write_text(FAKE_ACCEPTING_RENDERER, encoding="utf-8")
        accepts = self.root / "accepts.txt"

        def builder(request, ports, config):
            flat = []
            for group in ports.values():
                flat.extend(str(port) for port in group.values())
            return [[sys.executable, str(accepting), str(accepts), *flat]]

        session = self.make_session(builder=builder, lidar=False)
        session.start()
        self.assertTrue(self.wait_for_state(session, "ready", timeout=5))
        time.sleep(0.5)
        self.assertFalse(accepts.exists())

    def test_readiness_timeout_marks_session_failed(self):
        def builder(request, ports, config):
            return [[sys.executable, "-c", "import time; time.sleep(5)"]]

        session = self.make_session(
            builder=builder, config=self.config(readiness_timeout=0.2))
        session.start()
        self.assertTrue(self.wait_for_state(session, "failed", timeout=5))
        self.assertIn("timeout", session.error.lower())

    def test_missing_gsplat_asset_is_rejected(self):
        scene = self.datasets / "InteriorGS" / "missing_ply"
        (scene / "output").mkdir(parents=True)
        (scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        manager = self.make_manager()
        with self.assertRaises(ProtocolError) as ctx:
            manager.create(SessionRequest(str(scene), lidar=False))
        self.assertEqual(ctx.exception.code, "missing_asset")

    def test_missing_lidar_asset_is_rejected(self):
        scene = self.datasets / "InteriorGS" / "missing_pcd"
        (scene / "output").mkdir(parents=True)
        (scene / "output" / "3dgs.ply").write_bytes(b"ply")
        manager = self.make_manager()
        with self.assertRaises(ProtocolError) as ctx:
            manager.create(SessionRequest(str(scene), lidar=True))
        self.assertEqual(ctx.exception.code, "missing_asset")

    def test_capacity_is_enforced(self):
        manager = self.make_manager(config=self.config(max_sessions=1))
        manager.create(SessionRequest(str(self.scene), lidar=False))
        with self.assertRaises(CapacityError):
            manager.create(SessionRequest(str(self.other_scene), lidar=False))

    def test_reap_expired_closes_idle_session(self):
        manager = self.make_manager(config=self.config(session_ttl=0.2))
        info = manager.create(SessionRequest(str(self.scene), lidar=False))
        time.sleep(0.3)
        manager.reap_expired()
        self.assertEqual(manager.active_count(), 0)
        self.assertEqual(manager.get(info.session_id).state, "closed")

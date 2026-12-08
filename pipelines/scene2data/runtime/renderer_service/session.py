"""Renderer session lifecycle and manager."""

import os
import signal
import subprocess
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

try:  # package import (tests, normal Python)
    from .ports import reserve_ports
    from .protocol import (
        CapacityError,
        ProtocolError,
        SessionConfig,
        SessionInfo,
        SessionRequest,
    )
except ImportError:  # service.py executed directly from /opt/zerofoundry
    from ports import reserve_ports
    from protocol import (  # type: ignore[no-redef]
        CapacityError,
        ProtocolError,
        SessionConfig,
        SessionInfo,
        SessionRequest,
    )


ACTIVE_STATES = ("loading", "ready")
TERMINATE_GRACE_SECONDS = 10.0


def validate_scene(request: SessionRequest, config: SessionConfig) -> str:
    """Return the real scene path after validating it is inside datasets_dir."""

    datasets_root = os.path.realpath(config.datasets_dir)
    scene_dir = os.path.realpath(request.scene_dir)
    try:
        common = os.path.commonpath([datasets_root, scene_dir])
    except ValueError:
        common = ""
    if common != datasets_root or scene_dir == datasets_root:
        raise ProtocolError(
            "scene_outside_datasets",
            "scene_dir must be inside datasets_dir",
        )
    if not os.path.isdir(scene_dir):
        raise ProtocolError(
            "scene_not_found", "scene directory does not exist: %s" % scene_dir)
    required = ["output/3dgs.ply"]
    if request.lidar:
        required.append("output/mesh_surface.pcd")
    for relative in required:
        asset = os.path.join(scene_dir, relative)
        if not os.path.isfile(asset) or os.path.getsize(asset) <= 0:
            raise ProtocolError(
                "missing_asset", "missing or empty scene asset: %s" % asset)
    return scene_dir


def port_listening(port: int) -> bool:
    """Return True when a TCP socket is listening on port.

    Read /proc instead of connecting: the renderer accepts a single image
    client, so a readiness probe would be mistaken for the bridge and steal
    that connection.
    """
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, "r", encoding="ascii") as handle:
                next(handle, None)
                for line in handle:
                    fields = line.split()
                    if len(fields) < 4 or fields[3] != "0A":
                        continue
                    try:
                        local_port = int(fields[1].rsplit(":", 1)[1], 16)
                    except (IndexError, ValueError):
                        continue
                    if local_port == port:
                        return True
        except OSError:
            continue
    return False


class RendererSession:
    """One scene's renderer processes and their readiness state."""

    def __init__(
        self,
        session_id: str,
        request: SessionRequest,
        config: SessionConfig,
        command_builder: Optional[Callable[..., List[List[str]]]] = None,
        process_factory: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        self.session_id = session_id
        self.request = request
        self.config = config
        self.command_builder = command_builder
        self.process_factory = process_factory
        self.state = "loading"
        self.ports: Dict[str, Dict[str, int]] = {}
        self.error = ""
        self.last_seen = time.monotonic()

        self._processes: List[Any] = []
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._terminate_lock = threading.Lock()
        self._started = False

    def info(self) -> SessionInfo:
        with self._lock:
            return SessionInfo(
                session_id=self.session_id,
                state=self.state,
                ports={
                    name: dict(values)
                    for name, values in self.ports.items()
                },
                error=self.error,
            )

    def start(self) -> None:
        with self._lock:
            if self._started:
                raise ProtocolError(
                    "already_started", "session has already been started")
            self._started = True

        validate_scene(self.request, self.config)
        ports = reserve_ports(4 if self.request.lidar else 2)
        if self.request.lidar:
            self.ports = {
                "gsplat": {"pose": ports[0], "frame": ports[1]},
                "lidar": {"pose": ports[2], "cloud": ports[3]},
            }
        else:
            self.ports = {
                "gsplat": {"pose": ports[0], "frame": ports[1]},
            }

        commands = self._build_commands()
        if not commands:
            raise ProtocolError(
                "no_commands", "renderer command builder returned no commands")

        log_dir = os.path.join(self.config.log_dir, self.session_id)
        os.makedirs(log_dir, exist_ok=True)
        log_names = ("gsplat.log", "lidar.log")
        try:
            for index, command in enumerate(commands):
                if not command:
                    raise ValueError("empty renderer command")
                log_path = os.path.join(
                    log_dir, log_names[index] if index < len(log_names)
                    else "renderer-%d.log" % index)
                with open(log_path, "ab", buffering=0) as log_handle:
                    process = self.process_factory(
                        command,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                self._processes.append(process)
        except Exception as error:
            self._set_failed("failed to start renderer: %s" % error)
            self._terminate_processes()
            raise ProtocolError(
                "renderer_start_failed",
                "failed to start renderer: %s" % error,
            )

        self._monitor_thread = threading.Thread(
            target=self._monitor, name="renderer-%s" % self.session_id,
            daemon=True)
        self._monitor_thread.start()

    def _build_commands(self) -> List[List[str]]:
        if self.command_builder is not None:
            return self.command_builder(self.request, self.ports, self.config)
        try:
            from .commands import build_commands
        except ImportError:
            from commands import build_commands  # type: ignore[no-redef]
        return build_commands(self.request, self.ports, self.config)

    def _set_failed(self, message: str) -> None:
        with self._lock:
            if self.state == "closed":
                return
            self.state = "failed"
            self.error = message
            self.last_seen = time.monotonic()

    def _monitor(self) -> None:
        deadline = time.monotonic() + max(self.config.readiness_timeout, 0.0)
        while not self._stop_event.is_set():
            code = self._dead_process_code()
            if code is not None:
                self._set_failed("renderer exited with code %s" % code)
                self._terminate_processes()
                return
            ports = [
                port for group in self.ports.values()
                for port in group.values()
            ]
            if ports and all(port_listening(port) for port in ports):
                with self._lock:
                    if self.state == "loading":
                        self.state = "ready"
                break
            if time.monotonic() >= deadline:
                self._set_failed(
                    "readiness timeout waiting for renderer ports")
                self._terminate_processes()
                return
            self._stop_event.wait(0.05)
        else:
            return

        while not self._stop_event.wait(0.2):
            code = self._dead_process_code()
            if code is not None:
                self._set_failed("renderer exited with code %s" % code)
                self._terminate_processes()
                return

    def _dead_process_code(self) -> Optional[str]:
        for process in self._processes:
            code = process.poll()
            if code is not None:
                return str(code)
        return None

    def _terminate_processes(self) -> None:
        with self._terminate_lock:
            processes = list(self._processes)
            if not processes:
                return
            for process in processes:
                if process.poll() is None:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
            deadline = time.monotonic() + TERMINATE_GRACE_SECONDS
            while time.monotonic() < deadline:
                if all(process.poll() is not None for process in processes):
                    return
                time.sleep(0.05)
            for process in processes:
                if process.poll() is None:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
            for process in processes:
                try:
                    process.wait(timeout=1.0)
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            if self.state == "closed":
                return
        self._stop_event.set()
        self._terminate_processes()
        with self._lock:
            self.state = "closed"
            self.error = ""


class SessionManager:
    """Owns sessions and enforces capacity and TTL."""

    def __init__(
        self,
        config: SessionConfig,
        session_factory: Callable[..., RendererSession] = RendererSession,
    ) -> None:
        self.config = config
        self.session_factory = session_factory
        self._sessions: Dict[str, RendererSession] = {}
        self._lock = threading.RLock()

    def create(self, request: SessionRequest) -> SessionInfo:
        with self._lock:
            active = sum(
                1 for session in self._sessions.values()
                if session.state in ACTIVE_STATES
            )
            if active >= self.config.max_sessions:
                raise CapacityError(
                    "renderer service is at capacity (%d sessions)"
                    % self.config.max_sessions)
            session_id = uuid.uuid4().hex
            session = self.session_factory(session_id, request, self.config)
            self._sessions[session_id] = session
        try:
            session.start()
        except Exception:
            with self._lock:
                self._sessions.pop(session_id, None)
            raise
        return session.info()

    def get(self, session_id: str) -> SessionInfo:
        session = self._find(session_id)
        with self._lock:
            session.last_seen = time.monotonic()
        return session.info()

    def heartbeat(self, session_id: str) -> None:
        session = self._find(session_id)
        with self._lock:
            session.last_seen = time.monotonic()

    def close(self, session_id: str) -> None:
        session = self._find(session_id)
        session.close()

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            session.close()

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for session in self._sessions.values()
                if session.state in ACTIVE_STATES
            )

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def reap_expired(self, now: Optional[float] = None) -> None:
        current = time.monotonic() if now is None else now
        with self._lock:
            expired = [
                session for session in self._sessions.values()
                if session.state in ACTIVE_STATES
                and current - session.last_seen > self.config.session_ttl
            ]
        for session in expired:
            session.close()

    def _find(self, session_id: str) -> RendererSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ProtocolError(
                "session_not_found", "unknown session: %s" % session_id)
        return session

"""HTTP/JSON control plane for the renderer service."""

import argparse
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

try:  # package import (tests, normal Python)
    from .protocol import ProtocolError, SessionConfig, SessionRequest
    from .session import SessionManager
except ImportError:  # service.py executed directly from /opt/zerofoundry
    from protocol import ProtocolError, SessionConfig, SessionRequest  # type: ignore[no-redef]
    from session import SessionManager  # type: ignore[no-redef]


STATUS_BY_CODE = {
    "invalid_request": 400,
    "invalid_json": 400,
    "invalid_scene_dir": 400,
    "scene_outside_datasets": 400,
    "scene_not_found": 404,
    "missing_asset": 404,
    "lidar_config_missing": 404,
    "session_not_found": 404,
    "capacity_exceeded": 429,
    "already_started": 409,
    "renderer_start_failed": 500,
    "no_commands": 500,
}


class RendererRequestHandler(BaseHTTPRequestHandler):
    server_version = "ZeroFoundryRenderer/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    @property
    def manager(self) -> SessionManager:
        return self.server.manager  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/healthz":
                self._send_json(200, {
                    "status": "ok",
                    "sessions": self.manager.active_count(),
                })
                return
            session_id = self._session_id(path)
            if session_id is not None:
                self._send_json(200, self.manager.get(session_id).to_dict())
                return
            self._send_error(404, "not_found", "unknown path: %s" % path)
        except ProtocolError as error:
            self._protocol_error(error)
        except Exception as error:  # pragma: no cover - defensive
            self._send_error(500, "internal_error", str(error))

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/v1/sessions":
                payload = self._read_json()
                request = SessionRequest.from_json(payload)
                info = self.manager.create(request)
                self._send_json(201, info.to_dict())
                return
            session_id = self._session_id(path, suffix="/heartbeat")
            if session_id is not None:
                self.manager.heartbeat(session_id)
                self._send_empty(204)
                return
            self._send_error(404, "not_found", "unknown path: %s" % path)
        except ProtocolError as error:
            self._protocol_error(error)
        except Exception as error:  # pragma: no cover - defensive
            self._send_error(500, "internal_error", str(error))

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            session_id = self._session_id(path)
            if session_id is not None:
                self.manager.close(session_id)
                self._send_empty(204)
                return
            self._send_error(404, "not_found", "unknown path: %s" % path)
        except ProtocolError as error:
            self._protocol_error(error)
        except Exception as error:  # pragma: no cover - defensive
            self._send_error(500, "internal_error", str(error))

    def _read_json(self) -> Any:
        length = self.headers.get("Content-Length", "")
        if not length:
            return None
        try:
            size = int(length)
        except ValueError:
            raise ProtocolError("invalid_request", "invalid Content-Length")
        body = self.rfile.read(size)
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ProtocolError("invalid_json", "request body is not valid JSON")

    @staticmethod
    def _session_id(path: str, suffix: str = "") -> Optional[str]:
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[0] != "v1" or parts[1] != "sessions":
            return None
        if suffix:
            if len(parts) != 4 or parts[3] != suffix.strip("/"):
                return None
            return parts[2]
        if len(parts) != 3:
            return None
        return parts[2]

    def _protocol_error(self, error: ProtocolError) -> None:
        status = STATUS_BY_CODE.get(error.code, 500)
        self._send_error(status, error.code, error.message)

    def _send_error(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": message, "code": code})

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()


class RendererHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: Tuple[str, int], manager: SessionManager) -> None:
        super().__init__(address, RendererRequestHandler)
        self.manager = manager
        self.reaper_stop = threading.Event()

    def server_close(self) -> None:
        self.reaper_stop.set()
        super().server_close()


def _reaper_loop(server: RendererHTTPServer) -> None:
    while not server.reaper_stop.wait(5.0):
        server.manager.reap_expired()


def create_server(
    manager: SessionManager, host: str, port: int
) -> RendererHTTPServer:
    server = RendererHTTPServer((host, port), manager)
    thread = threading.Thread(
        target=_reaper_loop, args=(server,), name="renderer-reaper",
        daemon=True)
    thread.start()
    return server


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ZeroFoundry renderer service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--datasets-dir", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--max-sessions", type=int, default=2)
    parser.add_argument("--session-ttl", type=float, default=300.0)
    parser.add_argument("--readiness-timeout", type=float, default=120.0)
    parser.add_argument("--cuda-device", type=int, default=0)
    args = parser.parse_args(argv)

    config = SessionConfig(
        datasets_dir=args.datasets_dir,
        log_dir=args.log_dir,
        max_sessions=args.max_sessions,
        session_ttl=args.session_ttl,
        readiness_timeout=args.readiness_timeout,
        cuda_device=args.cuda_device,
    )
    manager = SessionManager(config)
    server = create_server(manager, args.host, args.port)

    def request_shutdown(signum: int, frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    print(
        "renderer service listening on http://%s:%d" % (args.host, args.port),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        manager.close_all()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command-line client for the renderer service control plane."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


POLL_INTERVAL = 0.5
REQUEST_TIMEOUT = 5.0


class ClientError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def request(
    server: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    url = server.rstrip("/") + path
    req = urllib.request.Request(
        url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as response:
            body = response.read()
            if not body:
                return response.status, None
            try:
                return response.status, json.loads(body.decode("utf-8"))
            except ValueError:
                raise ClientError(
                    "invalid_response", "renderer service returned invalid JSON")
    except urllib.error.HTTPError as error:
        body = error.read()
        parsed: Dict[str, Any] = {}
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except ValueError:
                parsed = {}
        code = str(parsed.get("code") or "http_%d" % error.code)
        message = str(parsed.get("error") or parsed or error.reason)
        raise ClientError(code, message)
    except urllib.error.URLError as error:
        raise ClientError(
            "service_unreachable",
            "renderer service unreachable: %s" % error.reason,
        )
    except OSError as error:
        raise ClientError(
            "service_unreachable",
            "renderer service unreachable: %s" % error,
        )


def report(error: ClientError) -> int:
    print("%s: %s" % (error.code, error.message), file=sys.stderr)
    return 1


def session_path(session_id: str, suffix: str = "") -> str:
    path = "/v1/sessions/%s" % session_id
    if suffix:
        path += "/" + suffix
    return path


def command_create(args: argparse.Namespace) -> int:
    try:
        _, payload = request(
            args.server,
            "POST",
            "/v1/sessions",
            {
                "scene_dir": args.scene_dir,
                "lidar": bool(args.lidar),
                "client_id": args.client_id,
            },
        )
    except ClientError as error:
        return report(error)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def command_wait(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + max(float(args.timeout), 0.0)
    while True:
        try:
            _, payload = request(
                args.server, "GET", session_path(args.session))
        except ClientError as error:
            return report(error)
        state = (payload or {}).get("state", "")
        if state == "ready":
            return 0
        if state == "failed":
            message = (payload or {}).get("error") or "renderer session failed"
            print("failed: %s" % message, file=sys.stderr)
            return 1
        if state == "closed":
            print("closed: renderer session is closed", file=sys.stderr)
            return 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                "timeout: renderer session %s did not become ready"
                % args.session,
                file=sys.stderr,
            )
            return 1
        time.sleep(min(POLL_INTERVAL, remaining))


def command_status(args: argparse.Namespace) -> int:
    try:
        _, payload = request(
            args.server, "GET", session_path(args.session))
    except ClientError as error:
        return report(error)
    state = (payload or {}).get("state", "unknown")
    print(state)
    return 0 if state in ("loading", "ready") else 1


def command_heartbeat(args: argparse.Namespace) -> int:
    try:
        request(args.server, "POST", session_path(args.session, "heartbeat"))
    except ClientError as error:
        return report(error)
    return 0


def command_close(args: argparse.Namespace) -> int:
    try:
        request(args.server, "DELETE", session_path(args.session))
    except ClientError as error:
        return report(error)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ZeroFoundry renderer service client")
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--server", required=True)
    create.add_argument("--scene-dir", required=True)
    create.add_argument("--lidar", action="store_true")
    create.add_argument("--client-id", default="")
    create.set_defaults(func=command_create)

    wait = subparsers.add_parser("wait")
    wait.add_argument("--server", required=True)
    wait.add_argument("--session", required=True)
    wait.add_argument("--timeout", type=float, default=1200.0)
    wait.set_defaults(func=command_wait)

    status = subparsers.add_parser("status")
    status.add_argument("--server", required=True)
    status.add_argument("--session", required=True)
    status.set_defaults(func=command_status)

    heartbeat = subparsers.add_parser("heartbeat")
    heartbeat.add_argument("--server", required=True)
    heartbeat.add_argument("--session", required=True)
    heartbeat.set_defaults(func=command_heartbeat)

    close = subparsers.add_parser("close")
    close.add_argument("--server", required=True)
    close.add_argument("--session", required=True)
    close.set_defaults(func=command_close)
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

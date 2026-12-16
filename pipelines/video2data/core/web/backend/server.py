"""Loopback-only Run viewer and lineage API; read-only, GET never triggers models."""
import json
import mimetypes
import re
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from video2data.shared.lineage.naming import dataset_name, wire_namespace
from video2data.shared.storage.local import read_json
from video2data.core.stages.registry import VIDEO_ORDER


WEB_PAGES = Path(__file__).resolve().parents[1] / "frontend" / "pages"


def page_path(name: str) -> Path:
    """Absolute path to a page under core/web/frontend/pages/."""
    if not isinstance(name, str) or not name:
        raise ValueError("web resource name is required")
    if name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"invalid web resource name: {name!r}")
    path = Path(name)
    if path.is_absolute() or path.name != name:
        raise ValueError(f"invalid web resource name: {name!r}")
    target = WEB_PAGES / name
    if not target.is_file():
        raise FileNotFoundError(f"web resource not found: {target}")
    return target.resolve()


def lineage_view(root: Path, run_id: str) -> dict:
    """Return the recorded lineage of one current run; never writes or calls models."""
    root = Path(root)
    normalized_run_id = str(uuid.UUID(str(run_id)))
    run = root / "runs" / normalized_run_id
    if not run.is_dir():
        raise FileNotFoundError("run_not_available")
    config = read_json(run / "config.json") if (run / "config.json").is_file() else {}
    identity = read_json(run / "identity.json") if (run / "identity.json").is_file() else {}
    state = read_json(run / "state.json") if (run / "state.json").is_file() else {}
    history_path = run / "stage_history.json"
    history = read_json(history_path) if history_path.is_file() else []
    if not isinstance(history, list):
        history = []
    by_stage = {}
    for entry in history:
        if isinstance(entry, dict) and isinstance(entry.get("stage"), str):
            by_stage[entry["stage"]] = entry
    ordered = list(VIDEO_ORDER) + [name for name in by_stage
                                   if name not in VIDEO_ORDER]
    stages = []
    for name in ordered:
        entry = by_stage.get(name)
        if entry is None:
            state_file = run / "stages" / (name + ".state.json")
            if state_file.is_file():
                try:
                    saved = read_json(state_file)
                except (OSError, ValueError, json.JSONDecodeError):
                    saved = {}
                if isinstance(saved, dict) and (
                        saved.get("execution") or saved.get("run_id")):
                    entry = saved
            elif state.get("failed_stage") == name:
                entry = {"stage": name, "execution": "failed",
                         "run_id": None, "input_dataset": None,
                         "output_dataset": None, "manifest_uri": None,
                         "reason": state.get("error_code") or "stage_failed"}
        if entry is None:
            stages.append({"stage": name, "execution": "not_executed",
                           "run_id": None, "input_dataset": None,
                           "output_dataset": None, "manifest_uri": None,
                           "reason": None, "error_code": None})
            continue
        stages.append({
            "stage": name,
            "execution": entry.get("execution") or "not_executed",
            "run_id": entry.get("run_id"),
            "input_dataset": entry.get("input_dataset"),
            "output_dataset": entry.get("output_dataset"),
            "manifest_uri": entry.get("manifest_uri"),
            "reason": entry.get("reason") or entry.get("error_code"),
            "error_code": entry.get("error_code"),
        })
    receipts = []
    receipt_root = run / "sequence_exports"
    if receipt_root.is_dir():
        for path in sorted(receipt_root.glob("*.json")):
            try:
                receipt = read_json(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(receipt, dict) \
                    and str(receipt.get("run_id")) == normalized_run_id:
                receipts.append(receipt)
    dataset = None
    for receipt in receipts:
        if dataset is None or receipt.get("execution") == "succeeded":
            dataset = {
                "dataset_id": receipt.get("dataset_id"),
                "dataset_dir": receipt.get("dataset_dir"),
                "manifest_uri": receipt.get("manifest_uri"),
                "manifest_sha256": receipt.get("manifest_sha256"),
                "execution": receipt.get("execution"),
            }
    namespace = config.get("namespace")
    wire_namespace_name = (wire_namespace(namespace)
                           if isinstance(namespace, str) and namespace else None)
    lineage_dataset = (dataset_name(config, dataset["dataset_id"])
                       if dataset and dataset.get("dataset_id") else None)
    raw_graph_url = None
    if wire_namespace_name and lineage_dataset:
        raw_graph_url = (
            "http://127.0.0.1:13000/lineage/dataset/"
            + quote(wire_namespace_name, safe="") + "/"
            + quote(lineage_dataset, safe="") + "?depth=10&raw=1")
    return {
        "run_id": str(run_id),
        "namespace": namespace,
        "wire_namespace": wire_namespace_name,
        "execution": state.get("execution"),
        "failed_stage": state.get("failed_stage"),
        "error_code": state.get("error_code"),
        "stages": stages,
        "dataset": dataset,
        "sequence_exports": receipts,
        "lineage_dataset": lineage_dataset,
        "raw_graph_url": raw_graph_url,
        "code_sha256": identity.get("code_sha256"),
    }


def handler(root, run_id):
    root = Path(root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, value):
            payload = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def send_file(self, path):
            size = path.stat().st_size
            start = 0
            end = size - 1
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                if not match:
                    self.reply(416, {"error": "invalid_range"})
                    return
                start = int(match[1])
                end = min(int(match[2]) if match[2] else end, end)
                if start > end:
                    self.reply(416, {"error": "invalid_range"})
                    return
            self.send_response(206 if header else 200)
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if path.suffix == ".html":
                ancestors = ("'self' http://127.0.0.1:13000"
                             if path.name == "lineage.html" else "'none'")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                    "style-src 'self' 'unsafe-inline'; connect-src 'self'; "
                    "img-src 'self' data:; media-src 'self'; "
                    "frame-ancestors " + ancestors)
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = handle.read(min(262144, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                if url.path in {"/", "/manual"}:
                    return self.send_file(page_path("manual.html"))
                if url.path == "/lineage":
                    return self.send_file(page_path("lineage.html"))
                if url.path == "/api/stages":
                    import sys
                    from video2data.core.manual import status
                    result = status(root, run_id)
                    result["runtime_config"] = str(root / "runs" / run_id / "config.json")
                    result["python"] = sys.executable
                    result["working_directory"] = str(
                        Path(__file__).resolve().parents[4])
                    return self.reply(200, result)
                if url.path == "/api/stage-result":
                    from video2data.core.manual import result, stage_name
                    try:
                        stage_name(query["stage"][0])
                    except (KeyError, ValueError):
                        return self.reply(404, {"error": "unknown_stage"})
                    return self.reply(200, result(
                        root, run_id, query["stage"][0],
                        query.get("sample", [None])[0]))
                if url.path == "/api/stage-preview":
                    from video2data.core.manual import preview, stage_name
                    try:
                        stage_name(query["stage"][0])
                    except (KeyError, ValueError):
                        return self.reply(404, {"error": "unknown_stage"})
                    return self.reply(200, preview(root, run_id, query["stage"][0]))
                if url.path == "/stage-media":
                    from video2data.core.manual import preview_file, stage_name
                    try:
                        stage_name(query["stage"][0])
                    except (KeyError, ValueError):
                        return self.reply(404, {"error": "unknown_stage"})
                    return self.send_file(preview_file(
                        root, run_id, query["stage"][0], query["path"][0]))
                if url.path == "/api/lineage-view":
                    return self.reply(200, lineage_view(root, run_id))
                return self.reply(404, {"error": "not_found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError:
                self.reply(404, {"error": "run_or_stage_not_available"})
            except (ValueError, KeyError, StopIteration, IndexError):
                self.reply(400, {"error": "invalid_request"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path in {"/api/review", "/api/publish"}:
                self.reply(404, {"error": "not_found"})
            else:
                self.reply(403, {"error": "read_only"})

    return Handler


def serve(root, run_id, port):
    ThreadingHTTPServer(("127.0.0.1", port), handler(root, run_id)).serve_forever()

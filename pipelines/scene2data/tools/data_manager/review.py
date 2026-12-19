#!/usr/bin/env python3
"""Local review server: serve review.html and apply its decisions to disk."""

import argparse
import json
import os
import re
import shutil
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.sequence_export import (  # noqa: E402
    DATASET_INDEX_FILENAME,
    REVIEW_PAGE_FILENAME,
    inject_review_bridge,
    json_for_script,
    load_index,
    record_reviews,
    validate_index,
    write_index_atomic,
)

MAX_REQUEST_BYTES = 2 * 1024 * 1024
REVIEW_DATA_PATTERN = re.compile(
    r'(<script id="review-data" type="application/json">)(.*?)(</script>)',
    re.S)


def atomic_bytes(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def load_dataset_index(dataset_dir):
    dataset_dir = Path(dataset_dir)
    index_path = dataset_dir / DATASET_INDEX_FILENAME
    if not index_path.is_file():
        raise ValueError("dataset_index_missing")
    index = load_index(dataset_dir)
    validate_index(index, root=dataset_dir)
    return index


def validate_source_decisions(index, source_id, decisions):
    source_ids = {source["source_id"] for source in index["sources"]}
    if source_id not in source_ids:
        raise ValueError("unknown_source_video")
    rows = [row for row in index["sequences"]
            if row["source_id"] == source_id]
    if not rows:
        raise ValueError("source_has_no_sequences")
    sequence_ids = {row["sequence_id"] for row in rows}
    by_sequence = {}
    for item in decisions:
        if not isinstance(item, dict):
            raise ValueError("invalid_review_decision")
        if item.get("video_id") != source_id:
            continue
        sequence_id = item.get("sequence_id")
        decision = item.get("decision")
        if not isinstance(sequence_id, str) or sequence_id not in sequence_ids:
            raise ValueError("unknown_sequence_id")
        if decision not in {"keep", "reject", "pending"}:
            raise ValueError("invalid_review_decision")
        by_sequence[sequence_id] = decision
    resolved = {}
    for row in rows:
        decision = by_sequence.get(row["sequence_id"])
        if decision not in {"keep", "reject"}:
            raise ValueError("unresolved_sequences")
        resolved[row["sequence_id"]] = decision
    return rows, resolved


def update_review_page(dataset_dir, removed_sequence_ids):
    """Update the embedded review page after rejected sequences are removed."""
    page_path = Path(dataset_dir) / REVIEW_PAGE_FILENAME
    if not page_path.is_file():
        raise ValueError("review_page_missing")
    text = page_path.read_text(encoding="utf-8")
    match = REVIEW_DATA_PATTERN.search(text)
    if match is None:
        raise ValueError("review_page_data_missing")
    try:
        payload = json.loads(match.group(2))
    except json.JSONDecodeError as error:
        raise ValueError("review_page_data_invalid") from error
    removed = set(removed_sequence_ids)
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"),
                                                       list):
        raise ValueError("review_page_data_invalid")
    for source in payload["sources"]:
        if not isinstance(source, dict) or not isinstance(
                source.get("sequences"), list):
            raise ValueError("review_page_data_invalid")
        source["sequences"] = [
            sequence for sequence in source["sequences"]
            if isinstance(sequence, dict)
            and sequence.get("sequence_id") not in removed
        ]
    replacement = (match.group(1) + json_for_script(payload) + match.group(3))
    updated = text[:match.start()] + replacement + text[match.end():]
    atomic_bytes(page_path, updated.encode("utf-8"))


def sequence_directory(dataset_dir, relative_path):
    root = Path(dataset_dir).resolve()
    directory = (root / relative_path).resolve()
    if directory == root or root not in directory.parents:
        raise ValueError("sequence_path_invalid: " + relative_path)
    if not directory.is_dir():
        raise ValueError("sequence_directory_missing: " + relative_path)
    return directory


def apply_review_decisions(dataset_dir, source_id, decisions):
    """Delete rejected sequences for one source and update index/review page."""
    dataset_dir = Path(dataset_dir).resolve()
    if not dataset_dir.is_dir():
        raise ValueError("dataset_directory_missing")
    index = load_dataset_index(dataset_dir)
    rows, resolved = validate_source_decisions(index, source_id, decisions)
    rejected = [row for row in rows
                if resolved[row["sequence_id"]] == "reject"]
    rejected_ids = [row["sequence_id"] for row in rejected]
    if not rejected:
        record_reviews(
            dataset_dir, dataset_id=index["dataset_id"], source_id=source_id,
            decisions=decisions)
        return {"removed_sequences": [], "remaining_sequences":
                index["counts"]["sequences"], "counts": dict(index["counts"])}

    targets = []
    for row in rejected:
        directory = sequence_directory(dataset_dir, row["relative_path"])
        targets.append((row, directory))
    for _row, directory in targets:
        shutil.rmtree(directory)

    rejected_paths = {row["relative_path"] for row in rejected}
    rejected_id_set = set(rejected_ids)
    kept = [row for row in index["sequences"]
            if row["sequence_id"] not in rejected_id_set]
    index["sequences"] = kept
    index["counts"] = {
        "sources": len(index["sources"]),
        "sequences": len(kept),
        "frames": sum(row["frames"] for row in kept),
    }
    write_index_atomic(dataset_dir, index)

    source_directories = {
        str(Path(relative).parent) for relative in rejected_paths
    }
    remaining_paths = {row["relative_path"] for row in kept}
    for relative in sorted(source_directories):
        if relative in ("", ".") or any(
                path.startswith(relative + "/") for path in remaining_paths):
            continue
        directory = (dataset_dir / relative).resolve()
        if dataset_dir not in directory.parents:
            continue
        if directory.is_dir() and not any(directory.iterdir()):
            try:
                directory.rmdir()
            except OSError:
                pass
    update_review_page(dataset_dir, rejected_ids)
    record_reviews(
        dataset_dir, dataset_id=index["dataset_id"], source_id=source_id,
        decisions=decisions)
    return {"removed_sequences": rejected_ids,
            "remaining_sequences": index["counts"]["sequences"],
            "counts": dict(index["counts"])}


class ReviewState:
    def __init__(self, dataset_dir):
        self.dataset_dir = Path(dataset_dir).resolve()
        if not self.dataset_dir.is_dir():
            raise ValueError("dataset_directory_missing")
        self.lock = threading.Lock()
        self.index = load_dataset_index(self.dataset_dir)
        if not (self.dataset_dir / REVIEW_PAGE_FILENAME).is_file():
            raise ValueError("review_page_missing")
        self.processed_sources = {
            source["source_id"] for source in self.index["sources"]
            if not any(row["source_id"] == source["source_id"]
                       for row in self.index["sequences"])
        }
        self.removed_sequences = []

    def pending_sources(self):
        return [source["source_id"] for source in self.index["sources"]
                if source["source_id"] not in self.processed_sources]

    def complete(self):
        return not self.pending_sources()

    def process(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("invalid_review_payload")
        with self.lock:
            if payload.get("dataset_id") != self.index["dataset_id"]:
                raise ValueError("dataset_id_mismatch")
            source_id = payload.get("video_id")
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("invalid_video_id")
            decisions = payload.get("decisions")
            if not isinstance(decisions, list):
                raise ValueError("invalid_review_decisions")
            if source_id in self.processed_sources:
                return {"ok": True, "already_processed": True,
                        "video_id": source_id,
                        "removed_sequences": [],
                        "remaining_sequences":
                            self.index["counts"]["sequences"],
                        "complete": self.complete()}
            result = apply_review_decisions(
                self.dataset_dir, source_id, decisions)
            self.index = load_dataset_index(self.dataset_dir)
            self.processed_sources.add(source_id)
            self.removed_sequences.extend(result["removed_sequences"])
            return {"ok": True, "video_id": source_id,
                    "removed_sequences": result["removed_sequences"],
                    "remaining_sequences": result["remaining_sequences"],
                    "counts": result["counts"],
                    "complete": self.complete()}


class ReviewRequestHandler(SimpleHTTPRequestHandler):
    server_version = "NavFoundryScene2DataReview/1"

    def log_message(self, format, *args):
        return

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, HEAD, OPTIONS, POST")
        self.send_header("Access-Control-Allow-Headers", "*")
        path = self.path.split("?", 1)[0]
        if (path in {"", "/", "/" + REVIEW_PAGE_FILENAME, "/api/process"}
                or path.endswith((".html", ".json"))):
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "public, max-age=3600")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def send_payload(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def send_json(self, status, payload):
        self.send_payload(
            status, "application/json; charset=utf-8",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def review_page_bytes(self):
        page_path = (self.server.review_state.dataset_dir
                     / REVIEW_PAGE_FILENAME)
        try:
            text = page_path.read_text(encoding="utf-8")
        except OSError:
            return None
        return inject_review_bridge(text).encode("utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"", "/", "/" + REVIEW_PAGE_FILENAME}:
            payload = self.review_page_bytes()
            if payload is None:
                self.send_json(404, {"error": "review_page_missing"})
                return
            self.send_payload(200, "text/html; charset=utf-8", payload)
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_HEAD(self):
        path = urlsplit(self.path).path
        if path in {"", "/", "/" + REVIEW_PAGE_FILENAME}:
            payload = self.review_page_bytes()
            if payload is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_HEAD()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != "/api/process":
            self.send_json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_REQUEST_BYTES:
            self.send_json(413, {"error": "request_too_large"})
            return
        try:
            payload = json.loads(
                self.rfile.read(length).decode("utf-8") or "{}")
            result = self.server.review_state.process(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_json(400, {"error": "invalid_json"})
            return
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        except OSError as error:
            self.send_json(500, {"error": type(error).__name__})
            return
        self.send_json(200, result)
        if result.get("complete"):
            threading.Thread(
                target=self.server.shutdown, daemon=True).start()


class ReviewHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, review_state, directory):
        self.review_state = review_state
        self.review_directory = Path(directory)
        handler = partial(
            ReviewRequestHandler, directory=str(self.review_directory))
        super().__init__(address, handler)


def create_server(dataset_dir, host="127.0.0.1", port=0):
    state = ReviewState(dataset_dir)
    return ReviewHTTPServer((host, int(port)), state, state.dataset_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Open the offline review page and apply its decisions to disk.")
    parser.add_argument("--dataset", required=True,
                        help="Path to the dataset directory.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true",
                        help="Print the review URL without opening a browser.")
    return parser


def summary(server, dataset_dir, interrupted=False):
    state = server.review_state
    return {
        "ok": not interrupted,
        "dataset": str(dataset_dir),
        "dataset_id": state.index["dataset_id"],
        "processed_sources": sorted(state.processed_sources),
        "removed_sequences": list(state.removed_sequences),
        "remaining_sequences": state.index["counts"]["sequences"],
        "complete": state.complete(),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    dataset_dir = Path(args.dataset).expanduser().resolve()
    server = None
    try:
        server = create_server(dataset_dir, args.host, args.port)
        state = server.review_state
        if state.complete():
            print(json.dumps(summary(server, dataset_dir), ensure_ascii=False))
            return 0
        port = server.server_address[1]
        host = args.host
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        url = "http://%s:%d/" % (host, port)
        print("Review page: " + url, flush=True)
        if not args.no_open:
            threading.Timer(0.2, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 130
        print(json.dumps(summary(server, dataset_dir), ensure_ascii=False))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    finally:
        if server is not None:
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())

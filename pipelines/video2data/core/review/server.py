"""Local review server: serve review.html and apply its decisions to disk."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from video2data.core.review.cleanup import (
    apply_review_decisions,
    load_dataset_index,
)
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_REVIEW_PAGE_FILENAME,
)

MAX_REQUEST_BYTES = 2 * 1024 * 1024

BRIDGE_SCRIPT = r'''<script>
(() => {
  const dataNode = document.getElementById("review-data");
  if (!dataNode) return;
  let datasetId = "";
  try { datasetId = JSON.parse(dataNode.textContent).dataset_id || ""; }
  catch (error) { return; }
  const decisionsKey = "zero-foundry/review:" + datasetId;
  const processedKey = "zero-foundry/review-processed:" + datasetId;
  const submitted = new Set();

  function readStored(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return fallback;
      const value = JSON.parse(raw);
      return value && typeof value === "object" ? value : fallback;
    } catch (error) { return fallback; }
  }

  function snapshot() {
    try {
      if (typeof state === "object" && state) {
        return {
          decisions: state.decisions || {},
          processed: Array.isArray(state.processed) ? state.processed : [],
        };
      }
    } catch (error) {}
    const decisions = readStored(decisionsKey, {});
    const processed = readStored(processedKey, []);
    return {
      decisions: decisions && !Array.isArray(decisions) ? decisions : {},
      processed: Array.isArray(processed) ? processed : [],
    };
  }

  async function submit(videoId, decisions) {
    if (submitted.has(videoId)) return;
    const response = await fetch("/api/process", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        dataset_id: datasetId,
        video_id: videoId,
        decisions,
      }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || ("HTTP " + response.status));
    }
    submitted.add(videoId);
  }

  document.addEventListener("click", (event) => {
    const button = event.target && event.target.closest
      ? event.target.closest("#batch-process") : null;
    if (!button || button.disabled) return;
    const before = new Set(snapshot().processed);
    setTimeout(async () => {
      const current = snapshot();
      const decisions = Object.values(current.decisions || {});
      for (const videoId of current.processed) {
        if (before.has(videoId)) continue;
        try { await submit(videoId, decisions); }
        catch (error) { window.alert("保存复核结果失败：" + error.message); }
      }
    }, 0);
  }, true);
})();
</script>'''


class ReviewState:
    def __init__(self, dataset_dir):
        self.dataset_dir = Path(dataset_dir).resolve()
        if not self.dataset_dir.is_dir():
            raise ValueError("dataset_directory_missing")
        self.lock = threading.Lock()
        self.index = load_dataset_index(self.dataset_dir)
        if not (self.dataset_dir / SEQUENCE_REVIEW_PAGE_FILENAME).is_file():
            raise ValueError("review_page_missing")
        self.processed_sources = {
            source["video_id"] for source in self.index["sources"]
            if not any(row["video_id"] == source["video_id"]
                       for row in self.index["sequences"])
        }
        self.removed_sequences = []

    def pending_sources(self):
        return [source["video_id"] for source in self.index["sources"]
                if source["video_id"] not in self.processed_sources]

    def complete(self):
        return not self.pending_sources()

    def process(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("invalid_review_payload")
        with self.lock:
            if payload.get("dataset_id") != self.index["dataset_id"]:
                raise ValueError("dataset_id_mismatch")
            video_id = payload.get("video_id")
            if not isinstance(video_id, str) or not video_id:
                raise ValueError("invalid_video_id")
            decisions = payload.get("decisions")
            if not isinstance(decisions, list):
                raise ValueError("invalid_review_decisions")
            if video_id in self.processed_sources:
                return {"ok": True, "already_processed": True,
                        "video_id": video_id,
                        "removed_sequences": [],
                        "remaining_sequences":
                            self.index["counts"]["sequences"],
                        "complete": self.complete()}
            result = apply_review_decisions(
                self.dataset_dir, video_id, decisions)
            self.index = load_dataset_index(self.dataset_dir)
            self.processed_sources.add(video_id)
            self.removed_sequences.extend(result["removed_sequences"])
            return {"ok": True, "video_id": video_id,
                    "removed_sequences": result["removed_sequences"],
                    "remaining_sequences": result["remaining_sequences"],
                    "counts": result["counts"],
                    "complete": self.complete()}


def render_review_html(html):
    marker = "</body>"
    position = html.lower().rfind(marker)
    if position < 0:
        return html + "\n" + BRIDGE_SCRIPT + "\n"
    return html[:position] + BRIDGE_SCRIPT + "\n" + html[position:]


class ReviewRequestHandler(BaseHTTPRequestHandler):
    server_version = "ZeroFoundryReview/1"

    def log_message(self, format, *args):
        return

    def send_payload(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def send_json(self, status, payload):
        self.send_payload(
            status, "application/json; charset=utf-8",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"", "/", "/" + SEQUENCE_REVIEW_PAGE_FILENAME}:
            page_path = (self.server.review_state.dataset_dir
                         / SEQUENCE_REVIEW_PAGE_FILENAME)
            try:
                html = page_path.read_text(encoding="utf-8")
            except OSError:
                self.send_json(404, {"error": "review_page_missing"})
                return
            self.send_payload(
                200, "text/html; charset=utf-8",
                render_review_html(html).encode("utf-8"))
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_json(404, {"error": "not_found"})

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

    def __init__(self, address, review_state):
        super().__init__(address, ReviewRequestHandler)
        self.review_state = review_state


def create_server(dataset_dir, host="127.0.0.1", port=0):
    state = ReviewState(dataset_dir)
    server = ReviewHTTPServer((host, int(port)), state)
    return server

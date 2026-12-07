"""Loopback review UI; reuses the existing allowlisted Range media server."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import uuid

from video2data.common.lineage.client import query_run
from video2data.common.storage.local import read_json, safe_child
from video2data.review_server import Handler as PublishedMediaHandler
from video2data.multisource.generated_video import NAMES, SKIPPED, read_rows, save_human_review


class Handler(PublishedMediaHandler):
    def selected(self, query):
        value = query.get("run_id", [None])[0] or read_json(self.root / "latest.json")["run_id"]
        return str(uuid.UUID(value))

    def reviews(self, run_id):
        records = [read_json(p) for p in (self.root / "reviews" / run_id).glob("*.json")]
        return sorted(records, key=lambda x: x["created_at"])

    def do_GET(self):
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                return self.payload(Path(__file__).with_name("generated_review.html").read_text(), "text/html")
            if parsed.path == "/api/catalog":
                rid = self.selected(query)
                folder, rows = read_rows(self.root, rid)
                run = self.root / "runs" / rid
                return self.payload({"run_id": rid, "samples": rows,
                    "manifest": read_json(folder / "dataset_manifest.json"),
                    "quality": read_json(folder / "quality_report.json"),
                    "history": read_json(run / "stage_history.json"),
                    "verification": read_json(run / "reports/verification.json"),
                    "state": read_json(run / "state.json"), "reviews": self.reviews(rid),
                    "stage_names": NAMES, "not_executed": SKIPPED})
            if parsed.path == "/api/trace":
                rid = self.selected(query)
                folder, rows = read_rows(self.root, rid)
                row = next(r for r in rows if r["sample_id"] == query["sample_id"][0])
                index = int(query.get("frame", ["0"])[0])
                mapping = [json.loads(s) for s in safe_child(folder, row["mapping"]).read_text().splitlines()]
                if not 0 <= index < len(mapping):
                    raise ValueError("frame_out_of_range")
                return self.payload({"run_id": rid, "frame": mapping[index], "sample_id": row["sample_id"],
                    "asset_id": row["asset_id"], "source_copy": row["path"], "origin_uri": row["origin_uri"],
                    "video_sha256": row["sha256"], "prompt_id": row.get("prompt_id"),
                    "generation_id": row["generation_id"], "source_record_sha256": row["source_record_sha256"],
                    "generation_config": row["generation_config"], "seed": row["spec"]["seed"],
                    "instruction": row["instruction"], "video_prompt": row["video_prompt"],
                    "operator_version": read_json(folder / "dataset_manifest.json")["operator_version"],
                    "code_sha256": read_json(folder / "dataset_manifest.json")["code_sha256"],
                    "generation_code_version": row["generation_code_version"],
                    "model_weight_hash": row["model_weight_hash"], "training_eligible": False})
            if parsed.path == "/api/lineage":
                rid = self.selected(query)
                run = self.root / "runs" / rid
                config = read_json(run / "config.json")
                ids = [r["run_id"] for r in read_json(run / "stage_history.json")] + [rid]
                try:
                    result = [query_run(config["endpoint"], value) for value in ids]
                    return self.payload({"status": "live", "runs": result})
                except Exception:
                    return self.payload({"status": "unavailable", "message": "当前无法连接 Marquez；文件仍保留，不代表血缘验证成功"})
            if parsed.path == "/api/verification":
                rid = self.selected(query)
                return self.payload(read_json(self.root / "runs" / rid / "reports/verification.json"))
            return super().do_GET()
        except (OSError, ValueError, KeyError, StopIteration):
            self.send_error(404)

    def do_POST(self):
        parsed = urlsplit(self.path)
        if parsed.path != "/api/reviews":
            return self.send_error(404)
        # Loopback-only UI, no CORS. Reject cross-origin browser writes.
        host = self.headers.get("Host", "")
        hostname = urlsplit("http://" + host).hostname
        if hostname not in {"127.0.0.1", "localhost", "::1"}:
            return self.send_error(403)
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + host, "https://" + host}:
            return self.send_error(403)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise ValueError("invalid_length")
            payload = json.loads(self.rfile.read(length))
            rid = str(uuid.UUID(payload.pop("run_id")))
            return self.payload(save_human_review(self.root, rid, payload))
        except (ValueError, KeyError, OSError) as exc:
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)[:120]}, ensure_ascii=False).encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--port", type=int, default=18112)
    args = p.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, root=Path(args.root).resolve())).serve_forever()


if __name__ == "__main__":
    main()

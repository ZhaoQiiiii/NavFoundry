"""Loopback-only review server for sequence dataset packages.

Static pages and arrays stay package-relative. v2 packages expose the root
overview plus per-source ``/api/videos/video_<sha>/...`` scopes; v1 packages
keep the original ``/api/...`` review. Depth/RGB frames are rendered on demand;
evidence media is served with Range support; POSTs append decisions only under
the same-origin requirement.
"""

import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from video2data.common.storage.local import read_json, safe_child
from video2data.managed_publication import append_managed_review, load_managed_dataset
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    DERIVED_STAGES,
    STAGE_ORDER,
)

ALL_STAGES = STAGE_ORDER + DERIVED_STAGES
REMOVED_STAGES = frozenset(
    {"duplicates", "caption", "semantic_gate", "segments", "publish"})
SOURCE_ROUTE = re.compile(
    r"^/api/videos/(video_[0-9a-f]{64})/"
    r"(dataset|reports|frame|trajectory|decisions)$")


def review_clip(dataset, clip_id):
    return next((row for row in dataset["data"]["clips"]
                 if row["clip_id"] == clip_id), None)


def frame_png(bundle_dir, clip_id, index, kind, video_id=None):
    """Render one package frame as PNG; nothing is written into the package."""
    dataset = load_managed_dataset(bundle_dir, video_id)
    data = dataset["data"]
    clip = review_clip(dataset, clip_id)
    if clip is None:
        raise ValueError("unknown_clip")
    if not 0 <= index < clip["frames"]:
        raise ValueError("frame_out_of_range")
    root = Path(bundle_dir) / data["root"]
    if kind == "depth":
        depth = np.load(safe_child(root, clip["files"]["depth"]),
                        mmap_mode="r")
        values = np.clip(np.nan_to_num(
            np.asarray(depth[index], dtype=np.float64) / 20.0, nan=0.0),
            0.0, 1.0)
        image = (values * 255.0).astype(np.uint8)
    elif kind == "color":
        if not clip["files"].get("rgb"):
            raise ValueError("color_not_available")
        color = np.load(safe_child(root, clip["files"]["rgb"]), mmap_mode="r")
        image = np.asarray(color[index])[..., ::-1]
    else:
        raise ValueError("invalid_frame_kind")
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("frame_encode_failed")
    return buffer.tobytes()


def trajectory_payload(bundle_dir, clip_id, video_id=None):
    dataset = load_managed_dataset(bundle_dir, video_id)
    data = dataset["data"]
    clip = review_clip(dataset, clip_id)
    if clip is None:
        raise ValueError("unknown_clip")
    root = Path(bundle_dir) / data["root"]
    with np.load(safe_child(root, clip["files"]["trajectory"]),
                 allow_pickle=False) as trajectory:
        meta = read_json(safe_child(root, clip["files"]["meta"]))
        timestamps = np.load(safe_child(root, clip["files"]["timestamps"]))
        positions = np.asarray(trajectory["p"])
        quaternions = np.asarray(trajectory["q"])
        camera_to_world = np.tile(np.eye(4), (len(positions), 1, 1))
        camera_to_world[:, :3, :3] = Rotation.from_quat(
            quaternions[:, [1, 2, 3, 0]]).as_matrix()
        camera_to_world[:, :3, 3] = positions
        payload = {"clip_id": clip_id,
                   "camera_to_world": camera_to_world.tolist(),
                   "timestamps": timestamps.tolist(),
                   "source_frame_indices":
                       trajectory["source_frame_indices"].tolist(),
                   "pose_subject": meta.get("pose_subject"),
                   "state_frame": meta.get("state_frame"),
                   "coordinate_domain": meta.get("coordinate_domain")}
        if "intrinsics" in trajectory.files:
            payload["intrinsics"] = trajectory["intrinsics"].tolist()
    return payload


def report_payload(bundle_dir, video_id, stage):
    if stage in REMOVED_STAGES:
        raise ValueError("unknown_stage")
    if stage not in ALL_STAGES:
        raise ValueError("invalid_stage")
    dataset = load_managed_dataset(bundle_dir, video_id)
    report = (dataset.get("reports") or {}).get(stage)
    if report is None:
        raise ValueError("report_not_available")
    return report


def dataset_payload(bundle_dir, video_id):
    dataset = load_managed_dataset(bundle_dir, video_id)
    payload = {"manifest": dataset["manifest"], "data": dataset["data"],
               "summary": dataset["summary"],
               "decisions": dataset["decisions"]}
    if "duplicates" in dataset:
        payload["duplicates"] = dataset["duplicates"]
    return payload


def handler(bundle_dir):
    bundle_dir = Path(bundle_dir)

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

        def send_bytes(self, payload, content_type, status=200, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)

        def send_file(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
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
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; script-src 'self'; "
                                 "style-src 'self'; connect-src 'self'; "
                                 "img-src 'self' data: blob:; media-src 'self'; "
                                 "frame-ancestors 'none'")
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

        def package_file(self, relative):
            dataset = load_managed_dataset(bundle_dir)
            listed = {row["path"] for row in dataset["manifest"]["files"]}
            if relative not in listed:
                raise ValueError("file_not_listed")
            return safe_child(bundle_dir, relative)

        def default_page(self):
            dataset = load_managed_dataset(bundle_dir)
            listed = {row["path"] for row in dataset["manifest"]["files"]}
            return "index.html" if "index.html" in listed \
                else "review/index.html"

        def media_file(self, query):
            relative = query["path"][0]
            dataset = load_managed_dataset(bundle_dir)
            listed = {row["path"] for row in dataset["manifest"]["files"]}
            if relative not in listed:
                raise ValueError("file_not_listed")
            if (dataset.get("data") or {}).get("root") == ".":
                scope = query.get("video", [""])[0]
                if relative.startswith("video_"):
                    expected = "video_" + scope.removeprefix("video_")
                    if not scope or not relative.startswith(expected + "/"):
                        raise ValueError("media_outside_scope")
            return safe_child(bundle_dir, relative)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                if ".." in Path(url.path).parts:
                    raise ValueError("invalid_path")
                if url.path in {"/", "/index.html"}:
                    return self.send_file(self.package_file(self.default_page()))
                if url.path == "/review/index.html":
                    return self.send_file(self.package_file("review/index.html"))
                if url.path.startswith("/review/assets/"):
                    return self.send_file(self.package_file(
                        url.path.removeprefix("/")))
                if url.path.startswith("/assets/"):
                    return self.send_file(self.package_file(
                        url.path.removeprefix("/")))
                if url.path.endswith("/review/index.html") \
                        and url.path.startswith("/video_"):
                    return self.send_file(self.package_file(
                        url.path.removeprefix("/")))
                source = SOURCE_ROUTE.fullmatch(url.path)
                if source:
                    video_id = source.group(1).removeprefix("video_")
                    action = source.group(2)
                    if action == "dataset":
                        return self.reply(200, dataset_payload(
                            bundle_dir, video_id))
                    if action == "reports":
                        stage = query.get("stage", [""])[0]
                        if stage in REMOVED_STAGES:
                            return self.reply(404, {"error": "unknown_stage"})
                        return self.reply(200, report_payload(
                            bundle_dir, video_id, stage))
                    if action == "frame":
                        return self.send_bytes(
                            frame_png(bundle_dir, query["clip_id"][0],
                                      int(query["index"][0]),
                                      query.get("kind", ["depth"])[0],
                                      video_id),
                            "image/png", extra={"Cache-Control": "no-store"})
                    if action == "trajectory":
                        return self.reply(200, trajectory_payload(
                            bundle_dir, query["clip_id"][0], video_id))
                    if action == "decisions":
                        return self.reply(200, {"decisions": load_managed_dataset(
                            bundle_dir, video_id)["decisions"]})
                if url.path == "/api/dataset":
                    return self.reply(200, dataset_payload(bundle_dir, None))
                if url.path == "/api/reports":
                    stage = query.get("stage", [""])[0]
                    if stage in REMOVED_STAGES:
                        return self.reply(404, {"error": "unknown_stage"})
                    return self.reply(200, report_payload(
                        bundle_dir, None, stage))
                if url.path == "/api/frame":
                    return self.send_bytes(
                        frame_png(bundle_dir, query["clip_id"][0],
                                  int(query["index"][0]),
                                  query.get("kind", ["depth"])[0]),
                        "image/png", extra={"Cache-Control": "no-store"})
                if url.path == "/api/trajectory":
                    return self.reply(200, trajectory_payload(
                        bundle_dir, query["clip_id"][0]))
                if url.path == "/api/decisions":
                    return self.reply(200, {"decisions": load_managed_dataset(
                        bundle_dir)["decisions"]})
                if url.path == "/media":
                    return self.send_file(self.media_file(query))
                return self.reply(404, {"error": "not_found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError:
                self.reply(404, {"error": "file_not_found"})
            except (ValueError, KeyError, IndexError, TypeError) as error:
                self.reply(400, {"error": str(error) or "invalid_request"})

        def do_POST(self):
            try:
                origin = urlsplit(self.headers.get("Origin", ""))
                if (self.headers.get("X-Review-Request") != "1"
                        or origin.netloc != self.headers.get("Host")
                        or origin.scheme != "http"):
                    self.reply(403, {"error": "same_origin_required"})
                    return
                source = SOURCE_ROUTE.fullmatch(urlsplit(self.path).path)
                video_id = None
                if source and source.group(2) == "decisions":
                    video_id = source.group(1).removeprefix("video_")
                elif self.path != "/api/decisions":
                    self.reply(403, {"error": "same_origin_required"})
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 16384:
                    raise ValueError("invalid_body")
                record = json.loads(self.rfile.read(size))
                if not isinstance(record, dict):
                    raise ValueError("invalid_review")
                self.reply(201, append_managed_review(
                    bundle_dir, record, video_id))
            except (ValueError, KeyError, TypeError) as error:
                self.reply(400, {"error": str(error) or "invalid_review"})

    return Handler


def make_server(bundle_dir, port=0):
    """Create the loopback server; port 0 lets callers discover an ephemeral port."""
    return ThreadingHTTPServer(("127.0.0.1", port), handler(bundle_dir))


def serve_dataset(bundle_dir, port):
    make_server(bundle_dir, port).serve_forever()

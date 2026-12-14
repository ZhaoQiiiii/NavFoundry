"""Sequence package review: move-safe reads, display-only depth, saved pose."""

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video2data.common.storage.local import inventory, read_json
from video2data.managed_publication import (
    append_managed_review,
    load_managed_dataset,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)

SHA = "a" * 64


def make_clip(video_id=SHA, start=4):
    indices = np.arange(start, start + 3, dtype=np.int64)
    count = len(indices)
    times = indices.astype(np.float64) / 10.0
    rotations = Rotation.from_euler(
        "xyz", [[0.3, -0.2, 0.1], [0.1, 0.4, -0.3], [-0.2, 0.05, 0.5]]
    ).as_matrix()
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = [[1.1, 2.2, 3.3], [-4.5, 5.6, -6.7], [7.8, -8.9, 9.0]]
    depth = np.full((count, 4, 5), 30.0, dtype=np.float32)
    depth[0, 0, 0] = np.nan
    return {
        "video_id": video_id,
        "sample_id": "video_" + video_id[:1],
        "source_frame_range": [start, start + 3],
        "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1",
        "timestamps": times,
        "camera_to_world": poses,
        "source_frame_indices": indices,
        "depth": depth,
        "valid": np.isfinite(depth) & (depth > 0),
        "scale_status": "predicted_metric",
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
    }


def review_resources(tmp_path):
    resources = {}
    for relative, content in (
            ("review/index.html", "<!doctype html><title>review</title>"),
            ("review/assets/dataset_review.js", "// js"),
            ("review/assets/dataset_review.css", "/* css */")):
        path = tmp_path / "resources" / relative.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        resources[relative] = path
    return resources


def production_review_resources():
    from video2data.web.backend.resources import asset_path, page_path
    return {"review/index.html": page_path("dataset_review.html"),
            "review/assets/dataset_review.js": asset_path("dataset_review.js"),
            "review/assets/dataset_review.css": asset_path("dataset_review.css")}


def build_package(tmp_path):
    clip = make_clip()
    payload = {
        "batch": {"batch_id": "batch_1", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "none"},
        "sources": [{"sample_id": "video_1", "path": "/input/a.mp4",
                     "sha256": SHA}],
        "clips": [clip],
        "processing_complete": True,
        "reports": {"run_id": "run_1", "elapsed_seconds": 2.0,
                    "inputs": [{"sample_id": "video_1",
                                "source": {"sha256": SHA,
                                           "origin_name": "a.mp4"},
                                "status": "succeeded", "reasons": [],
                                "stages": {name: {"execution": "succeeded"}
                                           for name in STAGE_ORDER}}],
                    "stages": {name: {"execution": "succeeded"}
                               for name in STAGE_ORDER},
                    "sampling": {}, "evidence": [],
                    "geometry_rejections": [], "segment_rejections": []},
    }
    result = export_sequence_dataset(
        payload, tmp_path / "output", {"export_color": False},
        review_resources(tmp_path))
    bundle = Path(result["dataset_dir"])
    index = read_json(bundle / "sequences/dataset.json")
    return bundle, index["sequences"][0], clip


def start_server(root):
    from video2data.web.backend.dataset_review import make_server
    server = make_server(root)
    from threading import Thread
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def fetch(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def test_sequence_review_loads_after_move(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    moved = tmp_path / "relocated" / "dataset"
    moved.parent.mkdir()
    shutil.move(str(bundle), str(moved))
    shutil.rmtree(tmp_path / "output", ignore_errors=True)

    dataset = load_managed_dataset(moved)

    assert dataset["data"]["kind"] == "sequence"
    assert dataset["data"]["root"] == "sequences"
    assert dataset["data"]["counts"]["sequences"] == 1
    clip = dataset["data"]["clips"][0]
    assert clip["clip_id"] == row["sequence_id"]
    assert clip["sample_ids"] == []
    assert clip["sample_derivation_available"] is False
    assert clip["files"]["depth"] == row["files"]["depth"]
    assert dataset["summary"]["sequence_counts"]["sequences"] == 1
    assert dataset["decisions"] == []


def test_sequence_depth_preview_normalizes_only_display(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    depth_path = bundle / "sequences" / row["files"]["depth"]
    before = depth_path.read_bytes()
    server, base = start_server(bundle)
    try:
        status, headers, body = fetch(
            f"{base}/api/frame?clip_id={row['sequence_id']}&index=0&kind=depth")
        assert status == 200
        assert headers["Content-Type"].startswith("image/png")
        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8),
                             cv2.IMREAD_UNCHANGED)
        assert image.shape == (4, 5)
        assert image[0, 0] == 0
        assert image[3, 4] == 255
    finally:
        server.shutdown()
        server.server_close()
    assert depth_path.read_bytes() == before
    assert list(bundle.rglob("*.png")) == []


def test_sequence_trajectory_uses_saved_pose(tmp_path):
    bundle, row, clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(
            f"{base}/api/trajectory?clip_id={row['sequence_id']}")
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()
    payload = json.loads(body)
    np.testing.assert_allclose(payload["camera_to_world"],
                               clip["camera_to_world"], atol=1e-8, rtol=0)
    assert payload["pose_subject"] == "camera"
    assert payload["state_frame"] == "estimated_world"
    assert payload["coordinate_domain"] == "domain_1"
    assert "intrinsics" not in payload
    np.testing.assert_array_equal(payload["source_frame_indices"], [4, 5, 6])


def test_sequence_sample_api_returns_409(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(
            f"{base}/api/sample?clip_id={row['sequence_id']}&sample_id=x")
    finally:
        server.shutdown()
        server.server_close()
    assert status == 409
    assert json.loads(body)["error"] == "sample_derivation_not_available"


def test_sequence_dataset_api_exposes_data_view(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(f"{base}/api/dataset")
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    response = json.loads(body)
    assert "training" not in response
    data = response["data"]
    assert data["kind"] == "sequence"
    assert data["root"] == "sequences"
    assert data["counts"]["sequences"] == 1
    assert data["clips"][0]["clip_id"] == row["sequence_id"]
    assert data["clips"][0]["sample_ids"] == []
    assert response["summary"]["sequence_counts"]["frames"] == 3


def test_sequence_decisions_do_not_change_frozen_hashes(tmp_path):
    bundle, row, _clip = build_package(tmp_path)

    def frozen():
        return {entry["path"]: entry["sha256"] for entry in inventory(bundle)
                if entry["path"] not in {"review/decisions.jsonl",
                                         "review/.review.lock"}}

    before = frozen()
    record = append_managed_review(bundle, {
        "request_id": "req_1",
        "dataset_id": read_json(bundle / "manifest.json")["dataset_id"],
        "target_kind": "clip", "clip_id": row["sequence_id"],
        "decision": "keep", "reviewer": "tester", "comment": ""})
    assert record["target_kind"] == "clip"
    assert frozen() == before
    decisions = [json.loads(line) for line in
                 (bundle / "review/decisions.jsonl").read_text().splitlines()
                 if line.strip()]
    assert len(decisions) == 1
    assert decisions[0]["clip_id"] == row["sequence_id"]
    assert verify_sequence_dataset(bundle)["passed"] is True


def test_unknown_sequence_or_sample_decision_is_rejected(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    dataset_id = read_json(bundle / "manifest.json")["dataset_id"]
    base = {"request_id": "req_bad", "dataset_id": dataset_id,
            "target_kind": "clip", "clip_id": row["sequence_id"],
            "decision": "keep", "reviewer": "tester", "comment": ""}
    with pytest.raises(ValueError, match="unknown_clip"):
        append_managed_review(
            bundle, {**base, "clip_id": "sequence_" + "f" * 24})
    with pytest.raises(ValueError, match="sample_derivation_not_available"):
        append_managed_review(
            bundle, {**base, "target_kind": "sample", "sample_id": "x"})
    with pytest.raises(ValueError, match="unknown_report_range"):
        append_managed_review(
            bundle, {**base, "target_kind": "report_range",
                     "video_id": SHA, "range_id": "window_missing"})
    with pytest.raises(ValueError, match="unknown_video"):
        append_managed_review(
            bundle, {**base, "target_kind": "report_range",
                     "video_id": "b" * 64, "range_id": "window_1"})
    assert not (bundle / "review/decisions.jsonl").read_text().strip()


def test_review_revalidates_changed_sequence_file(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    load_managed_dataset(bundle)
    depth = bundle / "sequences" / row["files"]["depth"]
    depth.write_bytes(depth.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        load_managed_dataset(bundle)


def build_two_video_package(tmp_path):
    other = "b" * 64
    clips = [make_clip(SHA, 4), make_clip(other, 8)]
    sources = [{"sample_id": "video_a", "path": "/input/a.mp4",
                "sha256": SHA},
               {"sample_id": "video_b", "path": "/input/b.mp4",
                "sha256": other}]
    inputs = [{"sample_id": row["sample_id"],
               "source": {"sha256": row["sha256"],
                          "origin_name": row["sample_id"] + ".mp4"},
               "status": "succeeded", "reasons": [],
               "stages": {name: {"execution": "succeeded"}
                          for name in STAGE_ORDER}}
              for row in sources]
    payload = {
        "batch": {"batch_id": "batch_2", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "none"},
        "sources": sources, "clips": clips, "processing_complete": True,
        "reports": {"run_id": "run_2", "elapsed_seconds": 2.0,
                    "inputs": inputs,
                    "stages": {name: {"execution": "succeeded"}
                               for name in STAGE_ORDER},
                    "sampling": {}, "evidence": [],
                    "geometry_rejections": [], "segment_rejections": []},
    }
    result = export_sequence_dataset(
        payload, tmp_path / "output_two", {"export_color": False},
        production_review_resources())
    return Path(result["dataset_dir"])


def test_sequence_browser_fixture_uses_real_review_page(tmp_path):
    bundle = build_two_video_package(tmp_path)
    page = (bundle / "review/index.html").read_text(encoding="utf-8")
    assert 'id="dataset-meta"' in page
    assert "/review/assets/dataset_review.js" in page


def test_sequence_browser_acceptance(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available; browser acceptance not executed")
    script = Path(__file__).with_name("managed_review_browser.cjs")
    subprocess.run([node, "--check", str(script)], check=True)
    chrome = (shutil.which("google-chrome") or shutil.which("chromium")
              or shutil.which("chromium-browser"))
    if not chrome:
        pytest.skip("chrome not available; browser acceptance not executed")
    probe = subprocess.run([node, "-e", "require('playwright')"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("playwright node module not installed; "
                    "browser acceptance not executed")
    bundle = build_two_video_package(tmp_path)
    server, base = start_server(bundle)
    out = tmp_path / "browser"
    try:
        completed = subprocess.run(
            [node, str(script), base, str(out), "sequence"],
            capture_output=True, text=True, timeout=180)
    finally:
        server.shutdown()
        server.server_close()
    assert completed.returncode == 0, completed.stderr
    verification = json.loads((out / "verification.json").read_text())
    assert verification["passed"] is True
    assert verification["kind"] == "sequence"
    assert verification["sample_requests"] == 0

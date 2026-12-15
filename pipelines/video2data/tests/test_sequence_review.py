"""Sequence package review: move-safe reads, display-only depth, saved pose."""

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video2data.common.storage.local import atomic_json, inventory, read_json, sha256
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
    paths = {
        "index_template": ("dataset_index.html",
                           "<!doctype html><script type=\"application/json\" "
                           "id=\"overview-data\">__OVERVIEW__</script>"),
        "review_template": ("dataset_review.html",
                            "<!doctype html><body data-api-prefix=\""
                            "__API_PREFIX__\"><script src=\"../../assets/"
                            "dataset_review.js\"></script>"),
    }
    for key, (name, content) in paths.items():
        path = tmp_path / "resources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        resources[key] = path
    resources["assets"] = {}
    for name, content in (
            ("dataset_index.js", "// overview"),
            ("dataset_review.js", "// js"),
            ("dataset_review.css", "/* css */")):
        path = tmp_path / "resources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        resources["assets"][name] = path
    return resources


def production_review_resources():
    from video2data.web.backend.resources import asset_path, page_path
    return {"index_template": page_path("dataset_index.html"),
            "review_template": page_path("dataset_review.html"),
            "assets": {
                "dataset_index.js": asset_path("dataset_index.js"),
                "dataset_review.js": asset_path("dataset_review.js"),
                "dataset_review.css": asset_path("dataset_review.css"),
            }}


def build_package(tmp_path):
    clip = make_clip()
    preview = tmp_path / "preview.mp4"
    preview.write_bytes(b"preview-bytes")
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
                    "sampling": {},
                    "evidence": [{"video_id": SHA, "range_id": "window_1",
                                  "kind": "preview", "source_path": str(preview),
                                  "source_frame_range": [4, 7]}],
                    "geometry_rejections": [], "segment_rejections": []},
    }
    result = export_sequence_dataset(
        payload, tmp_path / "output", {"export_color": False},
        review_resources(tmp_path))
    bundle = Path(result["dataset_dir"])
    index = read_json(bundle / "dataset.json")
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

    dataset = load_managed_dataset(moved, SHA)

    assert dataset["data"]["kind"] == "sequence"
    assert dataset["data"]["root"] == "."
    assert dataset["data"]["counts"]["sequences"] == 1
    clip = dataset["data"]["clips"][0]
    assert clip["clip_id"] == row["sequence_id"]
    assert clip["files"]["depth"] == row["files"]["depth"]
    assert dataset["summary"]["sequence_counts"]["sequences"] == 1
    assert dataset["decisions"] == []


def test_sequence_depth_preview_normalizes_only_display(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    depth_path = bundle / row["files"]["depth"]
    before = depth_path.read_bytes()
    server, base = start_server(bundle)
    try:
        status, headers, body = fetch(
            f"{base}/api/videos/video_{SHA}/frame?clip_id={row['sequence_id']}&index=0&kind=depth")
        assert status == 200
        assert headers["Content-Type"].startswith("image/png")
        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8),
                             cv2.IMREAD_UNCHANGED)
        assert image.shape == (4, 5)
        assert image[0, 0] == 0
        assert image[3, 4] == 255
        status, _, _ = fetch(
            f"{base}/api/videos/video_{SHA}/frame?clip_id={row['sequence_id']}&index=999&kind=depth")
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()
    assert depth_path.read_bytes() == before
    assert list(bundle.rglob("*.png")) == []


def test_preview_mp4_supports_range(tmp_path):
    bundle, _row, _clip = build_package(tmp_path)
    relative = f"video_{SHA}/reports/evidence/video_{SHA}/window_1/preview.mp4"
    preview = bundle / relative
    assert preview.is_file()
    server, base = start_server(bundle)
    try:
        status, headers, body = fetch(
            f"{base}/media?path={relative}&video={SHA}", {"Range": "bytes=0-3"})
        assert status == 206
        assert headers["Content-Range"].startswith("bytes 0-3/")
        assert body == preview.read_bytes()[:4]
    finally:
        server.shutdown()
        server.server_close()


def test_no_color_still_allows_rgb_evidence_review(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    relative = f"video_{SHA}/reports/evidence/video_{SHA}/window_1/preview.mp4"
    server, base = start_server(bundle)
    try:
        status, _, _ = fetch(
            f"{base}/api/videos/video_{SHA}/frame?clip_id={row['sequence_id']}&index=0&kind=color")
        assert status == 400
        status, headers, body = fetch(f"{base}/media?path={relative}&video={SHA}")
        assert status == 200
        assert headers["Content-Type"] == "video/mp4"
        assert body
        status, _, body = fetch(f"{base}/api/videos/video_{SHA}/reports?stage=segments")
        assert status == 200
        assert json.loads(body)["evidence"][0]["path"] == relative
    finally:
        server.shutdown()
        server.server_close()


def test_sequence_trajectory_uses_saved_pose(tmp_path):
    bundle, row, clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(
            f"{base}/api/videos/video_{SHA}/trajectory?clip_id={row['sequence_id']}")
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


def test_removed_sample_route_is_404(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(
            f"{base}/api/sample?clip_id={row['sequence_id']}&sample_id=x")
    finally:
        server.shutdown()
        server.server_close()
    assert status == 404
    assert json.loads(body)["error"] == "not_found"


def test_repeated_request_id_is_idempotent(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    payload = {"request_id": "req_same",
               "dataset_id": read_json(bundle / "manifest.json")["dataset_id"],
               "target_kind": "clip", "clip_id": row["sequence_id"],
               "decision": "pending", "reviewer": "tester", "comment": ""}
    first = append_managed_review(bundle, payload, SHA)
    second = append_managed_review(bundle, payload, SHA)
    assert first["review_id"] == second["review_id"]
    lines = [line for line in
             (bundle / ("video_%s/review/decisions.jsonl" % SHA)).read_text().splitlines()
             if line.strip()]
    assert len(lines) == 1


def test_concurrent_decisions_do_not_interleave(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    dataset_id = read_json(bundle / "manifest.json")["dataset_id"]

    def submit(index):
        return append_managed_review(bundle, {
            "request_id": f"req_{index}", "dataset_id": dataset_id,
            "target_kind": "clip", "clip_id": row["sequence_id"],
            "decision": "keep", "reviewer": f"reviewer_{index}", "comment": ""}, SHA)

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(submit, range(8)))
    assert len({record["review_id"] for record in records}) == 8
    text = (bundle / ("video_%s/review/decisions.jsonl" % SHA)).read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 8
    assert text.endswith("\n")
    assert {json.loads(line)["request_id"] for line in lines} == {
        f"req_{index}" for index in range(8)}


def test_media_paths_must_be_listed_and_safe(tmp_path):
    bundle, _row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    (tmp_path / "outside.json").write_text("{}")
    try:
        status, _, _ = fetch(f"{base}/media?path=../outside.json")
        assert status == 400
        status, _, _ = fetch(f"{base}/media?path=reports/missing.json")
        assert status == 400
        status, _, _ = fetch(f"{base}/review/../manifest.json")
        assert status == 400
        status, headers, _ = fetch(f"{base}/media?path=index.html")
        assert status == 200
        assert headers["Content-Type"].startswith("text/html")
    finally:
        server.shutdown()
        server.server_close()


def test_decision_post_requires_same_origin(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    body = json.dumps({
        "request_id": "req_post",
        "dataset_id": read_json(bundle / "manifest.json")["dataset_id"],
        "target_kind": "clip", "clip_id": row["sequence_id"],
        "decision": "reject", "reviewer": "tester", "comment": ""}).encode()
    try:
        request = urllib.request.Request(
            f"{base}/api/videos/video_{SHA}/decisions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=10)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_decisions_symlink_is_rejected(tmp_path):
    bundle, _row, _clip = build_package(tmp_path)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("")
    decisions = bundle / ("video_%s/review/decisions.jsonl" % SHA)
    decisions.unlink()
    decisions.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink_not_allowed"):
        load_managed_dataset(bundle, SHA)
    assert verify_sequence_dataset(bundle)["passed"] is False


def test_report_range_cannot_cross_video(tmp_path, monkeypatch):
    import video2data.managed_publication as publication

    dataset = {
        "manifest": {"dataset_id": "dataset_" + "0" * 24},
        "clips": [{"clip_id": "sequence_" + "a" * 24, "video_id": SHA,
                   "analysis_window_id": "window_a"}],
        "sources": [{"video_id": SHA}, {"video_id": "b" * 64}],
        "data": {"kind": "sequence", "root": "sequences",
                 "clips": [{"clip_id": "sequence_" + "a" * 24,
                            "video_id": SHA,
                            "analysis_window_id": "window_a"}],
                 "sources": [{"video_id": SHA}, {"video_id": "b" * 64}]}}
    monkeypatch.setattr(publication, "load_managed_dataset",
                        lambda bundle, video_id=None: dataset)
    with pytest.raises(ValueError, match="unknown_report_range"):
        publication.append_managed_review(tmp_path, {
            "request_id": "req_cross",
            "dataset_id": "dataset_" + "0" * 24,
            "target_kind": "report_range", "video_id": "b" * 64,
            "range_id": "window_a", "decision": "keep",
            "reviewer": "tester", "comment": ""})


def test_review_rejects_old_training_bundle(tmp_path):
    bundle = tmp_path / "old"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": "zero-foundry",
        "training": {"manifest": "training/dataset.json"},
        "files": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported_dataset_format"):
        load_managed_dataset(bundle, SHA)


def test_sample_review_target_is_rejected_without_append(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    dataset_id = read_json(bundle / "manifest.json")["dataset_id"]
    with pytest.raises(ValueError, match="unsupported_review_target"):
        append_managed_review(bundle, {
            "request_id": "req_sample", "dataset_id": dataset_id,
            "target_kind": "sample", "clip_id": row["sequence_id"],
            "sample_id": "x", "decision": "keep", "reviewer": "tester",
            "comment": ""}, SHA)
    assert not (bundle / ("video_%s/review/decisions.jsonl" % SHA)).read_text().strip()


def test_existing_sequence_policy_is_read_as_provenance(tmp_path):
    bundle, _row, _clip = build_package(tmp_path)
    index_path = bundle / "dataset.json"
    index = read_json(index_path)
    index["policy"] = {"history_seconds": 0.5, "pts_tolerance_seconds": 0.04}
    atomic_json(index_path, index)
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["data"]["manifest_sha256"] = sha256(index_path)
    atomic_json(manifest_path, manifest)

    assert verify_sequence_dataset(bundle)["passed"] is True
    dataset = load_managed_dataset(bundle, SHA)
    assert dataset["data"]["index"]["policy"]["history_seconds"] == 0.5


def test_sequence_dataset_api_exposes_data_view(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(f"{base}/api/videos/video_{SHA}/dataset")
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    response = json.loads(body)
    assert "training" not in response
    data = response["data"]
    assert data["kind"] == "sequence"
    assert data["root"] == "."
    assert data["counts"]["sequences"] == 1
    assert data["clips"][0]["clip_id"] == row["sequence_id"]
    assert "sample_ids" not in data["clips"][0]
    assert "sample_derivation_available" not in data["clips"][0]
    assert response["summary"]["sequence_counts"]["frames"] == 3


def test_sequence_decisions_do_not_change_frozen_hashes(tmp_path):
    bundle, row, _clip = build_package(tmp_path)

    def frozen():
        return {entry["path"]: entry["sha256"] for entry in inventory(bundle)
                if entry["path"] not in {
                    "video_%s/review/decisions.jsonl" % SHA,
                    "video_%s/review/.review.lock" % SHA}}

    before = frozen()
    record = append_managed_review(bundle, {
        "request_id": "req_1",
        "dataset_id": read_json(bundle / "manifest.json")["dataset_id"],
        "target_kind": "clip", "clip_id": row["sequence_id"],
        "decision": "keep", "reviewer": "tester", "comment": ""}, SHA)
    assert record["target_kind"] == "clip"
    assert frozen() == before
    decisions = [json.loads(line) for line in
                 (bundle / ("video_%s/review/decisions.jsonl" % SHA)).read_text().splitlines()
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
    with pytest.raises(ValueError, match="wrong_dataset_version"):
        append_managed_review(
            bundle, {**base, "dataset_id": "dataset_" + "f" * 24}, SHA)
    with pytest.raises(ValueError, match="unknown_clip"):
        append_managed_review(
            bundle, {**base, "clip_id": "sequence_" + "f" * 24}, SHA)
    with pytest.raises(ValueError, match="unsupported_review_target"):
        append_managed_review(
            bundle, {**base, "target_kind": "sample", "sample_id": "x"}, SHA)
    with pytest.raises(ValueError, match="unknown_report_range"):
        append_managed_review(
            bundle, {**base, "target_kind": "report_range",
                     "video_id": SHA, "range_id": "window_missing"}, SHA)
    with pytest.raises(ValueError, match="wrong_video_scope"):
        append_managed_review(
            bundle, {**base, "target_kind": "report_range",
                     "video_id": "b" * 64, "range_id": "window_1"}, SHA)
    assert not (bundle / ("video_%s/review/decisions.jsonl" % SHA)).read_text().strip()


def test_review_revalidates_changed_sequence_file(tmp_path):
    bundle, row, _clip = build_package(tmp_path)
    load_managed_dataset(bundle, SHA)
    depth = bundle / row["files"]["depth"]
    depth.write_bytes(depth.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        load_managed_dataset(bundle, SHA)


def build_two_video_package(tmp_path):
    other = "b" * 64
    clips = [make_clip(SHA, 4), make_clip(other, 8)]
    sources = [{"sample_id": "video_a", "path": "/input/a.mp4",
                "sha256": SHA},
               {"sample_id": "video_b", "path": "/input/b.mp4",
                "sha256": other}]
    good = {name: {"execution": "succeeded"} for name in STAGE_ORDER}
    bad = dict(good, vipe={"execution": "failed",
                           "reason": "vipe_process_failed"})
    inputs = [
        {"sample_id": "video_a",
         "source": {"sha256": SHA, "origin_name": "video_a.mp4"},
         "status": "succeeded", "reasons": [], "stages": good},
        {"sample_id": "video_b",
         "source": {"sha256": other, "origin_name": "video_b.mp4"},
         "status": "failed", "reasons": ["vipe_process_failed"],
         "stages": bad},
    ]
    payload = {
        "batch": {"batch_id": "batch_2", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "partial"},
        "sources": sources, "clips": clips, "processing_complete": False,
        "reports": {"run_id": "run_2", "elapsed_seconds": 2.0,
                    "inputs": inputs,
                    "stages": {name: {"execution": "succeeded"}
                               for name in STAGE_ORDER},
                    "source_stages": {SHA: good, other: bad},
                    "source_rejections": {
                        SHA: [], other: ["vipe_process_failed"]},
                    "sampling": {}, "evidence": [],
                    "geometry_rejections": [], "segment_rejections": []},
    }
    result = export_sequence_dataset(
        payload, tmp_path / "output_two", {"export_color": False},
        production_review_resources())
    return Path(result["dataset_dir"])


def test_sequence_browser_fixture_uses_real_review_page(tmp_path):
    bundle = build_two_video_package(tmp_path)
    page = (bundle / ("video_%s/review/index.html" % SHA)).read_text(encoding="utf-8")
    assert 'id="dataset-meta"' in page
    assert "../../assets/dataset_review.js" in page
    assert "sample-select" not in page
    assert "state-goal-panel" not in page
    assert "sample-json" not in page
    script = (bundle / "assets/dataset_review.js").read_text(
        encoding="utf-8")
    assert "/api/sample" not in script
    assert "loadSample" not in script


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
            [node, str(script), base, str(out), "5"],
            capture_output=True, text=True, timeout=180)
    finally:
        server.shutdown()
        server.server_close()
    assert completed.returncode == 0, completed.stderr
    verification = json.loads((out / "verification.json").read_text())
    assert verification["passed"] is True
    assert verification["depth_width"] == 5
    assert verification["sample_requests"] == 0

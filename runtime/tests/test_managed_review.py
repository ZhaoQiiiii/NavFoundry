"""Packaged review: move-safe reads, on-demand frames, Range media and append-only decisions."""
import json
import shutil
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.storage.local import atomic_json, inventory, read_json, sha256
from drone_pipeline.managed_publication import append_managed_review, load_managed_dataset
from drone_pipeline.tasks.conversion.dataset_export.managed_bundle_contract import (
    build_clip_identity,
    validate_managed_manifest,
)
from drone_pipeline.tasks.conversion.dataset_export.phase1_dataset import (
    write_phase1_training,
)
from drone_pipeline.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
    write_managed_reports,
)

SHA = "a" * 64
DATASET_ID = "dataset_" + "0" * 24


def make_clip(count=30):
    source_indices = np.arange(count, dtype=np.int64)
    times = source_indices.astype(float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    identity = build_clip_identity(
        {"sha256": SHA},
        {"start_frame": 0, "end_frame_exclusive": count,
         "analysis_window_id": "window_1", "coordinate_domain": "domain_1"},
        {"export_color": False})
    return dict(identity, sample_id="video_1", analysis_window_id="window_1",
                coordinate_domain="domain_1", source_frame_range=[0, count],
                shot_start=0, scale_status="predicted_metric",
                timestamps=times, camera_to_world=poses,
                source_frame_indices=source_indices,
                frame_valid=np.ones(count, dtype=bool),
                depth=np.full((count, 4, 5), 2.0, dtype=np.float32),
                valid=np.ones((count, 4, 5), dtype=bool))


def make_preview(path, frames=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), (20 + index, 100, 200), dtype=np.uint8))
    writer.release()


def build_package(tmp_path, export_color=False):
    root = tmp_path / "package"
    clip = make_clip()
    policy = {"export_color": export_color, "dataset_id": DATASET_ID}
    training_result = write_phase1_training(
        root, [{"sample_id": "video_1", "path": "/input/a.mp4", "sha256": SHA}],
        [clip], policy)
    preview = tmp_path / "preview.mp4"
    make_preview(preview)
    snapshot = {
        "run_id": "run_1", "elapsed_seconds": 3.0,
        "inputs": [{"sample_id": "video_1",
                    "source": {"sha256": SHA, "origin_name": "a.mp4"},
                    "status": "succeeded", "reasons": [],
                    "stages": {name: {"execution": "succeeded"} for name in STAGE_ORDER}}],
        "stages": {name: {"execution": "succeeded"} for name in STAGE_ORDER},
        "sampling": {clip["clip_id"]: {"counts": {"candidates": 30, "kept": 5,
                                                  "rejected": 25},
                                       "rejections": []}},
        "evidence": [{"video_id": SHA, "range_id": "window_1", "kind": "preview",
                      "source_path": str(preview), "source_frame_range": [0, 30]}],
    }
    write_managed_reports(root, snapshot, training_result["manifest"], policy)
    (root / "review/assets").mkdir(parents=True)
    (root / "review/index.html").write_text("<!doctype html><title>review</title>")
    (root / "review/assets/dataset_review.js").write_text("// review")
    (root / "review/assets/dataset_review.css").write_text("/* review */")
    (root / "review/decisions.jsonl").write_text("")
    files = [row for row in inventory(root)
             if not row["path"].startswith("training/")
             and row["path"] not in {"manifest.json", "review/decisions.jsonl",
                                     "review/.review.lock"}]
    stage_paths = sorted(row["path"] for row in files
                         if row["path"].startswith("reports/stages/"))
    asset_paths = sorted(row["path"] for row in files
                         if row["path"].startswith("review/assets/"))
    manifest = {
        "schema_version": "zerofoundry-managed-dataset-v1",
        "dataset_id": DATASET_ID,
        "profile": "zerofoundry-managed-dataset-v1",
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": True,
        "training_candidate_available": True,
        "batch": {"batch_id": "batch_1", "inputs_sha256": "c" * 64,
                  "code_sha256": "d" * 64, "failure_state": "none"},
        "training": {"manifest": "training/dataset.json",
                     "manifest_sha256": sha256(root / "training/dataset.json"),
                     "clips": training_result["counts"]["clips"],
                     "samples": training_result["counts"]["samples"]},
        "reports": {"summary": "reports/summary.json", "stages": stage_paths},
        "review": {"index": "review/index.html", "assets": asset_paths,
                   "decisions": "review/decisions.jsonl"},
        "counts": {"inputs": 1, "clips": training_result["counts"]["clips"],
                   "samples": training_result["counts"]["samples"]},
        "files": files,
    }
    validate_managed_manifest(manifest)
    atomic_json(root / "manifest.json", manifest)
    return root, clip, training_result


def start_server(root):
    from web.backend.dataset_review import make_server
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


def test_review_reads_training_and_reports_after_package_move(tmp_path):
    root, clip, _ = build_package(tmp_path)
    moved = tmp_path / "moved_package"
    shutil.move(str(root), moved)
    shutil.rmtree(tmp_path / "package", ignore_errors=True)
    dataset = load_managed_dataset(moved)
    assert dataset["manifest"]["dataset_id"] == DATASET_ID
    assert dataset["clips"][0]["clip_id"] == clip["clip_id"]
    assert "register" in dataset["reports"]
    assert dataset["summary"]["window_counts"]["clips"] == 1
    assert dataset["decisions"] == []


def test_depth_preview_is_generated_on_demand(tmp_path):
    root, clip, _ = build_package(tmp_path)
    server, base = start_server(root)
    try:
        status, headers, body = fetch(
            f"{base}/api/frame?clip_id={clip['clip_id']}&index=0&kind=depth")
        assert status == 200
        assert headers["Content-Type"].startswith("image/png")
        assert body.startswith(b"\x89PNG")
        assert list(root.rglob("*.png")) == []
        status, _, body = fetch(
            f"{base}/api/frame?clip_id={clip['clip_id']}&index=999&kind=depth")
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_preview_mp4_supports_range(tmp_path):
    root, _, _ = build_package(tmp_path)
    preview = root / f"reports/evidence/video_{SHA}/window_1/preview.mp4"
    assert preview.is_file()
    server, base = start_server(root)
    try:
        relative = f"reports/evidence/video_{SHA}/window_1/preview.mp4"
        status, headers, body = fetch(f"{base}/media?path={relative}",
                                      {"Range": "bytes=0-3"})
        assert status == 206
        assert headers["Content-Range"].startswith("bytes 0-3/")
        assert body == preview.read_bytes()[:4]
    finally:
        server.shutdown()
        server.server_close()


def test_no_color_still_allows_rgb_evidence_review(tmp_path):
    root, clip, _ = build_package(tmp_path)
    server, base = start_server(root)
    try:
        status, _, _ = fetch(
            f"{base}/api/frame?clip_id={clip['clip_id']}&index=0&kind=color")
        assert status == 400
        relative = f"reports/evidence/video_{SHA}/window_1/preview.mp4"
        status, headers, body = fetch(f"{base}/media?path={relative}")
        assert status == 200
        assert headers["Content-Type"] == "video/mp4"
        assert body
        status, _, body = fetch(f"{base}/api/reports?stage=segments")
        assert status == 200
        report = json.loads(body)
        assert report["evidence"][0]["path"] == relative
    finally:
        server.shutdown()
        server.server_close()


def test_append_review_does_not_change_frozen_hashes(tmp_path):
    root, clip, _ = build_package(tmp_path)
    before = {row["path"]: row["sha256"]
              for row in inventory(root)
              if row["path"] not in {"review/decisions.jsonl", "review/.review.lock"}}
    record = append_managed_review(root, {
        "request_id": "req_1", "dataset_id": DATASET_ID, "target_kind": "clip",
        "clip_id": clip["clip_id"], "decision": "keep", "reviewer": "tester",
        "comment": "looks continuous"})
    assert record["training_eligible"] is False
    after = {row["path"]: row["sha256"] for row in inventory(root)
             if row["path"] not in {"review/decisions.jsonl", "review/.review.lock"}}
    assert before == after
    decisions = [json.loads(line) for line in
                 (root / "review/decisions.jsonl").read_text().splitlines() if line.strip()]
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "keep"
    validate_managed_manifest(read_json(root / "manifest.json"))


def test_repeated_request_id_is_idempotent(tmp_path):
    root, clip, _ = build_package(tmp_path)
    payload = {"request_id": "req_same", "dataset_id": DATASET_ID,
               "target_kind": "clip", "clip_id": clip["clip_id"],
               "decision": "pending", "reviewer": "tester", "comment": ""}
    first = append_managed_review(root, payload)
    second = append_managed_review(root, payload)
    assert first["review_id"] == second["review_id"]
    lines = [line for line in (root / "review/decisions.jsonl").read_text().splitlines()
             if line.strip()]
    assert len(lines) == 1


def test_concurrent_decisions_do_not_interleave(tmp_path):
    root, clip, _ = build_package(tmp_path)

    def submit(index):
        return append_managed_review(root, {
            "request_id": f"req_{index}", "dataset_id": DATASET_ID,
            "target_kind": "clip", "clip_id": clip["clip_id"],
            "decision": "keep", "reviewer": f"reviewer_{index}", "comment": ""})

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(submit, range(8)))
    assert len({row["review_id"] for row in records}) == 8
    text = (root / "review/decisions.jsonl").read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 8
    assert text.endswith("\n")
    assert {json.loads(line)["request_id"] for line in lines} == {
        f"req_{index}" for index in range(8)}


def test_wrong_version_or_unknown_sample_is_rejected(tmp_path):
    root, clip, _ = build_package(tmp_path)
    base = {"request_id": "req_bad", "dataset_id": DATASET_ID,
            "target_kind": "clip", "clip_id": clip["clip_id"],
            "decision": "keep", "reviewer": "tester", "comment": ""}
    with pytest.raises(ValueError, match="wrong_dataset_version"):
        append_managed_review(root, {**base, "dataset_id": "dataset_" + "f" * 24})
    with pytest.raises(ValueError, match="unknown_clip"):
        append_managed_review(root, {**base, "clip_id": "clip_" + "f" * 24})
    with pytest.raises(ValueError, match="unknown_sample"):
        append_managed_review(root, {**base, "target_kind": "sample",
                                     "sample_id": "sample_missing"})
    with pytest.raises(ValueError, match="unknown_report_range"):
        append_managed_review(root, {**base, "target_kind": "report_range",
                                     "video_id": SHA, "range_id": "window_missing"})
    assert not (root / "review/decisions.jsonl").read_text().strip()


def test_media_paths_must_be_listed_and_safe(tmp_path):
    root, _, _ = build_package(tmp_path)
    server, base = start_server(root)
    (root.parent / "outside.json").write_text("{}")
    try:
        status, _, _ = fetch(f"{base}/media?path=../outside.json")
        assert status == 400
        status, _, _ = fetch(f"{base}/media?path=reports/missing.json")
        assert status == 400
        status, _, _ = fetch(f"{base}/review/../manifest.json")
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_decision_post_requires_same_origin(tmp_path):
    root, clip, _ = build_package(tmp_path)
    server, base = start_server(root)
    body = json.dumps({"request_id": "req_post", "dataset_id": DATASET_ID,
                       "target_kind": "clip", "clip_id": clip["clip_id"],
                       "decision": "reject", "reviewer": "tester", "comment": ""}).encode()
    try:
        request = urllib.request.Request(f"{base}/api/decisions", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=10)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_review_page_uses_package_asset_urls():
    page = (Path(__file__).resolve().parents[2]
            / "web/frontend/pages/dataset_review.html").read_text()
    assert "/review/assets/dataset_review.js" in page
    assert "/review/assets/dataset_review.css" in page


def test_modified_training_array_is_rejected_by_review_reader(tmp_path):
    root, clip, _ = build_package(tmp_path)
    load_managed_dataset(root)
    manifest = read_json(root / "training/dataset.json")
    depth = root / "training" / manifest["clips"][0]["files"]["depth"]
    depth.write_bytes(depth.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        load_managed_dataset(root)


def test_decisions_symlink_is_rejected(tmp_path):
    root, clip, _ = build_package(tmp_path)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("")
    decisions = root / "review/decisions.jsonl"
    decisions.unlink()
    decisions.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink_not_allowed"):
        load_managed_dataset(root)
    from drone_pipeline.tasks.evaluation.manifest_validate.managed_bundle import (
        verify_managed_dataset,
    )
    assert verify_managed_dataset(root)["passed"] is False


def test_report_range_cannot_cross_video(tmp_path, monkeypatch):
    import drone_pipeline.managed_publication as publication

    dataset = {"manifest": {"dataset_id": DATASET_ID},
               "clips": [{"clip_id": "clip_a", "video_id": SHA,
                          "analysis_window_id": "window_a",
                          "files": {"samples": "x"}}],
               "sources": [{"video_id": SHA}, {"video_id": "b" * 64}]}
    monkeypatch.setattr(publication, "load_managed_dataset",
                        lambda bundle: dataset)
    with pytest.raises(ValueError, match="unknown_report_range"):
        publication.append_managed_review(tmp_path, {
            "request_id": "req_cross", "dataset_id": DATASET_ID,
            "target_kind": "report_range", "video_id": "b" * 64,
            "range_id": "window_a", "decision": "keep",
            "reviewer": "tester", "comment": ""})

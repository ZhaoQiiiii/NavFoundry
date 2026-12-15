"""Source-scoped review API: isolation, failed videos and per-video decisions."""

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from video2data.common.storage.local import read_json
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.tests.test_sequence_review import (
    fetch,
    make_clip,
    production_review_resources,
    start_server,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def preview(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(name.encode())
    return path


def build_package(tmp_path, b_clip=True):
    clips = [make_clip(SHA_A, 4)]
    if b_clip:
        clips.append(make_clip(SHA_B, 8))
    good = {name: {"execution": "succeeded"} for name in STAGE_ORDER}
    bad = dict(good, vipe={"execution": "failed",
                           "reason": "vipe_process_failed"})
    sources = [{"sample_id": "video_a", "path": "/input/a.mp4",
                "sha256": SHA_A},
               {"sample_id": "video_b", "path": "/input/b.mp4",
                "sha256": SHA_B}]
    inputs = [
        {"sample_id": "video_a", "source": {"sha256": SHA_A,
                                            "origin_name": "a.mp4"},
         "status": "succeeded", "reasons": [], "stages": good},
        {"sample_id": "video_b", "source": {"sha256": SHA_B,
                                            "origin_name": "b.mp4"},
         "status": "failed", "reasons": ["vipe_process_failed"],
         "stages": bad},
    ]
    payload = {
        "batch": {"batch_id": "batch_scope", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "partial"},
        "sources": sources,
        "clips": clips,
        "processing_complete": False,
        "reports": {
            "run_id": "run_scope", "elapsed_seconds": 1.0,
            "inputs": inputs,
            "stages": {name: {"execution": "succeeded"}
                       for name in STAGE_ORDER},
            "source_stages": {SHA_A: good, SHA_B: bad},
            "source_rejections": {SHA_A: [],
                                  SHA_B: ["vipe_process_failed"]},
            "sampling": {},
            "evidence": [
                {"video_id": SHA_A, "range_id": "window_1",
                 "kind": "preview", "source_path": str(
                     preview(tmp_path, "a-preview.mp4")),
                 "source_frame_range": [4, 7]},
                {"video_id": SHA_B, "range_id": "window_1",
                 "kind": "preview", "source_path": str(
                     preview(tmp_path, "b-preview.mp4")),
                 "source_frame_range": [8, 11]},
            ],
            "geometry_rejections": [], "segment_rejections": [],
        },
    }
    result = export_sequence_dataset(
        payload, tmp_path / "output", {"export_color": False},
        production_review_resources())
    bundle = Path(result["dataset_dir"])
    index = read_json(bundle / "dataset.json")
    return bundle, index


def post(base, path, record):
    request = urllib.request.Request(
        base + path, data=json.dumps(record).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "X-Review-Request": "1", "Origin": base})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def decision_record(index, sequence_id, request_id="req_1"):
    return {"request_id": request_id,
            "dataset_id": index["dataset_id"],
            "target_kind": "clip", "clip_id": sequence_id,
            "decision": "keep", "reviewer": "tester", "comment": ""}


def test_source_scope_rejects_foreign_clip_report_and_evidence(tmp_path):
    bundle, index = build_package(tmp_path)
    clip_a = next(row for row in index["sequences"]
                  if row["video_id"] == SHA_A)
    clip_b = next(row for row in index["sequences"]
                  if row["video_id"] == SHA_B)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(f"{base}/api/videos/video_{SHA_A}/dataset")
        assert status == 200
        data = json.loads(body)["data"]
        assert {row["video_id"] for row in data["clips"]} == {SHA_A}

        for action in ("frame", "trajectory"):
            suffix = "&index=0&kind=depth" if action == "frame" else ""
            status, _, body = fetch(
                f"{base}/api/videos/video_{SHA_A}/{action}"
                f"?clip_id={clip_b['sequence_id']}{suffix}")
            assert status == 400
            assert "unknown_clip" in json.loads(body)["error"]

        status, _, body = fetch(
            f"{base}/api/videos/video_{SHA_A}/reports?stage=vipe")
        assert status == 200
        assert json.loads(body)["execution"] == "succeeded"

        manifest = read_json(bundle / "manifest.json")
        evidence_b = next(
            row["path"] for row in manifest["files"]
            if row["path"].startswith(
                "video_%s/reports/evidence/" % SHA_B))
        status, _, _ = fetch(
            f"{base}/media?path={evidence_b}&video={SHA_A}")
        assert status == 400
        status, _, _ = fetch(
            f"{base}/media?path={evidence_b}&video={SHA_B}")
        assert status == 200
        status, _, _ = fetch(f"{base}/media?path=../outside.mp4")
        assert status == 400

        status, _, body = fetch(f"{base}/api/dataset")
        assert status == 200
        overview = json.loads(body)["data"]
        assert overview["kind"] == "overview"
        assert {row["video_id"] for row in overview["sources"]} == {
            SHA_A, SHA_B}
    finally:
        server.shutdown()
        server.server_close()


def test_failed_video_has_reports_without_sequences(tmp_path):
    bundle, index = build_package(tmp_path, b_clip=False)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(f"{base}/api/videos/video_{SHA_B}/dataset")
        assert status == 200
        response = json.loads(body)
        assert response["data"]["clips"] == []
        assert response["data"]["counts"]["sequences"] == 0
        assert response["summary"]["sequence_counts"]["sequences"] == 0
        status, _, body = fetch(
            f"{base}/api/videos/video_{SHA_B}/reports?stage=vipe")
        assert status == 200
        assert json.loads(body)["execution"] == "failed"
        assert json.loads(body)["reason"] == "vipe_process_failed"
        status, _, _ = fetch(
            f"{base}/video_{SHA_B}/review/index.html")
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_decisions_written_only_to_selected_video(tmp_path):
    bundle, index = build_package(tmp_path)
    clip_a = next(row for row in index["sequences"]
                  if row["video_id"] == SHA_A)
    clip_b = next(row for row in index["sequences"]
                  if row["video_id"] == SHA_B)
    server, base = start_server(bundle)
    try:
        status, saved_a = post(
            base, f"/api/videos/video_{SHA_A}/decisions",
            decision_record(index, clip_a["sequence_id"], "shared_req"))
        assert status == 201
        status, saved_b = post(
            base, f"/api/videos/video_{SHA_B}/decisions",
            decision_record(index, clip_b["sequence_id"], "shared_req"))
        assert status == 201
        assert saved_a["video_id"] == SHA_A
        assert saved_b["video_id"] == SHA_B
        assert saved_a["review_id"] != saved_b["review_id"]
        status, _ = post(
            base, f"/api/videos/video_{SHA_A}/decisions",
            decision_record(index, clip_a["sequence_id"], "shared_req"))
        assert status == 201
        status, payload = post(
            base, f"/api/videos/video_{SHA_A}/decisions",
            {**decision_record(index, clip_a["sequence_id"], "foreign_req"),
             "video_id": SHA_B})
        assert status == 400
        assert "wrong_video_scope" in payload["error"]
    finally:
        server.shutdown()
        server.server_close()
    decisions_a = [json.loads(line) for line in
                   (bundle / ("video_%s/review/decisions.jsonl" % SHA_A)
                    ).read_text().splitlines() if line.strip()]
    decisions_b = [json.loads(line) for line in
                   (bundle / ("video_%s/review/decisions.jsonl" % SHA_B)
                    ).read_text().splitlines() if line.strip()]
    assert len(decisions_a) == 1
    assert len(decisions_b) == 1
    assert decisions_a[0]["video_id"] == SHA_A
    assert decisions_b[0]["video_id"] == SHA_B


def test_v1_fixture_get_post_get_and_move(tmp_path):
    fixture = Path(__file__).with_name("fixtures") / "sequence_v1"
    bundle = tmp_path / "moved" / "package"
    bundle.parent.mkdir()
    shutil.copytree(fixture, bundle)
    server, base = start_server(bundle)
    try:
        status, _, body = fetch(f"{base}/api/dataset")
        assert status == 200
        dataset = json.loads(body)
        clip_id = dataset["data"]["clips"][0]["clip_id"]
        record = {"request_id": "v1_req",
                  "dataset_id": dataset["manifest"]["dataset_id"],
                  "target_kind": "clip", "clip_id": clip_id,
                  "decision": "keep", "reviewer": "tester", "comment": ""}
        status, saved = post(base, "/api/decisions", record)
        assert status == 201
        assert saved["video_id"] is None
        status, _, body = fetch(f"{base}/api/decisions")
        assert status == 200
        assert [row["request_id"] for row in
                json.loads(body)["decisions"]] == ["v1_req"]
        status, _ = post(base, "/api/decisions", record)
        assert status == 201
        status, _, body = fetch(f"{base}/api/decisions")
        assert len(json.loads(body)["decisions"]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_v2_scoped_get_post_get_after_move(tmp_path):
    bundle, index = build_package(tmp_path)
    moved = tmp_path / "relocated" / "package"
    moved.parent.mkdir()
    shutil.move(str(bundle), str(moved))
    shutil.rmtree(tmp_path / "output", ignore_errors=True)
    server, base = start_server(moved)
    try:
        status, _, body = fetch(f"{base}/api/videos/video_{SHA_A}/dataset")
        assert status == 200
        clip_id = json.loads(body)["data"]["clips"][0]["clip_id"]
        record = decision_record(index, clip_id, "v2_req")
        status, _ = post(
            base, f"/api/videos/video_{SHA_A}/decisions", record)
        assert status == 201
        status, _, body = fetch(
            f"{base}/api/videos/video_{SHA_A}/decisions")
        assert [row["request_id"] for row in
                json.loads(body)["decisions"]] == ["v2_req"]
        status, _, body = fetch(
            f"{base}/api/videos/video_{SHA_A}/frame?clip_id={clip_id}"
            "&index=0&kind=depth")
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_root_overview_and_shared_assets_are_served(tmp_path):
    bundle, _index = build_package(tmp_path)
    server, base = start_server(bundle)
    try:
        status, headers, body = fetch(base + "/")
        assert status == 200
        assert "text/html" in headers["Content-Type"]
        assert b"overview-data" in body
        status, headers, body = fetch(base + "/assets/dataset_review.css")
        assert status == 200
        assert "text/css" in headers["Content-Type"]
        assert body
        status, _, _ = fetch(base + "/missing.html")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()

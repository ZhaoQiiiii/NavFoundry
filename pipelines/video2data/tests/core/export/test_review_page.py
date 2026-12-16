"""Single-file static review page: embedded data, previews, budget and safety."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from video2data.core.export import review_page
from video2data.core.export.review_page import (
    PREVIEW_BUDGET_BYTES,
    REVIEW_DECISIONS_SCHEMA,
    write_review_page,
)
from video2data.shared.contracts.sequence_bundle import (
    SEQUENCE_INDEX_SCHEMA_VERSION,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHORT_A = "1" * 24
SHORT_B = "2" * 24


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def sequence_row(video_id, short, frames=3, record_color=True):
    relative = "video_%s/sequence_%s" % (video_id, short)
    files = {
        "depth": relative + "/depth.npy",
        "trajectory": relative + "/trajectory.npz",
        "timestamps": relative + "/timestamps.npy",
        "meta": relative + "/meta.json",
        "record": relative + "/record.json",
    }
    if record_color:
        files["rgb"] = relative + "/rgb.npy"
    return {
        "sequence_id": "sequence_" + short,
        "video_id": video_id,
        "relative_path": relative,
        "source_frame_range": [4, 4 + frames],
        "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1",
        "split": "train",
        "frames": frames,
        "scale_status": "predicted_metric",
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
        "record_color": record_color,
        "intrinsics_source": "trajectory",
        "native_intrinsics": False,
        "files": files,
    }


def write_sequence_files(staging, row):
    folder = staging / row["relative_path"]
    folder.mkdir(parents=True, exist_ok=True)
    frames = row["frames"]
    depth = np.full((frames, 4, 5), 2.0, dtype=np.float32)
    depth[0, 0, 0] = np.nan
    np.save(folder / "depth.npy", depth)
    timestamps = np.arange(frames, dtype=np.float64) / 10.0
    np.save(folder / "timestamps.npy", timestamps)
    poses = np.tile(np.eye(4), (frames, 1, 1))
    poses[:, 0, 3] = np.arange(frames, dtype=np.float64) * 0.1
    poses[:, 1, 3] = np.arange(frames, dtype=np.float64) * 0.2
    np.savez(
        folder / "trajectory.npz",
        p=poses[:, :3, 3],
        q=np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
        source_frame_indices=np.arange(4, 4 + frames, dtype=np.int64),
        intrinsics=np.tile(np.eye(3), (frames, 1, 1)),
    )
    write_json(folder / "meta.json", {"depth_shape": [4, 5]})
    write_json(folder / "record.json", {"sequence_id": row["sequence_id"]})
    if row["record_color"]:
        rgb = np.zeros((frames, 4, 5, 3), dtype=np.uint8)
        rgb[..., 0] = 200
        np.save(folder / "rgb.npy", rgb)


def write_source(staging, video_id, sequences, status="succeeded",
                 origin_name="clip.mp4", reasons=None):
    directory = staging / ("video_" + video_id)
    source_path = "video_%s/source.json" % video_id
    stage_paths = []
    write_json(staging / source_path, {
        "schema": "zero-foundry/sequence-source",
        "video_id": video_id,
        "origin_name": origin_name,
        "aliases": [origin_name],
        "source_type": "real",
        "status": status,
        "counts": {"sequences": len(sequences),
                   "frames": sum(row["frames"] for row in sequences)},
    })
    summary_path = "video_%s/reports/summary.json" % video_id
    write_json(staging / summary_path, {
        "dataset_id": "dataset_" + "0" * 24,
        "sequence_counts": {"sequences": len(sequences)},
        "status": status,
        "reasons": reasons or [],
    })
    for stage in ("register", "vipe"):
        path = "video_%s/reports/stages/%s.json" % (video_id, stage)
        write_json(staging / path, {
            "stage": stage,
            "execution": "succeeded" if status == "succeeded" else "failed",
            "reason": None if status == "succeeded" else "vipe_process_failed",
        })
        stage_paths.append(path)
    return {
        "video_id": video_id,
        "sha256": video_id,
        "aliases": [origin_name],
        "origin_name": origin_name,
        "split": "train",
        "source_path": source_path,
        "reports": {"summary": summary_path, "stages": stage_paths},
        "status": status,
        "reasons": reasons or [],
        "counts": {"sequences": len(sequences),
                   "frames": sum(row["frames"] for row in sequences)},
    }


def build_staging(tmp_path, two_sequences=False, with_failed_source=False):
    staging = tmp_path / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    write_json(staging / "reports/summary.json", {
        "dataset_id": "dataset_" + "0" * 24,
        "sequence_counts": {"sequences": 2 if two_sequences else 1},
    })
    write_json(staging / "reports/duplicates.json", {
        "schema": "zero-foundry/sequence-duplicates",
        "groups": [],
    })
    rows_a = [sequence_row(SHA_A, SHORT_A, record_color=True)]
    if two_sequences:
        rows_a.append(sequence_row(SHA_A, SHORT_B, record_color=False))
    for row in rows_a:
        write_sequence_files(staging, row)
    sources = [write_source(staging, SHA_A, rows_a)]
    sequences = list(rows_a)
    if with_failed_source:
        source_b = write_source(
            staging, SHA_B, [], status="failed",
            origin_name="<script>alert(1)</script>.mp4",
            reasons=["vipe_process_failed"])
        sources.append(source_b)
    files = []
    for source in sources:
        files.append({"path": source["source_path"], "size": 1, "sha256": "1" * 64})
        files.append({"path": source["reports"]["summary"], "size": 1,
                      "sha256": "2" * 64})
        for path in source["reports"]["stages"]:
            files.append({"path": path, "size": 1, "sha256": "3" * 64})
    index = {
        "schema_version": SEQUENCE_INDEX_SCHEMA_VERSION,
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export",
        "sources": sources,
        "sequences": sequences,
        "counts": {
            "inputs": len(sources),
            "videos": len(sources),
            "sequences": len(sequences),
            "frames": sum(row["frames"] for row in sequences),
        },
        "files": files,
    }
    snapshot = {
        "processing_complete": not with_failed_source,
        "run_id": "run_review",
        "reports": {
            "run_id": "run_review",
            "stages": {name: {"execution": "succeeded"}
                       for name in ("register", "quality", "analysis", "vipe")},
        },
    }
    return staging, index, snapshot


def embedded_review_data(html_text):
    match = re.search(
        r'<script id="review-data" type="application/json">(.*?)</script>',
        html_text, re.S)
    assert match, "review-data script not found"
    return json.loads(match.group(1))


def test_write_review_page_is_self_contained_and_complete(tmp_path):
    staging, index, snapshot = build_staging(
        tmp_path, with_failed_source=True)
    page = write_review_page(staging, index, snapshot)
    assert page == staging / "index.html"
    text = page.read_text(encoding="utf-8")
    assert "<script src" not in text.lower()
    assert '<link rel="stylesheet"' not in text.lower()
    assert "fetch(" not in text
    assert "XMLHttpRequest" not in text
    assert "http://" not in text and "https://" not in text
    assert "<script>alert(1)</script>" not in text
    assert "\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in text
    assert REVIEW_DECISIONS_SCHEMA in text
    assert "localStorage" in text
    assert "download" in text

    data = embedded_review_data(text)
    assert data["dataset_id"] == "dataset_" + "0" * 24
    assert data["processing_complete"] is False
    assert data["sequence_available"] is True
    assert len(data["sources"]) == 2
    good = next(row for row in data["sources"] if row["video_id"] == SHA_A)
    failed = next(row for row in data["sources"] if row["video_id"] == SHA_B)
    assert good["status"] == "succeeded"
    assert failed["status"] == "failed"
    assert failed["reasons"] == ["vipe_process_failed"]
    assert failed["sequences"] == []
    assert good["report_summary"]["status"] == "succeeded"
    assert set(good["stage_reports"]) == {"register", "vipe"}
    assert "root_reports" in data
    lineage = data["lineage"]
    assert lineage["schema"] == "zero-foundry/run-lineage"
    assert lineage["dataset"] == {
        "dataset_id": data["dataset_id"], "manifest": "manifest.json"}
    assert [row["stage"] for row in lineage["stages"]] == [
        "register", "quality", "analysis", "vipe"]
    assert "执行血缘" in text
    assert "lineage-panel" in text

    assert len(good["sequences"]) == 1
    sequence = good["sequences"][0]
    assert sequence["sequence_id"] == "sequence_" + SHORT_A
    assert sequence["frames"] == 3
    previews = sequence["previews"]
    assert len(previews) == 3
    assert all(row["depth"].startswith("data:image/jpeg;base64,")
               for row in previews)
    assert all(row["rgb"].startswith("data:image/jpeg;base64,")
               for row in previews)
    trajectory = sequence["trajectory"]
    assert trajectory["frames"] == 3
    assert trajectory["intrinsics_available"] is True
    assert trajectory["start_position"] == [0.0, 0.0, 0.0]
    assert "<svg" in trajectory["svg"]


def test_review_page_embeds_failed_stage_and_offline_graph(tmp_path):
    staging, index, snapshot = build_staging(tmp_path)
    snapshot["lineage"] = {
        "run_id": "run_review", "namespace": "ns", "wire_namespace": "ns",
        "code_sha256": "c" * 64, "execution": "processed",
        "stages": [{
            "stage": "register", "execution": "failed", "run_id": None,
            "input_dataset": "source_abc", "output_dataset": "register_def",
            "reason": "vipe_process_failed", "error_code": "vipe_process_failed"}],
    }
    page = write_review_page(staging, index, snapshot)
    text = page.read_text(encoding="utf-8")
    data = embedded_review_data(text)
    stage = data["lineage"]["stages"][0]
    assert stage["reason"] == "vipe_process_failed"
    edges = data["lineage"]["graph"]["edges"]
    assert {"from": "dataset:source_abc", "to": "job:register:none",
            "relation": "input"} in edges
    assert {"from": "job:register:none", "to": "dataset:register_def",
            "relation": "output"} in edges
    assert "http://" not in text and "https://" not in text
    assert "127.0.0.1:13000" not in text
    assert "dataset_dir" not in text


def test_review_page_strips_absolute_source_paths(tmp_path):
    staging, index, snapshot = build_staging(tmp_path)
    for source in index["sources"]:
        source["aliases"] = ["/home/reviewer/private/clip.mp4"]
        source["origin_name"] = "/home/reviewer/private/clip.mp4"
        document = json.loads(
            (staging / source["source_path"]).read_text(encoding="utf-8"))
        document["aliases"] = ["/home/reviewer/private/clip.mp4"]
        document["origin_name"] = "/home/reviewer/private/clip.mp4"
        write_json(staging / source["source_path"], document)
    page = write_review_page(staging, index, snapshot)
    text = page.read_text(encoding="utf-8")
    assert "/home/reviewer/private" not in text
    data = embedded_review_data(text)
    source = data["sources"][0]
    assert source["aliases"] == ["clip.mp4"]
    assert source["origin_name"] == "clip.mp4"
    assert source["name"] == "clip.mp4"
    assert source["source"]["aliases"] == ["clip.mp4"]
    assert source["source"]["origin_name"] == "clip.mp4"


def test_preview_rgb_is_absent_when_color_not_recorded(tmp_path):
    staging, index, snapshot = build_staging(tmp_path, two_sequences=True)
    write_review_page(staging, index, snapshot)
    data = embedded_review_data((staging / "index.html").read_text(encoding="utf-8"))
    good = data["sources"][0]
    with_color = good["sequences"][0]
    without_color = good["sequences"][1]
    assert all("rgb" in row for row in with_color["previews"])
    assert all("rgb" not in row for row in without_color["previews"])


def test_preview_budget_omits_remaining_sequences_only(tmp_path, monkeypatch):
    staging, index, snapshot = build_staging(tmp_path, two_sequences=True)
    monkeypatch.setattr(review_page, "PREVIEW_BUDGET_BYTES", PREVIEW_BUDGET_BYTES)
    write_review_page(staging, index, snapshot)
    data = embedded_review_data((staging / "index.html").read_text(encoding="utf-8"))
    first = data["sources"][0]["sequences"][0]
    first_bytes = sum(len(row["depth"]) + len(row.get("rgb", ""))
                      for row in first["previews"])
    assert first_bytes > 0
    monkeypatch.setattr(review_page, "PREVIEW_BUDGET_BYTES", first_bytes)
    write_review_page(staging, index, snapshot)
    data = embedded_review_data((staging / "index.html").read_text(encoding="utf-8"))
    first, second = data["sources"][0]["sequences"]
    assert first["preview_omitted"] is False
    assert first["previews"]
    assert second["preview_omitted"] is True
    assert second["preview_omitted_reason"] == "page_size_budget"
    assert second["previews"] == []
    assert second["trajectory"]["frames"] == 3


def test_write_review_page_fails_on_missing_report_or_sequence(tmp_path):
    staging, index, snapshot = build_staging(tmp_path)
    (staging / index["sources"][0]["reports"]["summary"]).unlink()
    with pytest.raises(FileNotFoundError):
        write_review_page(staging, index, snapshot)

    staging, index, snapshot = build_staging(tmp_path / "other")
    (staging / index["sequences"][0]["files"]["depth"]).unlink()
    with pytest.raises(FileNotFoundError):
        write_review_page(staging, index, snapshot)


def test_write_review_page_is_deterministic(tmp_path):
    staging, index, snapshot = build_staging(tmp_path)
    page = write_review_page(staging, index, snapshot)
    first = page.read_bytes()
    write_review_page(staging, index, snapshot)
    assert page.read_bytes() == first


def test_review_page_browser_acceptance(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available; browser acceptance not executed")
    script = (Path(__file__).resolve().parents[2] / "browser" /
              "review_page_browser.cjs")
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
    staging, index, snapshot = build_staging(
        tmp_path, with_failed_source=True)
    page = write_review_page(staging, index, snapshot)
    output = tmp_path / "browser"
    completed = subprocess.run(
        [node, str(script), page.as_uri(), str(output)],
        capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stderr
    result = json.loads((output / "result.json").read_text())
    assert result["passed"] is True
    assert result["preview_count"] == 6
    assert result["requests"] == []


def test_write_review_page_validates_metadata_and_budget_skipped_files(
        tmp_path, monkeypatch):
    staging, index, snapshot = build_staging(tmp_path)
    meta_path = staging / index["sequences"][0]["files"]["meta"]
    meta_path.unlink()
    with pytest.raises(FileNotFoundError):
        write_review_page(staging, index, snapshot)

    staging, index, snapshot = build_staging(tmp_path / "budget",
                                              two_sequences=True)
    monkeypatch.setattr(review_page, "PREVIEW_BUDGET_BYTES", 1)
    second = index["sequences"][1]
    (staging / second["files"]["depth"]).unlink()
    with pytest.raises(FileNotFoundError):
        write_review_page(staging, index, snapshot)

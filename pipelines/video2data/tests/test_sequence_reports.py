"""Source-scoped sequence reports: every input, deferred sampling, evidence."""

import json

import pytest

from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    DERIVED_STAGES,
    STAGE_ORDER,
)
from video2data.tasks.evaluation.dataset_statistics.source_reports import (
    write_source_reports,
)

SHA_A = "a" * 64
SHORT = "c" * 24


def sequence_row(sequence_id=None, video_id=SHA_A, frames=3,
                 intrinsics_source="unavailable", native_intrinsics=False):
    sequence_id = sequence_id or "sequence_" + SHORT
    relative = f"video_{video_id}/sequence_{SHORT}"
    return {
        "sequence_id": sequence_id,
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
        "record_color": False,
        "intrinsics_source": intrinsics_source,
        "native_intrinsics": native_intrinsics,
        "files": {
            "depth": relative + "/depth.npy",
            "trajectory": relative + "/trajectory.npz",
            "timestamps": relative + "/timestamps.npy",
            "meta": relative + "/meta.json",
            "record": relative + "/record.json",
        },
    }


def sequence_index(rows=None):
    rows = [sequence_row()] if rows is None else rows
    files, seen = [], set()
    for row in rows:
        for path in row["files"].values():
            if path not in seen:
                seen.add(path)
                files.append({"path": path, "size": 10, "sha256": "1" * 64})
    return {
        "schema_version": "zero-foundry/sequence-index",
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export-v1",
        "sources": [{"video_id": SHA_A, "sha256": SHA_A,
                     "aliases": ["a.mp4", "a-copy.mp4"],
                     "input_ids": ["video_1"], "split": "train",
                     "source_path": f"video_{SHA_A}/source.json",
                     "review_path": f"video_{SHA_A}/review/index.html",
                     "reports": {
                         "summary": f"video_{SHA_A}/reports/summary.json",
                         "stages": []},
                     "status": "succeeded", "reasons": [],
                     "counts": {"sequences": len(rows),
                                "frames": sum(row["frames"] for row in rows)}}],
        "sequences": rows,
        "counts": {"inputs": 2, "videos": 1, "sequences": len(rows),
                   "frames": sum(row["frames"] for row in rows)},
        "files": files,
    }


def input_row(sample_id, sha, status, reasons=None, stages=None):
    return {"sample_id": sample_id,
            "source": {"sha256": sha, "origin_name": sample_id + ".mp4"},
            "status": status, "reasons": reasons or [], "stages": stages or {}}


def run_snapshot(evidence=None):
    return {
        "run_id": "run_1", "elapsed_seconds": 12.5,
        "inputs": [
            input_row("video_1", SHA_A, "succeeded",
                      stages={name: {"execution": "succeeded"}
                              for name in STAGE_ORDER}),
            input_row("video_2", "b" * 64, "rejected", ["unreadable_source"],
                      stages={"quality": {"execution": "failed",
                                          "reason": "unreadable_source"}}),
            input_row("video_3", "d" * 64, "failed", ["vipe_process_failed"],
                      stages={"vipe": {"execution": "failed",
                                       "reason": "vipe_process_failed"}}),
        ],
        "stages": {name: {"execution": "succeeded"} for name in STAGE_ORDER},
        "evidence": evidence or [],
    }


def write(tmp_path, snapshot=None, index=None):
    staging = tmp_path / "dataset"
    index = index or sequence_index()
    result = write_source_reports(
        staging, snapshot or run_snapshot(), index,
        {"dataset_id": "dataset_" + "0" * 24})
    return (staging / "reports", staging / ("video_" + SHA_A) / "reports",
            result)


def test_reports_include_all_inputs_at_root_and_scope_sources(tmp_path):
    root_reports, source_reports, result = write(tmp_path)
    root_summary = json.loads((root_reports / "summary.json").read_text())
    statuses = {row["sample_id"]: row["status"] for row in root_summary["inputs"]}
    assert statuses == {"video_1": "succeeded", "video_2": "rejected",
                        "video_3": "failed"}
    assert root_summary["input_counts"]["total"] == 3
    assert root_summary["rejection_reasons"] == {
        "unreadable_source": 1, "vipe_process_failed": 1}
    assert root_summary["sequence_counts"] == {
        "inputs": 2, "videos": 1, "sequences": 1, "frames": 3}
    assert root_summary["window_counts"] is None
    assert result["root_reports"] == {
        "summary": "reports/summary.json",
        "duplicates": "reports/duplicates.json"}

    source_summary = json.loads((source_reports / "summary.json").read_text())
    assert source_summary["input_counts"]["total"] == 1
    assert source_summary["sequence_counts"]["sequences"] == 1
    assert set(result["sources"]) == {SHA_A}
    assert result["sources"][SHA_A]["review_path"] == (
        "video_%s/review/index.html" % SHA_A)
    for name in STAGE_ORDER + DERIVED_STAGES:
        assert (source_reports / "stages" / (name + ".json")).is_file()


def test_unexecuted_stage_stays_not_executed_with_null_metrics(tmp_path):
    snapshot = run_snapshot()
    snapshot["inputs"][0]["stages"] = {
        "register": {"execution": "succeeded"},
        "quality": {"execution": "blocked", "reason": "video_not_readable"},
    }
    _, source_reports, _ = write(tmp_path, snapshot)
    quality = json.loads((source_reports / "stages/quality.json").read_text())
    assert quality["execution"] == "blocked"
    assert quality["reason"] == "video_not_readable"
    caption = json.loads((source_reports / "stages/caption.json").read_text())
    assert caption["execution"] == "not_executed"
    assert caption["reason"] == "stage_not_in_run_snapshot"
    assert caption["thresholds"] is None
    assert caption["metrics"] is None


def test_zero_sequences_keep_all_reports(tmp_path):
    index = sequence_index([])
    index["sources"][0]["counts"] = {"sequences": 0, "frames": 0}
    index["counts"] = {"inputs": 2, "videos": 1,
                       "sequences": 0, "frames": 0}
    _, source_reports, result = write(tmp_path, index=index)
    source_summary = json.loads((source_reports / "summary.json").read_text())
    assert source_summary["sequence_counts"] == {
        "inputs": 2, "videos": 1, "sequences": 0, "frames": 0}
    assert source_summary["window_counts"] is None
    geometry = json.loads((source_reports / "stages/geometry.json").read_text())
    assert geometry["execution"] == "not_applicable"
    sampling = json.loads((source_reports / "stages/sampling.json").read_text())
    assert sampling["execution"] == "not_executed"
    assert sampling["reason"] == "deferred_to_training"
    assert result["sources"][SHA_A]["counts"] == {"sequences": 0, "frames": 0}


def test_preview_is_stored_once_and_shared_by_review(tmp_path):
    preview = tmp_path / "segment.mp4"
    preview.write_bytes(b"preview-bytes")
    evidence = [
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(preview), "source_frame_range": [4, 7]},
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(preview), "source_frame_range": [4, 7]},
    ]
    _, source_reports, result = write(tmp_path, run_snapshot(evidence))
    stored = source_reports / f"evidence/video_{SHA_A}/window_1/preview.mp4"
    assert stored.read_bytes() == b"preview-bytes"
    assert len(result["evidence"]) == 1
    summary = json.loads((source_reports / "summary.json").read_text())
    assert summary["evidence_count"] == 1
    segments = json.loads((source_reports / "stages/segments.json").read_text())
    assert segments["evidence"][0]["path"] == (
        "video_%s/reports/evidence/video_%s/window_1/preview.mp4"
        % (SHA_A, SHA_A))


def test_rejected_range_has_evidence_without_clip_id(tmp_path):
    preview = tmp_path / "rejected.mp4"
    preview.write_bytes(b"rejected-preview")
    evidence = [{"video_id": SHA_A, "range_id": "window_rejected",
                 "kind": "preview", "source_path": str(preview),
                 "source_frame_range": [0, 10], "clip_id": None}]
    _, _, result = write(tmp_path, run_snapshot(evidence))
    row = result["evidence"][0]
    assert row["clip_id"] is None
    assert row["path"] == (
        "video_%s/reports/evidence/video_%s/window_rejected/preview.mp4"
        % (SHA_A, SHA_A))


def test_reports_never_embed_absolute_working_paths(tmp_path):
    preview = tmp_path / "segment.mp4"
    preview.write_bytes(b"preview")
    evidence = [{"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
                 "source_path": str(preview)}]
    _, source_reports, _ = write(tmp_path, run_snapshot(evidence))

    def strings(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from strings(key)
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
        elif isinstance(value, str):
            yield value

    for path in source_reports.rglob("*.json"):
        for value in strings(json.loads(path.read_text())):
            assert not value.startswith("/work/")
            assert not value.startswith("file://")
    summary = json.loads((source_reports / "summary.json").read_text())
    assert "path" not in summary["inputs"][0]


def test_summary_keeps_raw_and_effective_quality(tmp_path):
    snapshot = run_snapshot()
    snapshot["inputs"][0]["metrics"] = {
        "readable": True, "frame_count": 30, "quality_status": "passed",
        "quality_reasons": [], "anomalies": {"flicker": []},
        "raw_anomalies": {"flicker": [{"start_frame": 28, "end_frame": 29}]},
        "quality_refinement": {"version": "scene-aware-flicker-v1",
                               "excluded_transition_frames": [29]},
        "hard_boundaries": 0}
    _, source_reports, _ = write(tmp_path, snapshot)
    summary = json.loads((source_reports / "summary.json").read_text())
    row = next(item for item in summary["quality"]
               if item["sample_id"] == "video_1")
    assert row["anomalies"] == {"flicker": []}
    assert row["raw_anomalies"] == {"flicker": [{"start_frame": 28,
                                                 "end_frame": 29}]}
    assert row["quality_refinement"]["excluded_transition_frames"] == [29]


def test_summary_passes_through_segment_rejections(tmp_path):
    snapshot = run_snapshot()
    snapshot["segment_rejections"] = [
        {"sample_id": "video_1", "analysis_window_id": "window_1",
         "start_frame": 2014, "end_frame_exclusive": 2015, "reason": "too_short"}]
    root_reports, _, _ = write(tmp_path, snapshot)
    summary = json.loads((root_reports / "summary.json").read_text())
    assert summary["segment_rejections"] == snapshot["segment_rejections"]


def test_caption_results_kept_and_credentials_redacted(tmp_path):
    snapshot = run_snapshot()
    snapshot["stages"]["caption"] = {
        "execution": "succeeded", "api_key": "secret-value",
        "results": [{"sample_id": "video_1",
                     "results": [{"analysis_window_id": "window_1",
                                  "observation": {"caption": "沿街道向前"}}]}]}
    snapshot["inputs"][0]["stages"]["caption"] = {"execution": "succeeded"}
    _, source_reports, _ = write(tmp_path, snapshot)
    caption = json.loads((source_reports / "stages/caption.json").read_text())
    assert caption["results"][0]["results"][0]["observation"]["caption"] == "沿街道向前"
    text = (source_reports / "stages/caption.json").read_text()
    assert "secret-value" not in text
    assert "api_key" not in text


def test_evidence_conflict_is_rejected(tmp_path):
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    evidence = [
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(first)},
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(second)},
    ]
    with pytest.raises(ValueError, match="evidence_conflict"):
        write(tmp_path, run_snapshot(evidence))

"""Managed reports: every input appears, missing stages stay unexecuted, evidence is shared."""
import json

import pytest

from drone_pipeline.tasks.evaluation.dataset_statistics.managed_reports import (
    DERIVED_STAGES,
    STAGE_ORDER,
    write_managed_reports,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def training_manifest(clips=None, counts=None):
    clips = clips if clips is not None else [{
        "clip_id": "clip_" + "a" * 24, "video_id": SHA_A,
        "relative_path": "clips/video_" + SHA_A + "/clip_" + "a" * 24,
        "source_frame_range": [0, 25], "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1", "split": "train", "frames": 25,
        "windows": 2, "scale_status": "predicted_metric", "shot_start": 0,
        "files": {"depth": "x/depth.npy", "samples": "x/samples.npz",
                  "trajectory": "x/trajectory.npz"},
    }]
    return {"schema_version": "zerofoundry-phase1-training-v1",
            "dataset_id": "dataset_" + "0" * 24, "training_eligible": False,
            "state_kind": "camera_proxy", "goal_kind": "hindsight_terminal",
            "policy": {"export_color": False},
            "sources": [{"video_id": SHA_A, "sha256": SHA_A,
                         "aliases": ["/work/a.mp4"], "split": "train"}],
            "clips": clips,
            "counts": counts or {"inputs": 3, "videos": 1, "clips": len(clips),
                                 "samples": sum(row["windows"] for row in clips)},
            "files": [{"path": "x/depth.npy", "size": 10, "sha256": "1" * 64},
                      {"path": "x/samples.npz", "size": 20, "sha256": "2" * 64},
                      {"path": "x/trajectory.npz", "size": 30, "sha256": "3" * 64}]}


def input_row(sample_id, sha, status, reasons=None, stages=None):
    return {"sample_id": sample_id,
            "source": {"sha256": sha, "origin_name": sample_id + ".mp4",
                       "path": "/work/input/" + sample_id + ".mp4"},
            "status": status, "reasons": reasons or [], "stages": stages or {}}


def run_snapshot(evidence=None, stages=None):
    return {
        "run_id": "run_1", "namespace": "video", "elapsed_seconds": 12.5,
        "inputs": [
            input_row("video_1", SHA_A, "succeeded",
                      stages={name: {"execution": "succeeded"} for name in STAGE_ORDER}),
            input_row("video_2", SHA_B, "rejected", ["unreadable_source"],
                      stages={"register": {"execution": "succeeded"},
                              "quality": {"execution": "failed",
                                          "reason": "unreadable_source"}}),
            input_row("video_3", "c" * 64, "failed", ["vipe_process_failed"],
                      stages={"vipe": {"execution": "failed",
                                       "reason": "vipe_process_failed"}}),
        ],
        "stages": stages if stages is not None else {
            name: {"execution": "succeeded", "thresholds": {"value": 1},
                   "metrics": {"checked": 3}} for name in STAGE_ORDER},
        "sampling": {"clip_" + "a" * 24: {
            "counts": {"candidates": 30, "kept": 2, "rejected": 28},
            "rejections": [{"reason": "insufficient_history"}],
        }},
        "evidence": evidence or [],
    }


def write(tmp_path, snapshot, training=None):
    staging = tmp_path / "dataset"
    result = write_managed_reports(staging, snapshot, training or training_manifest(),
                                   {"export_color": False})
    reports = staging / "reports"
    return staging, reports, result


def test_reports_include_rejected_and_failed_inputs(tmp_path):
    _, reports, result = write(tmp_path, run_snapshot())
    summary = json.loads((reports / "summary.json").read_text())
    statuses = {row["sample_id"]: row["status"] for row in summary["inputs"]}
    assert statuses == {"video_1": "succeeded", "video_2": "rejected",
                        "video_3": "failed"}
    assert summary["input_counts"]["total"] == 3
    assert summary["rejection_reasons"]["unreadable_source"] == 1
    assert summary["rejection_reasons"]["vipe_process_failed"] == 1
    for name in STAGE_ORDER + DERIVED_STAGES:
        assert (reports / "stages" / (name + ".json")).is_file()
    quality = json.loads((reports / "stages/quality.json").read_text())
    assert {row["sample_id"] for row in quality["inputs"]} == {
        "video_1", "video_2", "video_3"}
    assert result["reports"]["quality"] == "reports/stages/quality.json"


def test_unexecuted_stage_is_not_reported_as_success(tmp_path):
    snapshot = run_snapshot(stages={
        "register": {"execution": "succeeded"},
        "quality": {"execution": "blocked", "reason": "video_not_readable"},
    })
    _, reports, _ = write(tmp_path, snapshot)
    qwen = json.loads((reports / "stages/qwen.json").read_text())
    assert qwen["execution"] == "not_executed"
    assert qwen["reason"]
    quality = json.loads((reports / "stages/quality.json").read_text())
    assert quality["execution"] == "blocked"
    assert quality["reason"] == "video_not_readable"
    register = json.loads((reports / "stages/register.json").read_text())
    assert register["execution"] == "succeeded"


def test_empty_training_retains_reports(tmp_path):
    empty = training_manifest(clips=[], counts={"inputs": 3, "videos": 0,
                                               "clips": 0, "samples": 0})
    _, reports, result = write(tmp_path, run_snapshot(), empty)
    summary = json.loads((reports / "summary.json").read_text())
    assert summary["window_counts"]["clips"] == 0
    assert summary["window_counts"]["samples"] == 0
    assert len(summary["inputs"]) == 3
    for name in STAGE_ORDER + DERIVED_STAGES:
        assert (reports / "stages" / (name + ".json")).is_file()
    geometry = json.loads((reports / "stages/geometry.json").read_text())
    assert geometry["execution"] == "not_applicable"


def test_report_counts_reconcile_with_training(tmp_path):
    _, reports, _ = write(tmp_path, run_snapshot())
    summary = json.loads((reports / "summary.json").read_text())
    assert summary["window_counts"]["clips"] == 1
    assert summary["window_counts"]["samples"] == 2
    sampling = json.loads((reports / "stages/sampling.json").read_text())
    assert sampling["clips"][0]["windows"] == 2
    assert sampling["clips"][0]["rejections"][0]["reason"] == "insufficient_history"


def test_preview_is_stored_once_and_shared_by_review(tmp_path):
    preview = tmp_path / "segment.mp4"
    preview.write_bytes(b"preview-bytes")
    evidence = [
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(preview), "source_frame_range": [0, 25]},
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(preview), "source_frame_range": [0, 25]},
    ]
    staging, reports, result = write(tmp_path, run_snapshot(evidence=evidence))
    stored = reports / f"evidence/video_{SHA_A}/window_1/preview.mp4"
    assert stored.is_file()
    assert stored.read_bytes() == b"preview-bytes"
    assert len(result["evidence"]) == 1
    summary = json.loads((reports / "summary.json").read_text())
    assert summary["evidence_count"] == 1
    segments = json.loads((reports / "stages/segments.json").read_text())
    assert segments["evidence"][0]["path"] == (
        "reports/evidence/video_" + SHA_A + "/window_1/preview.mp4")


def test_rejected_range_has_evidence_without_clip_id(tmp_path):
    preview = tmp_path / "rejected.mp4"
    preview.write_bytes(b"rejected-preview")
    evidence = [{"video_id": SHA_B, "range_id": "window_rejected",
                 "kind": "preview", "source_path": str(preview),
                 "source_frame_range": [0, 10], "clip_id": None}]
    _, reports, result = write(tmp_path, run_snapshot(evidence=evidence))
    row = result["evidence"][0]
    assert row["clip_id"] is None
    assert row["path"] == ("reports/evidence/video_" + SHA_B
                           + "/window_rejected/preview.mp4")
    assert (reports / f"evidence/video_{SHA_B}/window_rejected/preview.mp4").is_file()


def test_absolute_working_paths_are_not_required_by_review(tmp_path):
    preview = tmp_path / "segment.mp4"
    preview.write_bytes(b"preview")
    evidence = [{"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
                 "source_path": str(preview)}]
    _, reports, _ = write(tmp_path, run_snapshot(evidence=evidence))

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

    for path in reports.rglob("*.json"):
        for value in strings(json.loads(path.read_text())):
            assert not value.startswith("/work/")
            assert not value.startswith("file://")
    summary = json.loads((reports / "summary.json").read_text())
    assert "path" not in summary["inputs"][0]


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
        write(tmp_path, run_snapshot(evidence=evidence))


def test_summary_keeps_raw_and_effective_quality(tmp_path):
    snapshot = run_snapshot()
    snapshot["inputs"][0]["metrics"] = {
        "readable": True, "frame_count": 30, "quality_status": "passed",
        "quality_reasons": [], "anomalies": {"flicker": []},
        "raw_anomalies": {"flicker": [{"start_frame": 28, "end_frame": 29}]},
        "quality_refinement": {"version": "scene-aware-flicker-v1",
                               "excluded_transition_frames": [29]},
        "hard_boundaries": 0}
    _, reports, _ = write(tmp_path, snapshot)
    summary = json.loads((reports / "summary.json").read_text())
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
    _, reports, _ = write(tmp_path, snapshot)
    summary = json.loads((reports / "summary.json").read_text())
    assert summary["segment_rejections"] == snapshot["segment_rejections"]


def test_qwen_answers_are_kept_and_credentials_redacted(tmp_path):
    snapshot = run_snapshot()
    snapshot["stages"]["qwen"] = {
        "execution": "succeeded", "api_key": "secret-value",
        "results": [{"sample_id": "video_1",
                     "results": [{"analysis_window_id": "window_1",
                                  "observation": {"caption": "沿街道向前"}}]}]}
    _, reports, _ = write(tmp_path, snapshot)
    qwen = json.loads((reports / "stages/qwen.json").read_text())
    assert qwen["results"][0]["results"][0]["observation"]["caption"] == "沿街道向前"
    text = (reports / "stages/qwen.json").read_text()
    assert "secret-value" not in text
    assert "api_key" not in text

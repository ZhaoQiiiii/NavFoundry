"""Per-source reports, evidence scope and source.json."""

import json
from pathlib import Path

import pytest

from video2data.common.storage.local import read_json
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.tasks.evaluation.dataset_statistics.source_reports import (
    build_source_report_snapshots,
    write_source_reports,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHORT_A = "c" * 24
SHORT_B = "d" * 24


def test_report_helpers_are_importable_from_report_common():
    from video2data.tasks.evaluation.dataset_statistics import managed_reports
    from video2data.tasks.evaluation.dataset_statistics.report_common import (
        REPORTS_SCHEMA_VERSION,
        SAFE_NAME,
        SECRET_KEYS,
        copy_evidence,
        input_stage,
        redact,
        safe_name,
        sanitize,
        stage_report,
        video_id,
    )

    for helper in (sanitize, redact, safe_name, video_id, input_stage,
                   copy_evidence, stage_report):
        assert callable(helper)
    assert REPORTS_SCHEMA_VERSION == "zerofoundry-managed-reports-v1"
    assert "api_key" in SECRET_KEYS
    assert SAFE_NAME.fullmatch("safe-name")
    assert managed_reports._sanitize is sanitize
    assert managed_reports._copy_evidence is copy_evidence
    assert managed_reports._stage_report is stage_report


def source_row(video_id, aliases):
    return {"video_id": video_id, "sha256": video_id, "aliases": aliases,
            "input_ids": ["video_" + video_id[:1]], "split": "train"}


def sequence_row(video_id, short, frames, start=0):
    relative = "video_%s/sequence_%s" % (video_id, short)
    return {
        "sequence_id": "sequence_" + short,
        "video_id": video_id,
        "relative_path": relative,
        "source_frame_range": [start, start + frames],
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
        "intrinsics_source": "unavailable",
        "native_intrinsics": False,
        "files": {
            "depth": relative + "/depth.npy",
            "trajectory": relative + "/trajectory.npz",
            "timestamps": relative + "/timestamps.npy",
            "meta": relative + "/meta.json",
            "record": relative + "/record.json",
        },
    }


def sequence_index():
    rows = [sequence_row(SHA_A, SHORT_A, 3),
            sequence_row(SHA_A, SHORT_B, 4, start=10)]
    files = [{"path": path, "size": 1, "sha256": "1" * 64}
             for row in rows for path in row["files"].values()]
    return {
        "schema_version": "zero-foundry/sequence-index",
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export-v1",
        "sources": [source_row(SHA_A, ["a1.mp4", "a2.mp4"]),
                    source_row(SHA_B, ["b.mp4"])],
        "sequences": rows,
        "counts": {"inputs": 3, "videos": 2, "sequences": 2, "frames": 7},
        "files": files,
    }


def input_row(sample_id, sha, status, reasons=None, stages=None,
              origin_name="a.mp4", kind="real", frames=10, pts_range=None):
    return {
        "sample_id": sample_id,
        "source": {"sha256": sha, "origin_name": origin_name, "kind": kind},
        "status": status, "reasons": reasons or [], "stages": stages or {},
        "metrics": {"frame_count": frames, "readable": True,
                    "quality_status": "passed", "quality_reasons": [],
                    "anomalies": {}, "raw_anomalies": None,
                    "quality_refinement": None, "hard_boundaries": 0,
                    "pts_range": pts_range},
    }


def reports_snapshot(evidence=None):
    good_stages = {name: {"execution": "succeeded"} for name in STAGE_ORDER}
    bad_stages = {name: {"execution": "succeeded"} for name in STAGE_ORDER}
    bad_stages["vipe"] = {"execution": "failed",
                          "reason": "vipe_process_failed"}
    return {
        "run_id": "run_1", "elapsed_seconds": 12.5,
        "inputs": [
            input_row("video_a", SHA_A, "succeeded", stages=good_stages,
                      origin_name="a.mp4", kind="real", frames=10,
                      pts_range=[0.0, 0.9]),
            input_row("video_b", SHA_B, "failed", ["vipe_process_failed"],
                      stages=bad_stages, origin_name="b.mp4",
                      kind="generated", frames=5, pts_range=[2.0, 2.4]),
        ],
        "stages": {name: {"execution": "succeeded"} for name in STAGE_ORDER},
        "source_stages": {
            SHA_A: {name: {"execution": "succeeded"}
                    for name in STAGE_ORDER},
            SHA_B: {name: ({"execution": "failed",
                            "reason": "vipe_process_failed"}
                           if name == "vipe"
                           else {"execution": "succeeded"})
                    for name in STAGE_ORDER},
        },
        "source_rejections": {SHA_A: [], SHA_B: ["vipe_process_failed"]},
        "duplicates": [{"video_ids": [SHA_A, SHA_B]}],
        "evidence": evidence or [],
    }


def write_evidence(tmp_path):
    first = tmp_path / "a-preview.mp4"
    second = tmp_path / "b-preview.mp4"
    first.write_bytes(b"a-evidence")
    second.write_bytes(b"b-evidence")
    return [
        {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
         "source_path": str(first), "source_frame_range": [0, 3]},
        {"video_id": SHA_B, "range_id": "window_1", "kind": "preview",
         "source_path": str(second), "source_frame_range": [2, 7]},
    ]


def test_build_source_report_snapshots_scopes_inputs_and_aliases(tmp_path):
    sources = [source_row(SHA_A, ["a1.mp4", "a2.mp4"]),
               source_row(SHA_B, ["b.mp4"])]
    snapshots = build_source_report_snapshots(reports_snapshot(), sources)
    assert set(snapshots) == {SHA_A, SHA_B}
    assert snapshots[SHA_A]["aliases"] == ["a1.mp4", "a2.mp4"]
    assert snapshots[SHA_A]["status"] == "succeeded"
    assert snapshots[SHA_A]["stages"]["vipe"]["execution"] == "succeeded"
    assert snapshots[SHA_A]["pts_range"] == [0.0, 0.9]
    assert snapshots[SHA_B]["status"] == "failed"
    assert snapshots[SHA_B]["stages"]["vipe"]["reason"] == "vipe_process_failed"
    assert snapshots[SHA_B]["rejections"] == ["vipe_process_failed"]
    assert snapshots[SHA_A]["elapsed_seconds"] is None
    assert snapshots[SHA_A]["elapsed_seconds_reason"] == (
        "not_available_for_source")
    assert snapshots[SHA_A]["duplicates"][0]["peers"] == [SHA_B]
    assert snapshots[SHA_A]["duplicates"][0]["root"] == "reports/duplicates.json"


def test_unknown_source_evidence_is_rejected(tmp_path):
    evidence = write_evidence(tmp_path)
    evidence.append({"video_id": "f" * 64, "range_id": "window_x",
                     "kind": "preview", "source_path": str(
                         tmp_path / "a-preview.mp4")})
    with pytest.raises(ValueError, match="unknown_source_evidence"):
        build_source_report_snapshots(
            reports_snapshot(evidence),
            [source_row(SHA_A, ["a1.mp4"]), source_row(SHA_B, ["b.mp4"])])


def test_write_source_reports_scopes_reports_and_evidence(tmp_path):
    staging = tmp_path / "staging"
    result = write_source_reports(
        staging, reports_snapshot(write_evidence(tmp_path)),
        sequence_index(), {"export_color": False})

    assert result["root_reports"] == {
        "summary": "reports/summary.json",
        "duplicates": "reports/duplicates.json"}
    assert set(result["sources"]) == {SHA_A, SHA_B}

    root_summary = read_json(staging / "reports/summary.json")
    assert root_summary["sequence_counts"] == {
        "inputs": 3, "videos": 2, "sequences": 2, "frames": 7}
    assert root_summary["evidence_count"] == 0
    duplicates = read_json(staging / "reports/duplicates.json")
    assert duplicates["groups"] == [{"video_ids": [SHA_A, SHA_B]}]

    source_a = result["sources"][SHA_A]
    assert source_a["source_path"] == "video_%s/source.json" % SHA_A
    assert source_a["review_path"] == "video_%s/review/index.html" % SHA_A
    assert source_a["status"] == "succeeded"
    assert source_a["counts"] == {"sequences": 2, "frames": 7}
    source_json = read_json(staging / source_a["source_path"])
    assert source_json["origin_name"] == "a.mp4"
    assert source_json["aliases"] == ["a1.mp4", "a2.mp4"]
    assert source_json["source_type"] == "real"
    assert source_json["status"] == "succeeded"
    assert source_json["pts_range"] == [0.0, 0.9]
    source_summary = read_json(staging / ("video_%s/reports/summary.json"
                                % SHA_A))
    assert source_summary["sequence_counts"] == {
        "inputs": 2, "videos": 1, "sequences": 2, "frames": 7}
    assert source_summary["input_counts"]["total"] == 1
    stage = read_json(staging / ("video_%s/reports/stages/vipe.json" % SHA_A))
    assert stage["execution"] == "succeeded"
    sampling = read_json(
        staging / ("video_%s/reports/stages/sampling.json" % SHA_A))
    assert sampling["execution"] == "not_executed"
    assert sampling["reason"] == "deferred_to_training"

    source_b = result["sources"][SHA_B]
    assert source_b["status"] == "failed"
    assert source_b["counts"] == {"sequences": 0, "frames": 0}
    source_b_json = read_json(staging / source_b["source_path"])
    assert source_b_json["source_type"] == "generated"
    assert source_b_json["rejections"] == ["vipe_process_failed"]
    source_b_stage = read_json(
        staging / ("video_%s/reports/stages/vipe.json" % SHA_B))
    assert source_b_stage["execution"] == "failed"
    assert source_b_stage["reason"] == "vipe_process_failed"
    local_duplicates = read_json(
        staging / ("video_%s/reports/stages/duplicates.json" % SHA_B))
    assert local_duplicates["groups"][0]["peers"] == [SHA_A]
    assert local_duplicates["root"] == "reports/duplicates.json"

    evidence = {row["video_id"]: row for row in result["evidence"]}
    assert evidence[SHA_A]["path"] == (
        "video_%s/reports/evidence/video_%s/window_1/preview.mp4"
        % (SHA_A, SHA_A))
    assert evidence[SHA_B]["path"] == (
        "video_%s/reports/evidence/video_%s/window_1/preview.mp4"
        % (SHA_B, SHA_B))
    assert (staging / evidence[SHA_A]["path"]).read_bytes() == b"a-evidence"
    assert (staging / evidence[SHA_B]["path"]).read_bytes() == b"b-evidence"


def test_raw_duplicate_pairs_are_normalized_to_video_groups(tmp_path):
    staging = tmp_path / "staging"
    snapshot = reports_snapshot()
    snapshot.pop("duplicates", None)
    snapshot["stages"]["duplicates"] = {
        "execution": "succeeded", "metrics": {"duplicate_pairs": 1},
        "groups": {"execution": "succeeded", "phash_distance": 8,
                   "pairs": [{"left": "video_a", "right": "video_b",
                              "type": "exact_duplicate"}],
                   "scope": "temporal_phash_candidate_not_semantic_dedup"}}
    result = write_source_reports(
        staging, snapshot, sequence_index(), {"export_color": False})
    duplicates = read_json(staging / "reports/duplicates.json")
    assert duplicates["groups"][0]["video_ids"] == [SHA_A, SHA_B]
    assert duplicates["groups"][0]["pairs"][0]["left"] == SHA_A
    assert duplicates["groups"][0]["pairs"][0]["right"] == SHA_B
    assert result["sources"][SHA_A]["status"] == "succeeded"
    for video_id, peer in ((SHA_A, SHA_B), (SHA_B, SHA_A)):
        local = read_json(
            staging / ("video_%s/reports/stages/duplicates.json" % video_id))
        assert local["groups"][0]["peers"] == [peer]
        assert local["groups"][0]["root"] == "reports/duplicates.json"


def test_source_stage_metrics_do_not_copy_batch_totals(tmp_path):
    staging = tmp_path / "staging"
    snapshot = reports_snapshot()
    snapshot["stages"]["vipe"] = {
        "execution": "failed", "reason": "vipe_process_failed",
        "thresholds": {"min_free_memory_mb": 4096},
        "metrics": {"inputs": 2, "succeeded": 1, "failed": 1},
        "results": [{"sample_id": "video_a", "execution": "succeeded"},
                    {"sample_id": "video_b", "execution": "failed"}]}
    write_source_reports(
        staging, snapshot, sequence_index(), {"export_color": False})
    source_a = read_json(staging / ("video_%s/reports/stages/vipe.json"
                                    % SHA_A))
    assert source_a["metrics"] == {"inputs": 1, "succeeded": 1,
                                   "failed": 0, "blocked": 0}
    assert source_a["thresholds"] == {"min_free_memory_mb": 4096}
    assert [row["sample_id"] for row in source_a["results"]] == ["video_a"]
    source_b = read_json(staging / ("video_%s/reports/stages/vipe.json"
                                    % SHA_B))
    assert source_b["metrics"] == {"inputs": 1, "succeeded": 0,
                                   "failed": 1, "blocked": 0}
    assert [row["sample_id"] for row in source_b["results"]] == ["video_b"]


def test_source_summary_keeps_its_own_rejections(tmp_path):
    staging = tmp_path / "staging"
    snapshot = reports_snapshot()
    snapshot["sequence_rejections"] = [
        {"sequence_id": "sequence_" + "e" * 24, "video_id": SHA_A,
         "source_frame_range": [0, 2], "reason": "unverified_scale"}]
    write_source_reports(
        staging, snapshot, sequence_index(), {"export_color": False})
    summary = read_json(staging / ("video_%s/reports/summary.json" % SHA_A))
    assert summary["sequence_rejections"] == snapshot["sequence_rejections"]
    assert any("unverified_scale" in question
               for question in summary["review_questions"])
    summary_b = read_json(staging / ("video_%s/reports/summary.json" % SHA_B))
    assert summary_b["sequence_rejections"] == []

"""Sequence reports: every input, deferred sampling and intrinsics evidence."""

import json

import pytest

from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    DERIVED_STAGES,
    STAGE_ORDER,
    write_sequence_reports,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHORT = "c" * 24


def sequence_row(sequence_id=None, video_id=SHA_A, frames=3,
                 intrinsics_source="unavailable", native_intrinsics=False):
    sequence_id = sequence_id or "sequence_" + SHORT
    relative = f"video_{video_id}/clip_{SHORT}"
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
                files.append({"path": path, "size": 10,
                              "sha256": "1" * 64})
    return {
        "schema_version": "zero-foundry/sequence-index-v1",
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export-v1",
        "sources": [{"video_id": SHA_A, "sha256": SHA_A,
                     "aliases": ["a.mp4"], "input_ids": ["sample_1"],
                     "split": "train"}],
        "sequences": rows,
        "counts": {"inputs": 1, "videos": 1, "sequences": len(rows),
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
            input_row("video_2", SHA_B, "rejected", ["unreadable_source"],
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
    result = write_sequence_reports(
        staging, snapshot or run_snapshot(), index or sequence_index(),
        {"dataset_id": "dataset_" + "0" * 24})
    return staging / "reports", result


def test_sequence_reports_include_failed_inputs(tmp_path):
    reports, result = write(tmp_path)
    summary = json.loads((reports / "summary.json").read_text())
    statuses = {row["sample_id"]: row["status"] for row in summary["inputs"]}
    assert statuses == {"video_1": "succeeded", "video_2": "rejected",
                        "video_3": "failed"}
    assert summary["input_counts"]["total"] == 3
    assert summary["sequence_counts"] == {"inputs": 1, "videos": 1,
                                          "sequences": 1, "frames": 3}
    assert summary["window_counts"] is None
    assert "samples" not in summary["sequence_counts"]
    assert summary["dataset_id"] == "dataset_" + "0" * 24
    for name in STAGE_ORDER + DERIVED_STAGES:
        assert (reports / "stages" / (name + ".json")).is_file()
    assert result["reports"]["geometry"] == "reports/stages/geometry.json"
    assert result["reports"]["sampling"] == "reports/stages/sampling.json"


def test_sampling_is_deferred_not_zero_success(tmp_path):
    reports, _ = write(tmp_path)
    sampling = json.loads((reports / "stages/sampling.json").read_text())
    assert sampling["execution"] == "not_executed"
    assert sampling["reason"] == "deferred_to_zerowam"
    assert sampling["metrics"]["windows"] is None
    assert "samples" not in sampling["metrics"]
    for row in sampling["sequences"]:
        assert row["windows"] is None
    assert "samples" not in json.dumps(sampling)


def test_unverified_native_intrinsics_reason_is_reported(tmp_path):
    index = sequence_index([sequence_row(
        intrinsics_source="unavailable", native_intrinsics=True)])
    reports, _ = write(tmp_path, index=index)
    geometry = json.loads((reports / "stages/geometry.json").read_text())
    assert geometry["intrinsics_rejections"] == [{
        "sequence_id": "sequence_" + SHORT,
        "reason": "unverified_native_intrinsics"}]
    assert geometry["metrics"]["unverified_native_intrinsics"] == 1


def test_sequence_scale_rejection_reason_is_reported(tmp_path):
    snapshot = run_snapshot()
    snapshot["sequence_rejections"] = [{
        "sequence_id": "sequence_" + "e" * 24, "video_id": SHA_A,
        "source_frame_range": [0, 2], "reason": "unverified_scale"}]
    reports, _ = write(tmp_path, snapshot)
    geometry = json.loads((reports / "stages/geometry.json").read_text())
    assert geometry["scale_rejections"][0]["reason"] == "unverified_scale"
    summary = json.loads((reports / "summary.json").read_text())
    assert any("unverified_scale" in question
               for question in summary["review_questions"])


def test_evidence_deduplication_still_rejects_conflicts(tmp_path):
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

    reports, result = write(
        tmp_path / "dedup", run_snapshot(evidence=[
            {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
             "source_path": str(first)},
            {"video_id": SHA_A, "range_id": "window_1", "kind": "preview",
             "source_path": str(first)},
        ]))
    assert len(result["evidence"]) == 1
    assert (reports / f"evidence/video_{SHA_A}/window_1/preview.mp4").is_file()

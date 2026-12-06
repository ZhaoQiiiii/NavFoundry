"""Scene-aware flicker refinement: a derived quality view without re-decoding."""
from copy import deepcopy

import pytest

from drone_pipeline.tasks.evaluation.manifest_validate.video import (
    validate_quality_refinement,
)
from drone_pipeline.tasks.processing.filter.media_quality_filter.scene_refinement import (
    effective_quality,
)


def quality_dict(flicker=None, anomalies=None, status="needs_review", frame_count=100,
                 hard_boundaries=None, readable=True, reasons=None):
    return {"execution": "succeeded", "readable": readable, "status": status,
            "frame_count": frame_count,
            "pts": [index / 10.0 for index in range(frame_count)],
            "reasons": reasons or [], "hard_boundaries": hard_boundaries or [],
            "anomalies": anomalies if anomalies is not None
            else {"flicker": flicker or []}}


def analysis(candidates, execution="succeeded"):
    return {"execution": execution, "scene_candidates": candidates}


def spans_frames(spans):
    return [frame for span in spans
            for frame in range(span["start_frame"], span["end_frame"] + 1)]


def test_hard_cut_removes_only_crossing_flicker_frame():
    raw = quality_dict([{"start_frame": 29, "end_frame": 31,
                         "start_pts": 2.9, "end_pts": 3.1}])
    original = deepcopy(raw)
    result = effective_quality(
        raw, analysis([{"frame": 30, "detectors": ["adaptive"]}]))
    assert raw == original
    assert [(span["start_frame"], span["end_frame"])
            for span in result["anomalies"]["flicker"]] == [(29, 29), (31, 31)]
    assert [(span["start_frame"], span["end_frame"])
            for span in result["raw_anomalies"]["flicker"]] == [(29, 31)]
    assert result["quality_refinement"] == {
        "version": "scene-aware-flicker-v1",
        "excluded_transition_frames": [30]}
    assert result["status"] == "needs_review"


def test_detector_and_boundary_rules_keep_other_flicker():
    raw = quality_dict(
        [{"start_frame": 10, "end_frame": 10},
         {"start_frame": 30, "end_frame": 30},
         {"start_frame": 50, "end_frame": 50},
         {"start_frame": 70, "end_frame": 70}],
        hard_boundaries=[{"frame": 70, "reason": "time_gap"}])
    result = effective_quality(raw, analysis([
        {"frame": 30, "detectors": ["content"]},
        {"frame": 50, "detectors": ["fade"]}]))
    assert spans_frames(result["anomalies"]["flicker"]) == [10, 50]
    assert result["quality_refinement"]["excluded_transition_frames"] == [30, 70]
    assert result["status"] == "needs_review"


def test_other_anomalies_or_boundaries_keep_needs_review():
    suppressed = quality_dict([{"start_frame": 30, "end_frame": 30}])
    hard_cut = analysis([{"frame": 30, "detectors": ["adaptive"]}])
    assert effective_quality(suppressed, hard_cut)["status"] == "passed"
    with_dark = quality_dict(
        [{"start_frame": 29, "end_frame": 30}],
        anomalies={"flicker": [{"start_frame": 29, "end_frame": 30}],
                   "dark": [{"start_frame": 0, "end_frame": 2}]})
    assert effective_quality(with_dark, hard_cut)["status"] == "needs_review"
    far_flash = quality_dict([{"start_frame": 10, "end_frame": 10}])
    assert effective_quality(far_flash, hard_cut)["status"] == "needs_review"
    boundary = quality_dict([], hard_boundaries=[{"frame": 40, "reason": "time_reset"}])
    assert effective_quality(boundary, hard_cut)["status"] == "needs_review"


@pytest.mark.parametrize("status,readable,reasons", [
    ("rejected", True, []),
    ("rejected", False, ["continuous_decode_failed"]),
    ("needs_review", False, []),
])
def test_rejected_or_unreadable_source_is_never_promoted(status, readable, reasons):
    raw = quality_dict([{"start_frame": 29, "end_frame": 30}], status=status,
                       readable=readable, reasons=reasons)
    result = effective_quality(
        raw, analysis([{"frame": 30, "detectors": ["adaptive"]}]))
    assert result["status"] == status


def test_missing_analysis_keeps_original_judgement_without_refinement():
    raw = quality_dict([{"start_frame": 29, "end_frame": 30}])
    original = deepcopy(raw)
    for value in ({"execution": "failed"}, {"execution": "succeeded"}):
        result = effective_quality(raw, value)
        assert result["status"] == original["status"]
        assert result["anomalies"] == original["anomalies"]
        assert result["raw_anomalies"] == original["anomalies"]
        assert "quality_refinement" not in result


def test_excluded_frames_are_unique_sorted_and_bounded():
    raw = quality_dict([], frame_count=50)
    result = effective_quality(raw, analysis([
        {"frame": 30, "detectors": ["adaptive"]},
        {"frame": 30, "detectors": ["content"]},
        {"frame": 500, "detectors": ["content"]},
        {"frame": -1, "detectors": ["content"]},
        {"frame": 10, "detectors": ["fade"]}]))
    assert result["quality_refinement"]["excluded_transition_frames"] == [30]
    assert result["status"] == "passed"


def test_verifier_recomputes_refinement_and_effective_verdict():
    raw = quality_dict([{"start_frame": 29, "end_frame": 31}])
    ana = analysis([{"frame": 30, "detectors": ["adaptive"]}])
    effective = effective_quality(raw, ana)
    row = {"quality": raw,
           "analysis": dict(ana, quality_refinement=effective["quality_refinement"]),
           "quality_info": {"status": effective["status"],
                            "anomalies": effective["anomalies"]}}
    validate_quality_refinement(row)

    tampered = deepcopy(row)
    tampered["analysis"]["quality_refinement"]["excluded_transition_frames"] = [31]
    with pytest.raises(ValueError, match="quality_refinement_mismatch"):
        validate_quality_refinement(tampered)

    tampered_verdict = deepcopy(row)
    tampered_verdict["quality_info"]["status"] = "passed"
    with pytest.raises(ValueError, match="quality_refinement_mismatch"):
        validate_quality_refinement(tampered_verdict)

    old = {"quality": raw, "analysis": analysis([]),
           "quality_info": {"status": "needs_review",
                            "anomalies": raw["anomalies"]}}
    validate_quality_refinement(old)


def test_verifier_skips_refinement_from_another_rule_version():
    raw = quality_dict([{"start_frame": 29, "end_frame": 31}])
    ana = analysis([{"frame": 30, "detectors": ["adaptive"]}])
    row = {"quality": raw,
           "analysis": dict(ana, quality_refinement={
               "version": "scene-aware-flicker-v0",
               "excluded_transition_frames": [31]}),
           "quality_info": {"status": "needs_review",
                            "anomalies": raw["anomalies"]}}
    validate_quality_refinement(row)

"""Derive a scene-aware quality view from existing intervals and candidates.

Flicker is measured as the brightness delta against the previous frame. A hard
cut or a PTS discontinuity makes that single comparison meaningless, so the
flicker flag on the boundary frame is removed. No video is decoded here and no
boundary neighbourhood is suppressed.
"""
from copy import deepcopy

SCENE_REFINEMENT_VERSION = "scene-aware-flicker-v1"
HARD_CUT_DETECTORS = frozenset({"content", "adaptive"})


def _frames_from_spans(spans):
    frames = set()
    for span in spans or []:
        start = span.get("start_frame")
        end = span.get("end_frame")
        if type(start) is int and type(end) is int and end >= start:
            frames.update(range(start, end + 1))
    return frames


def _spans_from_frames(frames, pts):
    spans = []
    for frame in sorted(frames):
        if spans and frame == spans[-1]["end_frame"] + 1:
            spans[-1]["end_frame"] = frame
            if pts is not None:
                spans[-1]["end_pts"] = pts[frame]
            continue
        span = {"start_frame": frame, "end_frame": frame}
        if pts is not None:
            span["start_pts"] = pts[frame]
            span["end_pts"] = pts[frame]
        spans.append(span)
    return spans


def _transition_frames(quality, analysis):
    excluded = set()
    for candidate in analysis.get("scene_candidates") or []:
        frame = candidate.get("frame")
        detectors = candidate.get("detectors") or []
        if type(frame) is int and any(
                name in HARD_CUT_DETECTORS for name in detectors):
            excluded.add(frame)
    for boundary in quality.get("hard_boundaries") or []:
        frame = boundary.get("frame") if isinstance(boundary, dict) else boundary
        if type(frame) is int:
            excluded.add(frame)
    frame_count = quality.get("frame_count")
    pts = quality.get("pts")
    if type(frame_count) is not int and isinstance(pts, list):
        frame_count = len(pts)
    if type(frame_count) is int:
        excluded = {frame for frame in excluded if 0 <= frame < frame_count}
    return sorted(excluded)


def _usable(analysis):
    return (isinstance(analysis, dict)
            and analysis.get("execution") == "succeeded"
            and isinstance(analysis.get("scene_candidates"), list))


def effective_quality(quality, analysis):
    """Return a derived quality view; the input dicts are never modified."""
    quality = quality or {}
    analysis = analysis or {}
    refined = deepcopy(quality)
    raw_anomalies = deepcopy(quality.get("anomalies") or {})
    refined["raw_anomalies"] = raw_anomalies
    if not _usable(analysis):
        return refined
    excluded = _transition_frames(quality, analysis)
    pts = quality.get("pts")
    if not isinstance(pts, list):
        pts = None
    flicker_frames = _frames_from_spans(raw_anomalies.get("flicker") or [])
    if pts is not None and any(frame >= len(pts) for frame in flicker_frames):
        pts = None
    refined_anomalies = deepcopy(raw_anomalies)
    refined_anomalies["flicker"] = _spans_from_frames(
        flicker_frames - set(excluded), pts)
    refined["anomalies"] = refined_anomalies
    refined["quality_refinement"] = {
        "version": SCENE_REFINEMENT_VERSION,
        "excluded_transition_frames": excluded}
    original_status = quality.get("status")
    if (quality.get("readable") is False or original_status == "rejected"
            or quality.get("reasons")):
        refined["status"] = original_status or "rejected"
    elif any(refined_anomalies.values()) or quality.get("hard_boundaries"):
        refined["status"] = "needs_review"
    else:
        refined["status"] = "passed"
    return refined

"""相机轨迹的数值、时间与证据检查；结构通过不等于物理精度通过。

每个分析窗口是独立坐标域；来源轨迹与窗口估计不合并。内参单位必须明确，
未知单位只记录缺项，不默认按像素使用。独立的图像对应检查只作为复核证据：
纯旋转、低视差、动态占比高或匹配不足时记录不适用，不把匹配失败当成物理错误。
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from video2data.shared.storage.local import digest, read_json, sha256

SCHEMA_VERSION = "geometry-quality-v1"
INTRINSICS_UNITS = {"pixels", "normalized_by_source_width_height"}

DEFAULT_POLICY = {
    "schema_version": "geometry-quality-policy-v1",
    "thresholds_version": "uncalibrated-v1",
    "calibrated": False,
    "rotation_atol": 5e-3,
    "homogeneous_atol": 1e-6,
    "pts_tolerance_seconds": 1e-6,
    "jump_median_factor": 10.0,
    "jump_absolute_floor": 1e-6,
    "epipolar": {
        "enabled": True,
        "max_pairs": 3,
        "min_matches": 30,
        "min_inlier_ratio": 0.5,
        "max_sampson_median_px": 2.0,
        "ransac_threshold_px": 1.5,
        "orb_features": 2000,
    },
}


def merged_policy(policy):
    merged = json.loads(json.dumps(DEFAULT_POLICY))
    for key, value in (policy or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def merged_epipolar(policy):
    return json.loads(json.dumps(DEFAULT_POLICY["epipolar"])) | dict((policy or {}).get("epipolar") or {})


def _matrix(value):
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return matrix if matrix.shape == (4, 4) else None


def validate_pts(pts):
    if not isinstance(pts, (list, tuple)) or not pts:
        return [], ["pts_missing"]
    values = []
    for value in pts:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return [], ["nonfinite_pts"]
        values.append(float(value))
    return values, []


def validate_frame_map(frame_map):
    if not isinstance(frame_map, list) or not frame_map:
        raise ValueError("frame_map_invalid")
    rows = []
    for row in frame_map:
        if not isinstance(row, dict):
            raise ValueError("frame_map_invalid")
        local, source = row.get("local_frame_index"), row.get("source_frame_index")
        if type(local) is not int or type(source) is not int or local < 0 or source < 0:
            raise ValueError("frame_map_invalid")
        rows.append({"source_frame_index": source, "local_frame_index": local})
    if any(b["local_frame_index"] <= a["local_frame_index"] for a, b in zip(rows, rows[1:])):
        raise ValueError("frame_map_invalid")
    if any(b["source_frame_index"] <= a["source_frame_index"] for a, b in zip(rows, rows[1:])):
        raise ValueError("frame_map_invalid")
    return rows


def recover_bundle_media(bundle_dir, sample_id):
    """从冻结发布包恢复内参单位、图像尺寸与视频引用；摘要不符则不恢复。"""
    bundle = Path(bundle_dir)
    manifest_path, samples_path = bundle / "dataset_manifest.json", bundle / "samples.jsonl"
    if not manifest_path.is_file() or not samples_path.is_file():
        return {"missing": ["bundle_manifest_or_samples_missing"]}
    manifest = read_json(manifest_path)
    if manifest.get("sample_manifest_sha256") != sha256(samples_path):
        return {"missing": ["bundle_manifest_digest_mismatch"]}
    rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    row = next((item for item in rows if item.get("sample_id") == sample_id), None)
    if row is None:
        return {"missing": ["bundle_sample_missing"]}
    recovered, missing = {}, []
    shots = [shot for shot in (row.get("vipe") or {}).get("shots") or []
             if shot.get("execution") == "succeeded"]
    units = None
    candidates = {shot.get("intrinsics_units") for shot in shots}
    if len(candidates) == 1:
        units = candidates.pop()
    if units:
        recovered["intrinsics_units"] = units
    stream = (row.get("quality") or {}).get("stream") or {}
    if stream.get("width") and stream.get("height"):
        recovered["image_size"] = {"width": int(stream["width"]), "height": int(stream["height"])}
    source = row.get("source") or {}
    source_path = source.get("path")
    if source_path and Path(source_path).is_file():
        recovered["video_path"] = source_path
    else:
        register = (row.get("register") or {}).get("artifact_dir")
        if register:
            candidates = sorted((bundle / register).glob("*/video.mp4"))
            if candidates:
                recovered["video_path"] = str(candidates[0])
    if source.get("sha256"):
        recovered["video_sha256"] = source["sha256"]
        recovered["source_reference"] = {"sample_id": sample_id, "source_sha256": source["sha256"],
                                         "dataset_version": manifest.get("dataset_version")}
    if not recovered.get("intrinsics_units"):
        missing.append("intrinsics_units_unknown")
    recovered["missing"] = missing
    return recovered


def validate_media(media):
    raw = dict(media or {})
    recovered = {}
    if raw.get("bundle_dir") and raw.get("sample_id"):
        recovered = recover_bundle_media(raw["bundle_dir"], raw["sample_id"])
    missing = list(recovered.pop("missing", []))
    merged = dict(raw)
    for key, value in recovered.items():
        if key not in merged or merged[key] in (None, {}, "", "unknown"):
            merged[key] = value
    video, image_size = None, None
    video_path_text, video_sha = None, None
    path_value = merged.get("video_path")
    if not path_value:
        missing.append("video_path_missing")
    else:
        path = Path(path_value)
        if not path.is_absolute() or not path.is_file() or path.is_symlink():
            missing.append("video_path_invalid")
        else:
            video_path_text = str(path)
            actual = sha256(path)
            video_sha = actual
            expected = merged.get("video_sha256") or (merged.get("source_reference") or {}).get("source_sha256")
            if not expected:
                missing.append("video_hash_reference_missing")
            elif actual != expected:
                missing.append("video_hash_mismatch")
            else:
                video = {"path": str(path), "sha256": actual, "exists": True}
    size = merged.get("image_size")
    if isinstance(size, dict) and all(type(size.get(key)) is int and size.get(key) > 0 for key in ("width", "height")):
        image_size = {"width": size["width"], "height": size["height"]}
    else:
        missing.append("image_size_missing")
    units = merged.get("intrinsics_units")
    if units not in INTRINSICS_UNITS:
        missing.append("intrinsics_units_unknown")
        units = None
    frame_map = merged.get("frame_map")
    if frame_map is not None:
        try:
            frame_map = validate_frame_map(frame_map)
        except ValueError:
            missing.append("frame_map_invalid")
            frame_map = None
    elif merged.get("clip"):
        missing.append("frame_mapping_missing")
        frame_map = None
    else:
        frame_map = {"kind": "identity"}
    reference = merged.get("source_reference")
    if not isinstance(reference, dict):
        missing.append("source_reference_missing")
        reference = None
    return {"video": video, "video_path": video_path_text, "video_sha256": video_sha or merged.get("video_sha256"),
            "image_size": image_size, "intrinsics_units": units, "frame_map": frame_map,
            "source_reference": reference}, list(dict.fromkeys(missing))


def find_window(record, analysis_windows):
    window_id = record.get("window_id") or record.get("analysis_window_id")
    if window_id:
        return next((window for window in analysis_windows if window.get("window_id") == window_id), None)
    start, end = record.get("start_frame"), record.get("end_frame_exclusive")
    if start is not None and end is not None:
        return next((window for window in analysis_windows
                     if window.get("start_frame") == start and window.get("end_frame_exclusive") == end), None)
    return None


def parse_rows(rows, pts, window, policy):
    errors = []
    if not isinstance(rows, list) or not rows:
        return [], ["pose_rows_missing"]
    parsed, previous_index, previous_pts = [], None, None
    for row in rows:
        if not isinstance(row, dict):
            errors.append("pose_row_invalid")
            continue
        index = row.get("source_frame_index")
        if type(index) is not int:
            errors.append("pose_frame_index_invalid")
            continue
        if not 0 <= index < len(pts):
            errors.append("pose_frame_index_out_of_range")
            continue
        if previous_index is not None and index <= previous_index:
            errors.append("pose_frame_index_not_increasing")
        stored_pts = row.get("source_pts_seconds")
        if isinstance(stored_pts, bool) or not isinstance(stored_pts, (int, float)) or not math.isfinite(stored_pts):
            errors.append("pose_pts_invalid")
            stored_pts = None
        elif abs(float(stored_pts) - pts[index]) > policy["pts_tolerance_seconds"]:
            errors.append("pose_pts_mismatch")
        if previous_pts is not None and pts[index] <= previous_pts:
            errors.append("pts_not_increasing")
        matrix = _matrix(row.get("c2w"))
        if matrix is None or not np.isfinite(matrix).all():
            errors.append("nonfinite_pose")
        else:
            rotation = matrix[:3, :3]
            if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=policy["rotation_atol"])
                    or abs(float(np.linalg.det(rotation)) - 1) > policy["rotation_atol"]):
                errors.append("rotation_matrix_invalid")
            if not np.allclose(matrix[3], [0, 0, 0, 1], atol=policy["homogeneous_atol"]):
                errors.append("pose_homogeneous_invalid")
        intrinsics = row.get("intrinsics")
        try:
            intrinsics = np.asarray(intrinsics, dtype=float)
        except (TypeError, ValueError):
            intrinsics = None
        if intrinsics is None or intrinsics.shape != (4,) or not np.isfinite(intrinsics).all():
            errors.append("intrinsics_invalid")
        elif intrinsics[0] <= 0 or intrinsics[1] <= 0:
            errors.append("focal_invalid")
        if window and not (window["start_frame"] <= index < window["end_frame_exclusive"]):
            errors.append("pose_outside_window")
        parsed.append({"source_frame_index": index,
                       "source_pts_seconds": float(stored_pts) if stored_pts is not None else None,
                       "c2w": matrix.tolist() if matrix is not None else None,
                       "intrinsics": intrinsics.tolist() if intrinsics is not None and intrinsics.shape == (4,) else None})
        previous_index, previous_pts = index, pts[index]
    return parsed, list(dict.fromkeys(errors))


def jump_candidates(parsed, policy):
    positions = [np.asarray(row["c2w"])[:3, 3] for row in parsed if row["c2w"] is not None]
    if len(positions) < 2:
        return []
    displacements = np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=1)
    threshold = max(float(np.median(displacements)) * policy["jump_median_factor"], policy["jump_absolute_floor"])
    return [parsed[offset + 1]["source_frame_index"] for offset, value in enumerate(displacements)
            if value > threshold]


def _scale_status(record, trajectory):
    for source in (record, trajectory):
        value = source.get("scale")
        if isinstance(value, str) and value:
            return value
        if isinstance(value, dict):
            if value.get("metric_scale") not in (None, 0, False):
                return "model_metric_scale_unvalidated"
            if value.get("policy"):
                return str(value["policy"])
            if value.get("source"):
                return "model_" + str(value["source"])
    return "unknown"


def _metric_truth(record, trajectory):
    for source in (record, trajectory):
        if "metric_ground_truth" in source:
            return bool(source["metric_ground_truth"])
    return False


def resolve_units(record, trajectory, media):
    for candidate in (record.get("intrinsics_units"), trajectory.get("intrinsics_units"),
                      media.get("intrinsics_units")):
        if candidate in INTRINSICS_UNITS:
            return candidate
    return None


def convert_intrinsics(values, units, image_size):
    if values is None or units is None or image_size is None:
        return None
    fx, fy, cx, cy = values
    if units == "pixels":
        return [fx, fy, cx, cy]
    return [fx * image_size["width"], fy * image_size["height"],
            cx * image_size["width"], cy * image_size["height"]]


def build_domain(record, trajectory, pts, analysis_windows, media, policy, source_id, pts_errors=()):
    window = find_window(record, analysis_windows)
    parsed, row_errors = parse_rows(record.get("rows"), pts, window, policy)
    errors = list(dict.fromkeys(list(pts_errors) + row_errors))
    units = resolve_units(record, trajectory, media)
    missing = []
    if units is None:
        missing.append("intrinsics_units_unknown")
    if units == "normalized_by_source_width_height" and media.get("image_size") is None:
        missing.append("image_size_missing")
    if not window and (record.get("window_id") or record.get("analysis_window_id")):
        missing.append("analysis_window_missing")
    pixels = convert_intrinsics(parsed[0]["intrinsics"], units, media.get("image_size")) if parsed else None
    accepted = bool(parsed) and not errors
    frame_range = [parsed[0]["source_frame_index"], parsed[-1]["source_frame_index"]] if parsed else None
    coverage = None
    if frame_range and frame_range[1] > frame_range[0]:
        coverage = len(parsed) / (frame_range[1] - frame_range[0] + 1)
    elif frame_range:
        coverage = 1.0
    origin = record.get("origin") or trajectory.get("origin") or "unknown"
    window_id = record.get("window_id") or record.get("analysis_window_id") or (window or {}).get("window_id")
    backend = record.get("backend") or trajectory.get("backend")
    coordinate_frame_id = "domain_" + digest([source_id, window_id or "single", origin,
                                              backend or ""])[:16]
    jumps = jump_candidates(parsed, policy) if accepted else []
    return {
        "coordinate_frame_id": coordinate_frame_id,
        "window_id": window_id,
        "analysis_window": window,
        "status": "accepted" if accepted else "rejected",
        "origin": origin,
        "backend": backend,
        "camera_axes": record.get("camera_axes") or trajectory.get("camera_axes") or "unknown",
        "pose_format": record.get("pose_format") or trajectory.get("pose_format") or "c2w_4x4",
        "rows": parsed if accepted else [],
        "row_count": len(parsed),
        "frame_range": frame_range,
        "valid_ranges": [frame_range] if accepted and frame_range else [],
        "intrinsics": {"units": units, "pixels": pixels, "image_size": media.get("image_size")},
        "scale_status": _scale_status(record, trajectory),
        "scale_domain_id": "scale_" + digest([source_id, origin, coordinate_frame_id])[:16],
        "metric_ground_truth": _metric_truth(record, trajectory),
        "checks": {"errors": errors, "row_count": len(parsed), "coverage_ratio": coverage,
                   "jump_candidate_rows": jumps,
                   "thresholds_version": policy["thresholds_version"], "calibrated": policy["calibrated"]},
        "missing": missing,
        "applicability": {"numeric": "supported" if accepted else "unsupported",
                          "physical_accuracy": "not_verified", "strict_eligibility": "not_granted"},
    }


def select_pairs(rows, max_pairs):
    if len(rows) < 2:
        return []
    step = max(1, (len(rows) - 1) // max_pairs)
    return [(rows[offset], rows[offset + 1]) for offset in range(0, len(rows) - 1, step)][:max_pairs]


def _read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = capture.read()
    return frame if ok else None


def _read_frames(video_path, pairs, frame_map):
    if frame_map is None:
        return None
    if isinstance(frame_map, list):
        mapping = {row["source_frame_index"]: row["local_frame_index"] for row in frame_map}
    elif isinstance(frame_map, dict) and frame_map.get("kind") == "identity":
        mapping = None
    else:
        return None
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return None
    try:
        frames = []
        for first, second in pairs:
            if mapping is None:
                local_first, local_second = first["source_frame_index"], second["source_frame_index"]
            else:
                local_first = mapping.get(first["source_frame_index"])
                local_second = mapping.get(second["source_frame_index"])
                if local_first is None or local_second is None:
                    return None
            frame_a, frame_b = _read_frame(capture, local_first), _read_frame(capture, local_second)
            if frame_a is None or frame_b is None:
                return None
            frames.append((frame_a, frame_b))
        return frames
    finally:
        capture.release()


def _sampson_median(matrix, points_a, points_b, mask):
    homogeneous_a = np.hstack([points_a, np.ones((len(points_a), 1))])
    homogeneous_b = np.hstack([points_b, np.ones((len(points_b), 1))])
    lines_b = homogeneous_a @ matrix.T
    lines_a = homogeneous_b @ matrix
    numerator = np.sum(homogeneous_b * lines_b, axis=1) ** 2
    denominator = lines_b[:, 0] ** 2 + lines_b[:, 1] ** 2 + lines_a[:, 0] ** 2 + lines_a[:, 1] ** 2
    valid = (mask.ravel() == 1) & (denominator > 0)
    if not valid.any():
        return None
    return float(np.median(np.sqrt(numerator[valid] / denominator[valid])))


def _match_pair(frame_a, frame_b, cfg):
    orb = cv2.ORB_create(nfeatures=int(cfg["orb_features"]))
    keypoints_a, descriptors_a = orb.detectAndCompute(cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY), None)
    keypoints_b, descriptors_b = orb.detectAndCompute(cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY), None)
    if descriptors_a is None or descriptors_b is None:
        return {"matches": 0, "inliers": 0, "inlier_ratio": 0.0, "sampson_median_px": None}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [first for first, second in matches if first.distance < 0.75 * second.distance]
    if len(good) < cfg["min_matches"]:
        return {"matches": len(good), "inliers": 0, "inlier_ratio": 0.0, "sampson_median_px": None}
    points_a = np.float32([keypoints_a[item.queryIdx].pt for item in good])
    points_b = np.float32([keypoints_b[item.trainIdx].pt for item in good])
    matrix, mask = cv2.findFundamentalMat(points_a, points_b, cv2.FM_RANSAC,
                                          cfg["ransac_threshold_px"], 0.99)
    if matrix is None or mask is None:
        return {"matches": len(good), "inliers": 0, "inlier_ratio": 0.0, "sampson_median_px": None}
    inliers = int(mask.sum())
    return {"matches": len(good), "inliers": inliers, "inlier_ratio": inliers / len(good),
            "sampson_median_px": _sampson_median(matrix, points_a, points_b, mask)}


def correspondence_evidence(stats, policy):
    cfg = merged_epipolar(policy)
    if stats.get("matches", 0) < cfg["min_matches"]:
        return {"status": "not_applicable", "reason": "insufficient_matches", "stats": stats}
    if stats.get("inlier_ratio", 0.0) < cfg["min_inlier_ratio"]:
        return {"status": "not_applicable", "reason": "dynamic_content", "stats": stats}
    if stats.get("sampson_median_px") is None:
        return {"status": "not_applicable", "reason": "epipolar_unavailable", "stats": stats}
    supported = stats["sampson_median_px"] <= cfg["max_sampson_median_px"]
    return {"status": "supported" if supported else "weak",
            "reason": None if supported else "epipolar_residual_high", "stats": stats}


def image_correspondence(video_path, rows, intrinsics, policy, frame_map=None):
    cfg = merged_epipolar(policy)
    if not cfg["enabled"]:
        return {"status": "not_available", "reason": "epipolar_disabled"}
    pairs = select_pairs(rows, int(cfg["max_pairs"]))
    if not pairs:
        return {"status": "not_applicable", "reason": "insufficient_pose_rows"}
    translations = [float(np.linalg.norm(np.asarray(second["c2w"])[:3, 3] - np.asarray(first["c2w"])[:3, 3]))
                    for first, second in pairs]
    if max(translations) <= 1e-9:
        return {"status": "not_applicable", "reason": "low_parallax", "pairs": len(pairs)}
    frames = _read_frames(video_path, pairs, frame_map)
    if frames is None:
        return {"status": "not_available", "reason": "video_unavailable", "pairs": len(pairs)}
    stats = [_match_pair(frame_a, frame_b, cfg) for frame_a, frame_b in frames]
    decisions = [correspondence_evidence(item, policy) for item in stats]
    if any(item["status"] == "supported" for item in decisions):
        status = "supported"
    elif any(item["status"] == "weak" for item in decisions):
        status = "weak"
    else:
        status = "not_applicable"
    reason = next((item["reason"] for item in decisions if item["reason"]), None)
    return {"status": status, "reason": reason, "pairs": decisions,
            "calibrated": cfg.get("calibrated", False)}


def domain_evidence(domain, media, policy):
    if domain["status"] != "accepted":
        return {"status": "not_applicable", "reason": "numeric_checks_failed"}
    if domain["intrinsics"]["pixels"] is None:
        return {"status": "not_available", "reason": "intrinsics_unavailable"}
    if media.get("video") is None:
        return {"status": "not_available", "reason": "video_unavailable"}
    if media.get("frame_map") is None:
        return {"status": "not_available", "reason": "frame_mapping_unavailable"}
    return image_correspondence(media["video"]["path"], domain["rows"], domain["intrinsics"]["pixels"],
                                policy, media.get("frame_map"))


def aggregate_independent(domains):
    statuses = [domain["evidence"]["status"] for domain in domains]
    if not statuses:
        return {"status": "not_available", "reason": "no_domains"}
    if "supported" in statuses:
        return {"status": "supported", "domains": statuses, "calibrated": False}
    if "weak" in statuses:
        return {"status": "weak", "domains": statuses, "calibrated": False}
    if all(status == "not_applicable" for status in statuses):
        return {"status": "not_applicable", "domains": statuses, "calibrated": False}
    return {"status": "not_available", "domains": statuses, "calibrated": False}


def check_geometry(trajectory, pts, analysis_windows, media, policy=None):
    settings = merged_policy(policy)
    media_summary, media_missing = validate_media(media)
    pts_values, pts_errors = validate_pts(pts)
    trajectory = trajectory or {}
    execution = trajectory.get("execution", "unknown")
    if execution != "succeeded":
        status = {"not_applicable": "not_applicable", "blocked": "blocked"}.get(execution, "rejected")
        reason = trajectory.get("reason") or execution
        return {"schema_version": SCHEMA_VERSION, "execution": execution, "status": status,
                "domains": [], "checks": {"domain_count": 0, "accepted": 0, "rejected": 0},
                "independent_evidence": {"status": "not_available", "reason": reason},
                "evidence": {"source": "pose_numeric_and_frame_mapping", "physical_accuracy": "not_verified"},
                "physical_accuracy": "not_verified", "strict_eligible": False,
                "missing": [reason], "media": media_summary,
                "policy": {"schema_version": settings["schema_version"],
                           "thresholds_version": settings["thresholds_version"],
                           "calibrated": settings["calibrated"]}}
    source_id = ((media_summary.get("source_reference") or {}).get("source_sha256")
                 or (media_summary.get("video") or {}).get("sha256") or "unknown")
    records = trajectory.get("shots") or [trajectory]
    domains = []
    for record in records:
        domain = build_domain(record, trajectory, pts_values, analysis_windows or [],
                              media_summary, settings, source_id, pts_errors)
        domain["missing"] = list(dict.fromkeys(media_missing + domain["missing"]))
        domain["evidence"] = domain_evidence(domain, media_summary, settings)
        domains.append(domain)
    rejected = [domain for domain in domains if domain["status"] == "rejected"]
    if not domains or len(rejected) == len(domains):
        status = "rejected"
    elif rejected:
        status = "needs_review"
    else:
        evidence_statuses = {domain["evidence"]["status"] for domain in domains}
        status = "checked" if "supported" in evidence_statuses and "weak" not in evidence_statuses else "needs_review"
    missing = list(dict.fromkeys(media_missing + pts_errors
                                 + [item for domain in domains for item in domain["missing"]]))
    return {"schema_version": SCHEMA_VERSION, "execution": "succeeded", "status": status,
            "domains": domains,
            "checks": {"domain_count": len(domains),
                       "accepted": sum(domain["status"] == "accepted" for domain in domains),
                       "rejected": len(rejected),
                       "jump_candidate_rows": sorted({value for domain in domains
                                                      for value in domain["checks"]["jump_candidate_rows"]})},
            "independent_evidence": aggregate_independent(domains),
            "evidence": {"source": "pose_numeric_and_frame_mapping", "physical_accuracy": "not_verified"},
            "physical_accuracy": "not_verified", "strict_eligible": False, "missing": missing,
            "media": media_summary,
            "policy": {"schema_version": settings["schema_version"],
                       "thresholds_version": settings["thresholds_version"],
                       "calibrated": settings["calibrated"]}}


def shot_geometry(row, source, prediction, window_id):
    """Build one window's trajectory and run the geometry contract on it."""
    intrinsics = prediction.get("intrinsics")
    if intrinsics is None:
        return {"status": "needs_review", "reason": "intrinsics_unavailable",
                "domains": [], "checks": {}}
    intrinsics = list(intrinsics)
    camera_to_world = list(prediction["camera_to_world"])
    pose_rows = []
    for index, matrix in enumerate(camera_to_world):
        values = intrinsics[index]
        pose_rows.append({
            "source_frame_index": int(prediction["source_frame_indices"][index]),
            "source_pts_seconds": float(prediction["timestamps"][index]),
            "c2w": [list(row_values) for row_values in matrix],
            "intrinsics": [float(values[0][0]), float(values[1][1]),
                           float(values[0][2]), float(values[1][2])]})
    quality = row.get("quality") or {}
    stream = quality.get("stream") or {}
    media = {"video_path": None,
             "video_sha256": source.get("sha256"),
             "image_size": ({"width": int(stream["width"]),
                             "height": int(stream["height"])}
                            if stream.get("width") and stream.get("height") else None),
             "intrinsics_units": "pixels",
             "source_reference": {"sample_id": row.get("sample_id"),
                                  "source_sha256": source.get("sha256")}}
    trajectory = {"execution": "succeeded", "shots": [{
        "window_id": window_id, "rows": pose_rows, "intrinsics_units": "pixels",
        "camera_axes": "OpenCV_right_down_forward", "pose_format": "c2w_4x4",
        "origin": "vipe_estimated", "backend": "vipe",
        "scale": prediction["scale_status"]}]}
    return check_geometry(trajectory, quality.get("pts") or [],
                          (row.get("analysis") or {}).get("windows") or [],
                          media, {"epipolar": {"enabled": False}})

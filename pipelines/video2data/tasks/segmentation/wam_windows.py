"""WAM 训练窗口与按来源分组的 split。

窗口只在本轨迹域的一个分析窗口内滑动，历史/未来帧都来自实际返回的位姿行；
尾部不足时报告跳过，不填充伪造帧。split 先按原始视频/已知重复组分配，
新组沿用冻结清单，不从 train 迁移到其他集合，标准化统计只允许使用 train。
"""
import hashlib

from video2data.common.storage.local import digest

SCHEMA_VERSION = "wam-window-v1"
SPLITS = ("train", "validation", "test")
DEFAULT_POLICY = {"history_frames": 4, "future_frames": 8, "proportions": {"train": 80, "validation": 10, "test": 10}}


def _excluded_ranges(sample, policy):
    ranges = []
    for item in list(sample.get("excluded_ranges") or []) + list(policy.get("excluded_ranges") or []):
        if isinstance(item, dict) and "start_frame" in item and "end_frame_exclusive" in item:
            ranges.append((int(item["start_frame"]), int(item["end_frame_exclusive"])))
    return ranges


def _overlaps(first, last, ranges):
    return any(first < end and last + 1 > start for start, end in ranges)


def _boundary_frames(sample):
    frames = []
    for item in (sample.get("quality") or {}).get("hard_boundaries") or []:
        frame = item.get("frame") if isinstance(item, dict) else item
        if type(frame) is int:
            frames.append(frame)
    return frames


def _crossed_boundary(first, last, frames):
    return next((frame for frame in frames if first < frame <= last), None)


def _skip(sample, window_id, reason, **extra):
    row = {"schema_version": SCHEMA_VERSION, "valid": False, "sample_id": sample.get("sample_id"),
           "parent_analysis_window_id": window_id, "skipped_reason": reason}
    row.update(extra)
    return row


def _window(sample, domain, window_id, history_rows, future_rows):
    anchor, endpoint = history_rows[-1], future_rows[-1]
    identifier = "wam_" + digest([sample.get("sample_id"), window_id,
                                  anchor["source_frame_index"], endpoint["source_frame_index"]])[:16]
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": True,
        "window_id": identifier,
        "sample_id": sample.get("sample_id"),
        "source_sha256": (sample.get("source") or {}).get("sha256"),
        "parent_analysis_window_id": window_id,
        "coordinate_frame_id": domain["coordinate_frame_id"],
        "scale_status": domain.get("scale_status", "unknown"),
        "scale_domain_id": domain.get("scale_domain_id"),
        "history_frame_indices": [row["source_frame_index"] for row in history_rows],
        "history_pts_seconds": [row["source_pts_seconds"] for row in history_rows],
        "future_frame_indices": [row["source_frame_index"] for row in future_rows],
        "future_pts_seconds": [row["source_pts_seconds"] for row in future_rows],
        "anchor_frame_index": anchor["source_frame_index"],
        "anchor_pts_seconds": anchor["source_pts_seconds"],
        "endpoint_frame_index": endpoint["source_frame_index"],
        "endpoint_pts_seconds": endpoint["source_pts_seconds"],
        "endpoint_pairs": [[anchor["source_frame_index"], row["source_frame_index"]]
                           for row in future_rows],
        "training_input_frame_indices": [row["source_frame_index"] for row in history_rows],
        "target_frame_indices": [row["source_frame_index"] for row in future_rows],
        "split": None,
        "label_origin": "estimated_camera_motion",
    }


def _domain_for(window_id, start, end, domains):
    domain = domains.get(window_id)
    if domain is not None:
        return domain
    candidates = [item for item in domains.values()
                  if item.get("window_id") in {None, window_id}
                  and any(start <= row["source_frame_index"] < end for row in item.get("rows", []))]
    return candidates[0] if len(candidates) == 1 else None


def build_wam_windows(sample, geometry, policy):
    settings = DEFAULT_POLICY | (policy or {})
    history_size, future_size = settings["history_frames"], settings["future_frames"]
    if type(history_size) is not int or type(future_size) is not int or history_size < 1 or future_size < 1:
        raise ValueError("invalid_window_frame_counts")
    domains = {domain.get("window_id"): domain for domain in (geometry or {}).get("domains", [])
               if domain.get("status") == "accepted"}
    excluded = _excluded_ranges(sample, settings)
    boundaries = _boundary_frames(sample)
    results = []
    for window in (sample.get("analysis") or {}).get("windows") or []:
        window_id = window.get("window_id")
        start, end = window.get("start_frame"), window.get("end_frame_exclusive")
        domain = _domain_for(window_id, start, end, domains)
        if domain is None:
            results.append(_skip(sample, window_id, "domain_missing"))
            continue
        rows = sorted((row for row in domain.get("rows", [])
                       if start <= row["source_frame_index"] < end),
                      key=lambda row: row["source_frame_index"])
        if not rows:
            results.append(_skip(sample, window_id, "no_pose_rows"))
            continue
        if len(rows) < history_size + future_size:
            results.append(_skip(sample, window_id, "insufficient_rows"))
            continue
        for anchor_position in range(history_size - 1, len(rows) - future_size):
            history_rows = rows[anchor_position - history_size + 1:anchor_position + 1]
            future_rows = rows[anchor_position + 1:anchor_position + 1 + future_size]
            first = history_rows[0]["source_frame_index"]
            last = future_rows[-1]["source_frame_index"]
            if _overlaps(first, last, excluded):
                results.append(_skip(sample, window_id, "excluded_range",
                                     anchor_frame_index=history_rows[-1]["source_frame_index"],
                                     frame_range=[first, last]))
                continue
            boundary = _crossed_boundary(first, last, boundaries)
            if boundary is not None:
                results.append(_skip(sample, window_id, "time_break",
                                     anchor_frame_index=history_rows[-1]["source_frame_index"],
                                     frame_range=[first, last], boundary_frame=boundary))
                continue
            results.append(_window(sample, domain, window_id, history_rows, future_rows))
    return results


def _split_for(seed, group_id, proportions):
    bucket = int(hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest(), 16) % 100
    if bucket < proportions["train"]:
        return "train"
    if bucket < proportions["train"] + proportions["validation"]:
        return "validation"
    return "test"


def assign_source_splits(source_groups, seed=0, existing_splits=None):
    frozen = {}
    if existing_splits:
        groups = existing_splits.get("groups") if isinstance(existing_splits.get("groups"), dict) else existing_splits
        for group_id, value in groups.items():
            split = value.get("split") if isinstance(value, dict) else value
            if split not in SPLITS:
                raise ValueError("invalid_existing_split")
            frozen[group_id] = split
    proportions = DEFAULT_POLICY["proportions"]
    assigned, seen_samples, seen_sources = {}, set(), set()
    for group in source_groups:
        group_id = group.get("group_id")
        sample_ids = group.get("sample_ids")
        if not isinstance(group_id, str) or not group_id or group_id in assigned:
            raise ValueError("duplicate_source_group")
        if not isinstance(sample_ids, list) or not sample_ids:
            raise ValueError("invalid_source_group_samples")
        source_sha = group.get("source_sha256")
        if source_sha:
            if source_sha in seen_sources:
                raise ValueError("duplicate_source_group")
            seen_sources.add(source_sha)
        for sample_id in sample_ids:
            if sample_id in seen_samples:
                raise ValueError("duplicate_sample_in_source_groups")
            seen_samples.add(sample_id)
        assigned[group_id] = {"split": frozen.get(group_id) or _split_for(seed, group_id, proportions),
                              "sample_ids": list(sample_ids)}
    samples = {sample_id: info["split"] for info in assigned.values() for sample_id in info["sample_ids"]}
    counts = {split: sum(1 for value in samples.values() if value == split) for split in SPLITS}
    return {
        "schema_version": "source-splits-v1",
        "seed": seed,
        "groups": assigned,
        "samples": samples,
        "counts": counts,
        "empty_splits": [split for split in SPLITS if counts[split] == 0],
        "frozen_group_ids": sorted(frozen),
        "normalization_scope": "train_only",
    }

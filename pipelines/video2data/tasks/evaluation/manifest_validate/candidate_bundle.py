"""独立验证候选数据包：文件哈希、索引引用、NPZ 行身份与坐标域边界。

验证不依赖导出器内存状态，也不相信 manifest 的 complete 标志；即使索引被改写
并同步更新了清单哈希，引用、帧映射和坐标域不一致仍会被发现。
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from video2data.common.io.video import probe
from video2data.common.storage.local import digest, read_json, sha256
from video2data.tasks.conversion.dataset_export.candidate_bundle_contract import (
    CANDIDATE_SCHEMA_VERSION,
    DERIVED_MANIFEST_PATH,
    MANIFEST_PATH,
    PARENT_MANIFEST_PATH,
    resolve_candidate_file,
    validate_candidate_manifest,
)

SCHEMA_VERSION = "candidate-bundle-verification-v1"
WAM_PROFILE = "wam_camera_motion_native_v1"
PTS_TOLERANCE = 1e-3


def jsonl_rows(root, relative):
    path = resolve_candidate_file(root, relative)
    if not path.is_file():
        raise ValueError("candidate_index_missing: " + relative)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def npz_arrays(root, relative):
    path = resolve_candidate_file(root, relative)
    if not path.is_file():
        raise ValueError("candidate_npz_missing: " + relative)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def verification_result(errors, checked):
    return {"schema_version": SCHEMA_VERSION, "passed": not errors,
            "checked_files": checked["files"], "checked_windows": checked["windows"],
            "checked_observations": checked["observations"], "errors": errors}


def verify_candidate_bundle(bundle_root):
    root = Path(bundle_root)
    errors = []
    checked = {"files": 0, "windows": 0, "observations": 0}

    def fail(code):
        errors.append(code)

    manifest_path = root / MANIFEST_PATH
    if not manifest_path.is_file():
        return verification_result(["candidate_manifest_missing"], checked)
    try:
        manifest = read_json(manifest_path)
        validate_candidate_manifest(manifest)
    except (ValueError, json.JSONDecodeError) as error:
        return verification_result([str(error)], checked)

    listed = {row["path"]: row for row in manifest["files"]}
    for relative, row in listed.items():
        try:
            path = resolve_candidate_file(root, relative)
        except ValueError as error:
            fail("candidate_path_invalid: " + relative + ": " + str(error))
            continue
        checked["files"] += 1
        if (not path.is_file() or path.stat().st_size != row["size"]
                or sha256(path) != row["sha256"]):
            fail("file_integrity_failed: " + relative)
    disk = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    for relative in sorted(disk - set(listed) - {MANIFEST_PATH}):
        fail("unlisted_file: " + relative)

    parent_sha = derived_sha = None
    try:
        parent_sha = sha256(resolve_candidate_file(root, PARENT_MANIFEST_PATH))
    except (ValueError, OSError):
        fail("upstream_parent_manifest_missing")
    try:
        derived_sha = sha256(resolve_candidate_file(root, DERIVED_MANIFEST_PATH))
    except (ValueError, OSError):
        fail("upstream_derived_manifest_missing")
    if parent_sha is not None \
            and (manifest.get("parent") or {}).get("manifest_sha256") != parent_sha:
        fail("parent_manifest_sha256_mismatch")
    if derived_sha is not None \
            and (manifest.get("derived") or {}).get("manifest_sha256") != derived_sha:
        fail("derived_manifest_sha256_mismatch")
    exporter = manifest.get("exporter") or {}
    code_files = exporter.get("code_files") or []
    try:
        code_digest = digest(sorted(code_files, key=lambda row: row["path"]))
    except (KeyError, TypeError):
        code_digest = None
        fail("exporter_code_files_invalid")
    if code_digest is not None and exporter.get("code_sha256") != code_digest:
        fail("exporter_code_identity_mismatch")
    if parent_sha is not None and derived_sha is not None and code_digest is not None:
        expected_bundle_id = "candidate_" + digest([
            CANDIDATE_SCHEMA_VERSION, exporter.get("code_sha256"),
            parent_sha, derived_sha])[:24]
        if manifest.get("bundle_id") != expected_bundle_id:
            fail("bundle_id_mismatch")

    segments = []
    wam_rows = []
    vla_rows = []
    for name, target in (("segments", segments), ("wam_windows", wam_rows),
                         ("vla_tasks", vla_rows)):
        relative = (manifest.get("indexes") or {}).get(name)
        try:
            target.extend(jsonl_rows(root, relative))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            fail("index_invalid: " + name + ": " + str(error))

    try:
        motion = npz_arrays(root, "dataset/labels/camera_motion.npz")
        goals = npz_arrays(root, "dataset/labels/navigation_goals.npz")
    except (ValueError, OSError) as error:
        fail("labels_npz_invalid: " + str(error))
        motion, goals = {}, {}
    for field in ("window_id", "anchor_frame_index", "future_frame_index",
                  "coordinate_frame_id", "valid"):
        if field not in motion:
            fail("motion_labels_field_missing: " + field)
    motion_field_lengths = {}
    motion_structure_ok = True
    for field in ("window_id", "anchor_frame_index", "future_frame_index",
                  "coordinate_frame_id", "valid"):
        values = motion.get(field)
        if values is not None:
            values = np.asarray(values)
            motion_field_lengths[field] = int(values.shape[0]) if values.ndim == 1 else None
    if len(set(motion_field_lengths.values())) > 1 or None in motion_field_lengths.values():
        fail("motion_labels_length_mismatch")
        motion_structure_ok = False
    window_values = motion.get("window_id")
    if window_values is not None:
        window_values = np.asarray(window_values)
        if window_values.ndim != 1 or window_values.dtype.kind not in ("U", "S"):
            fail("motion_labels_field_invalid: window_id")
            motion_structure_ok = False
    for field in ("anchor_frame_index", "future_frame_index"):
        values = motion.get(field)
        if values is not None:
            values = np.asarray(values)
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                fail("motion_labels_field_invalid: " + field)
                motion_structure_ok = False
    motion_rows_by_window = {}
    window_ids = None
    if window_values is not None and window_values.ndim == 1:
        window_ids = window_values
        for index, value in enumerate(window_values.tolist()):
            motion_rows_by_window.setdefault(str(value), []).append(index)
    goal_fields = ("task_id", "sample_id", "anchor_frame_index", "goal_frame_index",
                   "goal_camera", "goal_meters", "goal_body", "units",
                   "metric_ready", "valid", "scale_status", "scale_domain_id",
                   "coordinate_frame_id")
    goal_field_lengths = {}
    goal_structure_ok = True
    for field in goal_fields:
        if field not in goals:
            fail("goal_labels_field_missing: " + field)
            goal_structure_ok = False
            continue
        values = np.asarray(goals[field])
        if field in ("goal_camera", "goal_meters", "goal_body"):
            if values.ndim != 2 or values.shape[1] != 3:
                fail("goal_labels_shape_invalid: " + field)
                goal_structure_ok = False
            else:
                goal_field_lengths[field] = int(values.shape[0])
        elif values.ndim != 1:
            fail("goal_labels_shape_invalid: " + field)
            goal_structure_ok = False
        else:
            goal_field_lengths[field] = int(values.shape[0])
    if (len(set(goal_field_lengths.values())) > 1
            or len(goal_field_lengths) != len(goal_fields)):
        fail("goal_labels_length_mismatch")
        goal_structure_ok = False
    for field in ("anchor_frame_index", "goal_frame_index"):
        values = goals.get(field)
        if values is not None:
            values = np.asarray(values)
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                fail("goal_labels_field_invalid: " + field)
                goal_structure_ok = False
    goal_count = next(iter(goal_field_lengths.values()), None) \
        if goal_structure_ok else None
    goal_rows_by_key = {}
    if goal_structure_ok:
        for index in range(goal_count):
            if bool(goals["valid"][index]):
                key = (str(goals["task_id"][index]), str(goals["sample_id"][index]),
                       int(goals["anchor_frame_index"][index]))
                goal_rows_by_key.setdefault(key, []).append(index)

    counts = manifest.get("counts") or {}
    for key, value in (("segments", len(segments)), ("wam_windows", len(wam_rows)),
                       ("vla_tasks", len(vla_rows))):
        if counts.get(key) != value:
            fail("count_mismatch: " + key)
    motion_count = motion_field_lengths.get("window_id")
    if motion_count is not None and counts.get("motion_labels") != motion_count:
        fail("count_mismatch: motion_labels")
    if goal_count is not None and counts.get("navigation_goals") != goal_count:
        fail("count_mismatch: navigation_goals")

    segment_by_key = {}
    mapping_cache = {}
    clip_pts_cache = {}

    def mapping_for(segment):
        key = (segment.get("sample_id"), segment.get("segment_id"))
        if key in mapping_cache:
            return mapping_cache[key]
        rows = {}
        relative = segment.get("mapping")
        if not isinstance(relative, str):
            fail("segment_mapping_missing: " + str(key))
        else:
            try:
                path = resolve_candidate_file(root, relative)
                if not path.is_file():
                    fail("segment_mapping_missing: " + str(key))
                else:
                    rows = {row["source_frame_index"]: row for row in
                            (json.loads(line) for line in
                             path.read_text(encoding="utf-8").splitlines() if line.strip())}
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                fail("segment_mapping_invalid: " + str(key) + ": " + str(error))
        mapping_cache[key] = rows
        return rows

    def clip_pts(video):
        if video not in clip_pts_cache:
            try:
                path = resolve_candidate_file(root, video)
                if not path.is_file():
                    fail("clip_missing: " + str(video))
                    clip_pts_cache[video] = None
                else:
                    clip_pts_cache[video] = probe(path)[1]
            except (ValueError, OSError, subprocess.TimeoutExpired,
                    json.JSONDecodeError) as error:
                fail("clip_probe_failed: " + str(video) + ": " + str(error))
                clip_pts_cache[video] = None
        return clip_pts_cache[video]

    def verify_mapped(item, source_frame, mapping, video, label):
        if not isinstance(item, dict) or item.get("source_frame_index") != source_frame:
            fail("frame_mapping_mismatch: " + label)
            return
        mapped = mapping.get(source_frame)
        if mapped is None:
            fail("frame_mapping_mismatch: " + label)
            return
        local = item.get("local_frame_index")
        if (local != mapped.get("segment_frame_index")
                or item.get("source_pts_seconds") != mapped.get("source_pts_seconds")
                or item.get("clip_pts_seconds") != mapped.get("clip_pts_seconds")):
            fail("frame_mapping_mismatch: " + label)
            return
        times = clip_pts(video) if isinstance(video, str) else None
        if times is not None:
            if type(local) is not int or not 0 <= local < len(times):
                fail("local_frame_out_of_range: " + label)
            elif abs(times[local] - item["clip_pts_seconds"]) > PTS_TOLERANCE:
                fail("clip_pts_mismatch: " + label)

    for segment in segments:
        key = (segment.get("sample_id"), segment.get("segment_id"))
        if key in segment_by_key:
            fail("duplicate_segment: " + str(key))
        segment_by_key[key] = segment
        for field in ("video", "mapping", "trajectory", "caption"):
            relative = segment.get(field)
            if relative is None:
                continue
            try:
                path = resolve_candidate_file(root, relative)
            except ValueError as error:
                fail("segment_path_invalid: " + str(key) + ": " + field + ": " + str(error))
                continue
            if not path.is_file():
                fail("segment_path_missing: " + str(key) + ": " + field)
        frame_range = segment.get("source_frame_range")
        if (not isinstance(frame_range, list) or len(frame_range) != 2
                or any(type(value) is not int for value in frame_range)
                or frame_range[0] >= frame_range[1]):
            fail("segment_range_invalid: " + str(key))
        if isinstance(segment.get("video"), str) and isinstance(key[0], str) \
                and isinstance(key[1], str):
            if segment["video"] != f"dataset/clips/{key[0]}_{key[1]}.mp4":
                fail("segment_video_reference_mismatch: " + str(key))
        if isinstance(segment.get("mapping"), str) and isinstance(key[0], str) \
                and isinstance(key[1], str):
            if segment["mapping"] != f"dataset/mappings/{key[0]}_{key[1]}.jsonl":
                fail("segment_mapping_reference_mismatch: " + str(key))
        if isinstance(segment.get("trajectory"), str) \
                and isinstance(segment.get("coordinate_frame_id"), str):
            expected = f"dataset/trajectories/{key[0]}_{segment['coordinate_frame_id']}.npz"
            if segment["trajectory"] != expected:
                fail("trajectory_reference_mismatch: " + str(key))

    trajectory_owners = {}
    for key, segment in segment_by_key.items():
        relative = segment.get("trajectory")
        if isinstance(relative, str):
            trajectory_owners.setdefault(relative, []).append((key, segment))
    for relative, owners in trajectory_owners.items():
        try:
            data = npz_arrays(root, relative)
        except (ValueError, OSError) as error:
            for key, _ in owners:
                fail("trajectory_invalid: " + str(key) + ": " + str(error))
            continue
        label = str(owners[0][0])
        for field in ("c2w", "intrinsics", "source_frame_index", "source_pts_seconds"):
            if field not in data:
                fail("trajectory_field_missing: " + label + ": " + field)
        if "source_frame_index" not in data:
            continue
        count = len(data["source_frame_index"])
        if "c2w" in data and np.asarray(data["c2w"]).shape != (count, 4, 4):
            fail("trajectory_shape_invalid: " + label + ": c2w")
        elif "c2w" in data and not np.isfinite(
                np.asarray(data["c2w"], dtype=float)).all():
            fail("trajectory_nonfinite: " + label)
        if "intrinsics" in data and np.asarray(data["intrinsics"]).shape != (count, 4):
            fail("trajectory_shape_invalid: " + label + ": intrinsics")
        if "source_pts_seconds" in data and len(data["source_pts_seconds"]) != count:
            fail("trajectory_shape_invalid: " + label + ": source_pts_seconds")
        domain_ranges = []
        segment_ranges = []
        for key, segment in owners:
            frame = segment.get("coordinate_frame") or {}
            domain_range = frame.get("frame_range")
            if isinstance(domain_range, list) and len(domain_range) == 2:
                domain_ranges.append(domain_range)
            segment_range = segment.get("source_frame_range")
            if isinstance(segment_range, list) and len(segment_range) == 2:
                segment_ranges.append(segment_range)
            if frame and frame.get("coordinate_frame_id") != segment.get("coordinate_frame_id"):
                fail("coordinate_frame_declaration_mismatch: " + str(key))
            if frame and "intrinsics_units" not in frame:
                fail("intrinsics_units_missing: " + str(key))
            elif frame.get("intrinsics_units") is not None \
                    and frame["intrinsics_units"] not in {
                        "pixels", "normalized_by_source_width_height"}:
                fail("intrinsics_units_invalid: " + str(key))
        if domain_ranges:
            start = min(int(value[0]) for value in domain_ranges)
            end = max(int(value[1]) for value in domain_ranges)
            if any(not start <= int(frame) <= end
                   for frame in data["source_frame_index"]):
                fail("trajectory_frame_out_of_range: " + label)
            for key, segment in owners:
                segment_range = segment.get("source_frame_range")
                if (isinstance(segment_range, list) and len(segment_range) == 2
                        and (segment_range[0] < start or segment_range[1] > end + 1)):
                    fail("segment_range_outside_domain: " + str(key))
        elif segment_ranges:
            start = min(int(value[0]) for value in segment_ranges)
            end = max(int(value[1]) for value in segment_ranges)
            if any(not start <= int(frame) < end
                   for frame in data["source_frame_index"]):
                fail("trajectory_frame_out_of_range: " + label)

    seen_windows = set()
    for row in wam_rows:
        window_id = row.get("window_id")
        label = str(window_id)
        if window_id in seen_windows:
            fail("duplicate_window: " + label)
        seen_windows.add(window_id)
        checked["windows"] += 1
        key = (row.get("sample_id"), row.get("segment_id"))
        segment = segment_by_key.get(key)
        if segment is None:
            fail("window_segment_missing: " + label)
            continue
        if row.get("profile") != WAM_PROFILE:
            fail("window_profile_invalid: " + label)
        if row.get("coordinate_frame_id") != segment.get("coordinate_frame_id"):
            fail("coordinate_frame_mismatch: " + label)
        for field in ("video", "mapping", "trajectory"):
            if row.get(field) != segment.get(field):
                fail("window_reference_mismatch: " + label + ": " + field)
        if row.get("source_frame_range") != segment.get("source_frame_range"):
            fail("window_range_mismatch: " + label)
        history_frames = row.get("history_frame_indices") or []
        future_frames = row.get("future_frame_indices") or []
        history = row.get("history") or []
        future = row.get("future") or []
        if len(history) != len(history_frames):
            fail("window_history_length_mismatch: " + label)
        if len(future) != len(future_frames):
            fail("window_future_length_mismatch: " + label)
        mapping = mapping_for(segment)
        for source_frame, item in zip(history_frames, history):
            verify_mapped(item, source_frame, mapping, segment.get("video"), label)
        for source_frame, item in zip(future_frames, future):
            verify_mapped(item, source_frame, mapping, segment.get("video"), label)
        reference = row.get("labels") or {}
        if reference.get("file") != "dataset/labels/camera_motion.npz":
            fail("label_file_mismatch: " + label)
        indices = reference.get("row_indices")
        if not isinstance(indices, list) or not indices:
            fail("label_rows_missing: " + label)
            indices = []
        expected_rows = motion_rows_by_window.get(label, [])
        seen_indices = set()
        rows_well_formed = True

        def motion_row_value(field, index):
            values = motion.get(field)
            if values is None:
                return None
            try:
                return values[index]
            except (IndexError, TypeError):
                return None

        if motion_structure_ok:
            for index in indices:
                if (type(index) is not int or window_ids is None
                        or not 0 <= index < len(window_ids)):
                    fail("label_row_out_of_range: " + label)
                    rows_well_formed = False
                    continue
                if str(window_ids[index]) != label:
                    fail("label_row_identity_mismatch: " + label)
                    rows_well_formed = False
                    continue
                if index in seen_indices:
                    fail("label_rows_duplicate: " + label)
                    rows_well_formed = False
                    continue
                seen_indices.add(index)
                coordinate_frame = motion_row_value("coordinate_frame_id", index)
                if coordinate_frame is None:
                    rows_well_formed = False
                    continue
                if str(coordinate_frame) != row.get("coordinate_frame_id"):
                    fail("label_coordinate_frame_mismatch: " + label)
            if rows_well_formed and indices != expected_rows:
                fail("label_rows_incomplete: " + label)

        if not history_frames or row.get("anchor_frame_index") != history_frames[-1]:
            fail("window_anchor_mismatch: " + label)
        if not future_frames or row.get("endpoint_frame_index") != future_frames[-1]:
            fail("label_future_coverage_mismatch: " + label)
        if motion_structure_ok and rows_well_formed:
            anchors = [motion_row_value("anchor_frame_index", index) for index in indices]
            endpoints = [motion_row_value("future_frame_index", index) for index in indices]
            if None not in anchors + endpoints:
                if any(int(value) != row.get("anchor_frame_index") for value in anchors):
                    fail("window_anchor_mismatch: " + label)
                if [int(value) for value in endpoints] != future_frames:
                    fail("label_future_coverage_mismatch: " + label)

    def goal_value_error(task_label, anchor, field):
        fail("goal_value_mismatch: " + task_label + "@" + str(anchor) + ": " + field)

    def compare_goal_scalars(task_label, anchor, goal, index):
        sample_id = goal.get("sample_id")
        if not isinstance(sample_id, str) or sample_id != str(goals["sample_id"][index]):
            goal_value_error(task_label, anchor, "sample_id")
        goal_frame = goal.get("goal_frame_index")
        npz_goal_frame = int(goals["goal_frame_index"][index])
        if goal_frame is None:
            if npz_goal_frame != -1:
                goal_value_error(task_label, anchor, "goal_frame_index")
        elif type(goal_frame) is not int or goal_frame != npz_goal_frame:
            goal_value_error(task_label, anchor, "goal_frame_index")
        for field in ("units", "scale_status", "scale_domain_id"):
            value = goal.get(field)
            if not isinstance(value, str) or value != str(goals[field][index]):
                goal_value_error(task_label, anchor, field)
        for field in ("metric_ready", "valid"):
            value = goal.get(field)
            if type(value) is not bool or value != bool(goals[field][index]):
                goal_value_error(task_label, anchor, field)

    def compare_goal_vectors(task_label, anchor, goal, index):
        for field in ("goal_camera", "goal_meters", "goal_body"):
            if field not in goal:
                goal_value_error(task_label, anchor, field)
                continue
            value = goal.get(field)
            try:
                npz_value = np.asarray(goals[field][index], dtype=float)
            except (TypeError, ValueError):
                goal_value_error(task_label, anchor, field)
                continue
            if npz_value.shape != (3,):
                goal_value_error(task_label, anchor, field)
                continue
            if value is None:
                if field == "goal_camera":
                    goal_value_error(task_label, anchor, field)
                elif not np.isnan(npz_value).all():
                    goal_value_error(task_label, anchor, field)
                continue
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                goal_value_error(task_label, anchor, field)
                continue
            try:
                vector = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                goal_value_error(task_label, anchor, field)
                continue
            if vector.shape != (3,) or not np.isfinite(vector).all():
                goal_value_error(task_label, anchor, field)
                continue
            if not np.isfinite(npz_value).all() \
                    or not np.allclose(vector, npz_value, rtol=1e-9, atol=1e-9):
                goal_value_error(task_label, anchor, field)

    seen_tasks = set()
    for row in vla_rows:
        task_id = row.get("task_id")
        label = str(task_id)
        if task_id in seen_tasks:
            fail("duplicate_task: " + label)
        seen_tasks.add(task_id)
        observations = row.get("observations") or []
        checked["observations"] += len(observations)
        if not observations:
            fail("task_observations_missing: " + label)
        if row.get("instruction") is not None:
            try:
                path = resolve_candidate_file(root, row["instruction"])
                if not path.is_file():
                    fail("instruction_missing: " + label)
                else:
                    instruction = read_json(path)
                    if (isinstance(instruction, dict)
                            and instruction.get("task_id") not in (None, task_id)):
                        fail("instruction_task_mismatch: " + label)
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                fail("instruction_invalid: " + label + ": " + str(error))
        for observation in observations:
            key = (row.get("sample_id"), observation.get("segment_id"))
            segment = segment_by_key.get(key)
            if segment is None:
                fail("observation_segment_missing: " + label)
                continue
            if segment.get("coordinate_frame_id") != row.get("coordinate_frame_id"):
                fail("coordinate_frame_mismatch: " + label)
            if observation.get("video") != segment.get("video"):
                fail("observation_reference_mismatch: " + label + ": video")
            if observation.get("source_frame_range") != segment.get("source_frame_range"):
                fail("observation_range_mismatch: " + label)
            goal = observation.get("goal") or {}
            history = observation.get("history") or []
            anchor = observation.get("anchor_frame_index")
            if not history or history[-1].get("source_frame_index") != anchor:
                fail("goal_anchor_mismatch: " + label)
            if goal.get("anchor_frame_index") != anchor:
                fail("goal_anchor_mismatch: " + label)
            if goal.get("coordinate_frame_id") != row.get("coordinate_frame_id"):
                fail("coordinate_frame_mismatch: " + label)
            history_frames = [item.get("source_frame_index") for item in history] \
                if history else []
            if history_frames != list(goal.get("training_input_frame_indices") or []):
                fail("goal_history_mismatch: " + label)
            mapping = mapping_for(segment)
            for source_frame, item in zip(history_frames, history):
                verify_mapped(item, source_frame, mapping, segment.get("video"), label)
            reference = observation.get("goal_labels") or {}
            if reference.get("file") != "dataset/labels/navigation_goals.npz":
                fail("goal_file_mismatch: " + label)
            indices = reference.get("row_indices")
            if not isinstance(indices, list) or not indices:
                fail("goal_rows_missing: " + label)
                indices = []
            expected_rows = goal_rows_by_key.get(
                (label, str(row.get("sample_id")), anchor), [])
            seen_goal_rows = set()
            rows_well_formed = True
            if goal_structure_ok:
                for index in indices:
                    if (type(index) is not int or goal_count is None
                            or not 0 <= index < goal_count):
                        fail("goal_row_out_of_range: " + label)
                        rows_well_formed = False
                        continue
                    if index in seen_goal_rows:
                        fail("goal_rows_duplicate: " + label)
                        rows_well_formed = False
                        continue
                    seen_goal_rows.add(index)
                    if str(goals["task_id"][index]) != label:
                        fail("goal_row_identity_mismatch: " + label)
                        rows_well_formed = False
                        continue
                    if int(goals["anchor_frame_index"][index]) != anchor:
                        fail("goal_row_anchor_mismatch: " + label)
                        rows_well_formed = False
                        continue
                    if str(goals["sample_id"][index]) != str(row.get("sample_id")):
                        fail("goal_row_identity_mismatch: " + label)
                        rows_well_formed = False
                        continue
                    if str(goals["coordinate_frame_id"][index]) != row.get("coordinate_frame_id"):
                        fail("goal_coordinate_frame_mismatch: " + label)
                if rows_well_formed and indices != expected_rows:
                    fail("goal_rows_identity_mismatch: " + label)
                if rows_well_formed:
                    for index in indices:
                        compare_goal_scalars(label, anchor, goal, index)
                        compare_goal_vectors(label, anchor, goal, index)
        if observations and row.get("goal") != observations[0].get("goal"):
            fail("task_goal_mismatch: " + label)
        task_goals = row.get("goals")
        if (not isinstance(task_goals, list) or len(task_goals) != len(observations)
                or any(task_goal != observation.get("goal")
                       for task_goal, observation in zip(task_goals, observations))):
            fail("task_goals_mismatch: " + label)

    return verification_result(errors, checked)

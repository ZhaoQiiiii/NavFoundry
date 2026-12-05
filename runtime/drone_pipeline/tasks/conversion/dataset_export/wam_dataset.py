"""从冻结复核包派生 WAM/VLA 候选，并在严格验收后发布精简训练集。

派生目录只读引用父包；训练发布只复制入选片段，使用发布目录内的相对路径，
移动发布目录后仍可独立加载。视频不做硬链接。源帧经父 ``segment_*.jsonl``
映射为片段局部帧号和 clip PTS，源帧身份保留在标签和映射记录中。
"""
import io
import json
import math
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from common.contracts import reject_embedded_secrets
from common.io.video import probe
from common.storage.local import (
    atomic_bytes,
    atomic_json,
    check_files,
    digest,
    inventory,
    read_json,
    sha256,
)
from drone_pipeline.tasks.alignment.camera_pose_estimate.geometry_quality import check_geometry
from drone_pipeline.tasks.alignment.camera_pose_estimate.motion_labels import build_motion_labels
from drone_pipeline.tasks.annotation.task_annotate.navigation_goal import (
    annotate_navigation_tasks,
    build_navigation_goals,
)
from drone_pipeline.tasks.evaluation.manifest_validate.training_eligibility import (
    evaluate_training_eligibility,
)
from drone_pipeline.tasks.conversion.dataset_export.media_bundle import (
    map_source_frames,
    mapping_rows,
    segments_by_sample,
)
from drone_pipeline.tasks.segmentation.wam_windows import assign_source_splits, build_wam_windows

SCHEMA_VERSION = "wam-derived-v1"
RELEASE_SCHEMA_VERSION = "wam-training-release-v1"
WAM_PROFILE = "wam_camera_motion_native_v1"
VLA_PROFILES = ("vla_goal3d_native_v1", "vla_goal3d_metric_v1")
HDF5_COMPARISON = {
    "contract": "UBT v1.0 nested observations/actions, valid_sample_count and metadata/cameras",
    "mappable": {
        "observations/camera/<cam>": "selected clip frames",
        "observations/camera_motion/translation": "relative translation in the start camera frame",
        "observations/camera_motion/rotation_vector": "relative rotation vector in radians",
        "metadata/cameras": "clip video path, frame mapping and clip PTS",
    },
    "missing": ["actions/*", "valid_sample_count as robot episode length",
                "task success and reachability truth"],
    "note": "camera proxy motion is not a robot action; no observation/action pairs are fabricated",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _code_identity():
    runtime = Path(__file__).resolve().parents[4]
    files = []
    for relative in (
            "drone_pipeline/tasks/alignment/camera_pose_estimate/geometry_quality.py",
            "drone_pipeline/tasks/alignment/camera_pose_estimate/motion_labels.py",
            "drone_pipeline/tasks/segmentation/wam_windows.py",
            "drone_pipeline/tasks/annotation/task_annotate/navigation_goal.py",
            "drone_pipeline/tasks/evaluation/manifest_validate/training_eligibility.py",
            "drone_pipeline/tasks/conversion/dataset_export/media_bundle.py",
            "drone_pipeline/tasks/conversion/dataset_export/wam_dataset.py"):
        path = runtime / relative
        if path.is_file():
            files.append({"path": relative, "sha256": sha256(path)})
    files.sort(key=lambda row: row["path"])
    return {"files": files, "sha256": digest(files)}


def _frozen_config(config):
    payload = json.loads(json.dumps(config))
    for key in ("action", "derivation_id", "reviews", "reviews_sha256"):
        payload.pop(key, None)
    return payload


def _unified_evidence(config):
    """尺度与外参证据只保留一份；goal 构造与 eligibility 使用同一对象。"""
    policy = config.get("policy") or {}
    eligibility = policy.get("eligibility") or {}
    goal = policy.get("goal") or {}
    scales = [value for value in (policy.get("scale"), goal.get("scale"),
                                 eligibility.get("metric_scale"))
              if isinstance(value, dict) and value]
    scale = scales[0] if scales else None
    if scale is not None:
        for other in scales[1:]:
            for key in ("verified", "factor", "unit", "scale_domain_id"):
                if (other.get(key) or None) != (scale.get(key) or None):
                    raise ValueError("scale_evidence_conflict")
    extrinsics = [value for value in (policy.get("body_extrinsics"), goal.get("body_extrinsics"),
                                      eligibility.get("body_extrinsics"))
                  if isinstance(value, dict) and value]
    transform = extrinsics[0] if extrinsics else None
    for other in extrinsics[1:]:
        if digest(other) != digest(transform):
            raise ValueError("body_extrinsics_conflict")
    return scale, transform


def _read_parent(review_dir):
    review_dir = Path(review_dir)
    manifest_path = review_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("parent_dataset_manifest_missing")
    manifest = read_json(manifest_path)
    check_files(review_dir, manifest["files"])
    samples = [json.loads(line) for line in (review_dir / "samples.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    parameters = read_json(review_dir / "parameters.json") if (review_dir / "parameters.json").is_file() else {}
    return manifest, samples, parameters


def _check_paths(review_dir, output_root):
    review, root = Path(review_dir).resolve(), Path(output_root).resolve()
    for target in (root / "derived", root / "training_releases"):
        if target == review or target.is_relative_to(review) or review.is_relative_to(target):
            raise ValueError("output_overlaps_parent_bundle")


def _verify_directory(directory, missing_code="manifest_missing"):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(missing_code)
    manifest = read_json(manifest_path)
    check_files(directory, manifest["files"])
    return manifest


def _freeze(directory, builder, missing_code="manifest_missing"):
    directory = Path(directory)
    if directory.exists():
        return _verify_directory(directory, missing_code), False
    staging = directory.parent / (".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    try:
        manifest = builder(staging)
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(directory)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest, True


def _sample_media(bundle, sample, manifest):
    source = sample.get("source") or {}
    quality = sample.get("quality") or {}
    stream = quality.get("stream") or {}
    video_path = source.get("path")
    if not (isinstance(video_path, str) and Path(video_path).is_file()):
        register = (sample.get("register") or {}).get("artifact_dir")
        candidates = sorted((bundle / register).glob("*/video.mp4")) if register else []
        video_path = str(candidates[0]) if candidates else None
    units = (sample.get("source_pose") or {}).get("intrinsics_units")
    if not units:
        shots = [shot for shot in (sample.get("vipe") or {}).get("shots") or []
                 if shot.get("execution") == "succeeded"]
        values = {shot.get("intrinsics_units") for shot in shots}
        units = values.pop() if len(values) == 1 else None
    image_size = ({"width": int(stream["width"]), "height": int(stream["height"])}
                  if stream.get("width") and stream.get("height") else None)
    return {"video_path": video_path, "video_sha256": source.get("sha256"),
            "image_size": image_size, "intrinsics_units": units,
            "source_reference": {"sample_id": sample.get("sample_id"),
                                 "source_sha256": source.get("sha256"),
                                 "dataset_version": manifest.get("dataset_version")}}


def _sample_trajectory(sample):
    pose = sample.get("source_pose") or {}
    if pose.get("execution") == "succeeded" and pose.get("rows"):
        return pose
    vipe = sample.get("vipe") or {}
    if vipe.get("execution") == "succeeded" and vipe.get("shots"):
        return vipe
    return pose or vipe or {"execution": "not_applicable", "reason": "no_trajectory"}


def _instruction_record(text, verified):
    if not text:
        return None
    return {"instruction": text, "instruction_origin": "original",
            "instruction_status": "verified" if verified else "unverified",
            "review_status": "verified" if verified else "pending", "admitted": bool(verified),
            "content_digest": digest({"instruction": text, "origin": "original"})}


def _derive_tasks(sample, geometry, windows, config):
    configured = [task for task in config.get("tasks") or []
                  if task.get("sample_id") == sample.get("sample_id")]
    source = sample.get("source") or {}
    verified = config.get("instruction_verified") is True
    tasks = []
    for domain in geometry.get("domains", []):
        if domain.get("status") != "accepted" or not domain.get("rows"):
            continue
        window = domain.get("analysis_window") or {}
        frames = [row["source_frame_index"] for row in domain["rows"]]
        window_id = domain.get("window_id")
        override = next((task for task in configured
                         if task.get("coordinate_frame_id") == domain["coordinate_frame_id"]), None)
        task_id = (override or {}).get("task_id") or (
            "task_" + digest([sample.get("sample_id"), window_id or domain["coordinate_frame_id"]])[:20])
        anchors = [item["anchor_frame_index"] for item in windows
                   if item.get("valid") and item.get("coordinate_frame_id") == domain["coordinate_frame_id"]]
        history = next((list(item.get("history_frame_indices") or []) for item in windows
                        if item.get("valid") and item.get("coordinate_frame_id") == domain["coordinate_frame_id"]), [])
        histories = {str(item["anchor_frame_index"]): list(item["history_frame_indices"])
                     for item in windows if item.get("valid")
                     and item.get("coordinate_frame_id") == domain["coordinate_frame_id"]}
        task = {"task_id": task_id, "sample_id": sample.get("sample_id"),
                "coordinate_frame_id": domain["coordinate_frame_id"],
                "task_start_frame": int(window.get("start_frame", frames[0])),
                "task_end_frame": int(window.get("end_frame_exclusive", frames[-1] + 1)),
                "goal_origin": "hindsight_terminal", "anchors": anchors or [frames[0]],
                "history_frame_indices": history or frames[:4],
                "anchor_histories": histories,
                "instruction": _instruction_record(source.get("instruction"), verified)}
        if override:
            for key in ("task_start_frame", "task_end_frame", "goal_origin", "history_frame_indices"):
                if key in override:
                    task[key] = override[key]
            if "instruction" in override:
                task["instruction"] = _instruction_record(
                    override["instruction"], override.get("instruction_verified") is True)
        tasks.append(task)
    return tasks


def _eligibility_task(task):
    return {"task_id": task["task_id"], "sample_id": task["sample_id"],
            "coordinate_frame_id": task["coordinate_frame_id"],
            "task_start_frame": task["task_start_frame"], "task_end_frame": task["task_end_frame"],
            "goal": task.get("goal"), "instruction": task.get("instruction")}


def _eligibility_policy(config, geometries, identity):
    policy = json.loads(json.dumps((config.get("policy") or {}).get("eligibility") or {}))
    domains = sorted({domain.get("scale_domain_id") for geometry in geometries
                      for domain in geometry.get("domains", []) if domain.get("scale_domain_id")})
    accepted = policy.get("accepted_scale_domains")
    if accepted == "all" or accepted == ["all"]:
        policy["accepted_scale_domains"] = domains
    policy.update(parent_manifest_sha256=identity["parent_manifest_sha256"],
                  code_manifest_sha256=identity["code_manifest_sha256"],
                  config_sha256=identity["config_sha256"])
    return policy


def _sample_evaluation(sample, geometry, windows, tasks, reviews, policy, parent_sha):
    sample_copy = dict(sample, parent_manifest_sha256=parent_sha)
    return evaluate_training_eligibility(sample_copy, geometry, windows,
                                         [_eligibility_task(task) for task in tasks], reviews, policy)


def _labels_arrays(labels):
    transform = np.asarray([label["relative_transform"] for label in labels], dtype=float) if labels else np.zeros((0, 4, 4))
    translation = np.asarray([label["translation_start_camera"] for label in labels], dtype=float) if labels else np.zeros((0, 3))
    rotation = np.asarray([label["rotation_vector_rad"] for label in labels], dtype=float) if labels else np.zeros((0, 3))

    def strings(values):
        return np.asarray(values, dtype=str) if values else np.asarray([], dtype="<U1")

    return {
        "window_id": strings([label["window_id"] for label in labels]),
        "anchor_frame_index": np.asarray([label["anchor_frame_index"] for label in labels], dtype=np.int64),
        "future_frame_index": np.asarray([label["future_frame_index"] for label in labels], dtype=np.int64),
        "delta_t": np.asarray([label["delta_t"] for label in labels], dtype=np.float64),
        "relative_transform": transform.reshape(-1, 4, 4),
        "translation_start_camera": translation.reshape(-1, 3),
        "rotation_vector_rad": rotation.reshape(-1, 3),
        "valid": np.asarray([label["valid"] for label in labels], dtype=bool),
        "coordinate_frame_id": strings([label["coordinate_frame_id"] for label in labels]),
        "scale_status": strings([label["scale_status"] for label in labels]),
        "scale_domain_id": strings([label["scale_domain_id"] for label in labels]),
        "metric_ground_truth": np.asarray([label["metric_ground_truth"] for label in labels], dtype=bool),
    }


def _goals_arrays(goals):
    def vectors(key):
        return np.asarray([goal[key] if goal.get(key) is not None else [math.nan] * 3 for goal in goals],
                          dtype=float).reshape(-1, 3) if goals else np.zeros((0, 3))

    def strings(values):
        return np.asarray(values, dtype=str) if values else np.asarray([], dtype="<U1")

    return {
        "task_id": strings([goal.get("task_id") for goal in goals]),
        "sample_id": strings([goal.get("sample_id") for goal in goals]),
        "anchor_frame_index": np.asarray([goal.get("anchor_frame_index") for goal in goals], dtype=np.int64),
        "goal_frame_index": np.asarray([goal.get("goal_frame_index") if goal.get("goal_frame_index") is not None else -1 for goal in goals], dtype=np.int64),
        "goal_camera": vectors("goal_camera"),
        "goal_meters": vectors("goal_meters"),
        "goal_body": vectors("goal_body"),
        "units": strings([goal.get("units") for goal in goals]),
        "metric_ready": np.asarray([goal.get("metric_ready") is True for goal in goals], dtype=bool),
        "valid": np.asarray([goal.get("valid") is True for goal in goals], dtype=bool),
        "scale_status": strings([goal.get("scale_status") for goal in goals]),
        "scale_domain_id": strings([goal.get("scale_domain_id") for goal in goals]),
        "coordinate_frame_id": strings([goal.get("coordinate_frame_id") for goal in goals]),
    }


def _write_npz(path, arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    atomic_bytes(path, buffer.getvalue())


def _wam_text(sample, window):
    for result in (sample.get("qwen") or {}).get("results") or []:
        if (result.get("analysis_window_id") == window.get("parent_analysis_window_id")
                and (result.get("observation") or {}).get("caption")):
            return {"caption": result["observation"]["caption"],
                    "source": "parent_qwen_observation",
                    "analysis_window_id": result.get("analysis_window_id")}
    return None


def _write_candidate(staging, bundle, manifest, samples, config, identity):
    started = time.monotonic()
    scale, extrinsics = _unified_evidence(config)
    goal_policy = dict((config.get("policy") or {}).get("goal") or {})
    if scale is not None:
        goal_policy["scale"] = scale
    if extrinsics is not None:
        goal_policy["body_extrinsics"] = extrinsics
    geometry_map, windows_map, tasks_map, labels_all, goals_all = {}, {}, {}, [], []
    eligibility_samples = []
    counts = {"valid_windows": 0, "skipped_windows": 0, "valid_labels": 0,
              "invalid_labels": 0, "skipped_pairs": 0, "valid_goals": 0}
    for sample in samples:
        sample_id = sample["sample_id"]
        media = _sample_media(bundle, sample, manifest)
        geometry = check_geometry(_sample_trajectory(sample),
                                  (sample.get("quality") or {}).get("pts") or [],
                                  (sample.get("analysis") or {}).get("windows") or [],
                                  media, (config.get("policy") or {}).get("geometry") or {})
        windows = build_wam_windows(sample, geometry, (config.get("policy") or {}).get("wam") or {})
        valid_windows = [window for window in windows if window.get("valid")]
        for window in valid_windows:
            window["text"] = _wam_text(sample, window)
        labels = []
        for window in valid_windows:
            result = build_motion_labels(geometry, window["endpoint_pairs"])
            for label in result["labels"]:
                label["window_id"] = window["window_id"]
            labels.extend(result["labels"])
            counts["skipped_pairs"] += len(result["skipped"])
        tasks = _derive_tasks(sample, geometry, windows, config)
        for task in tasks:
            task["goals"] = []
            for anchor in task["anchors"]:
                history = task["anchor_histories"].get(str(anchor), [anchor])
                anchored_task = dict(task, history_frame_indices=history)
                task["goals"].extend(build_navigation_goals(geometry, [anchored_task], [anchor], goal_policy))
            task["goal"] = task["goals"][0] if task["goals"] else None
        goals = [goal for task in tasks for goal in task["goals"]]
        geometry_map[sample_id] = geometry
        windows_map[sample_id] = windows
        tasks_map[sample_id] = tasks
        labels_all.extend(labels)
        goals_all.extend(goals)
        counts["valid_windows"] += len(valid_windows)
        counts["skipped_windows"] += len(windows) - len(valid_windows)
        counts["valid_labels"] += sum(label["valid"] for label in labels)
        counts["invalid_labels"] += sum(not label["valid"] for label in labels)
        counts["valid_goals"] += sum(goal.get("valid") is True for goal in goals)
        policy = _eligibility_policy(config, [geometry], identity)
        if scale is not None:
            policy["metric_scale"] = scale
        if extrinsics is not None:
            policy["body_extrinsics"] = extrinsics
        evaluation = _sample_evaluation(sample, geometry, valid_windows, tasks, [], policy,
                                        identity["parent_manifest_sha256"])
        eligibility_samples.append({
            "sample_id": sample_id, "candidate_digest": evaluation["candidate_digest"],
            "candidate_identity": evaluation["candidate_identity"],
            "profiles": evaluation["profiles"],
            "windows": [window["window_id"] for window in valid_windows],
            "tasks": [task["task_id"] for task in tasks if task.get("goal") and task["goal"].get("valid")],
        })
    atomic_json(staging / "identity.json", identity)
    atomic_json(staging / "config.json", _frozen_config(config))
    atomic_json(staging / "geometry_checks.json",
                {"schema_version": "wam-geometry-v1", "samples": geometry_map})
    atomic_bytes(staging / "motion_labels.npz", _labels_npz_bytes(labels_all))
    atomic_bytes(staging / "goal_labels.npz", _goals_npz_bytes(goals_all))
    for sample in samples:
        sample_id = sample["sample_id"]
        for window in windows_map[sample_id]:
            if window.get("valid"):
                window["text"] = _wam_text(sample, window)
        _write_jsonl(staging / "windows.jsonl",
                     [window for window in windows_map[sample_id] if window.get("valid")], append=True)
        _write_jsonl(staging / "tasks.jsonl",
                     [{**task,
                       "content_digest": digest({"task": task["task_id"],
                                                 "goal": task.get("goal"),
                                                 "instruction": task.get("instruction")})}
                      for task in tasks_map[sample_id]], append=True)
    atomic_json(staging / "eligibility.json",
                {"schema_version": "wam-eligibility-v1", "samples": eligibility_samples})
    report = {"schema_version": "wam-derived-report-v1", "samples": len(samples),
              "counts": counts, "profiles": config.get("profiles"),
              "hdf5_contract_comparison": HDF5_COMPARISON,
              "seconds": None}
    report["seconds"] = time.monotonic() - started
    atomic_json(staging / "report.json", report)
    files = inventory(staging)
    manifest_payload = {"schema_version": SCHEMA_VERSION, "complete": True,
                        "derivation_id": identity["derivation_id"],
                        "parent_manifest_sha256": identity["parent_manifest_sha256"],
                        "files": files}
    atomic_json(staging / "manifest.json", manifest_payload)
    return manifest_payload


def _labels_npz_bytes(labels):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **_labels_arrays(labels))
    return buffer.getvalue()


def _goals_npz_bytes(goals):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **_goals_arrays(goals))
    return buffer.getvalue()


def _write_jsonl(path, rows, append=False):
    payload = b"".join(json.dumps(row, ensure_ascii=False, sort_keys=True).encode() + b"\n" for row in rows)
    if append and path.exists():
        payload = path.read_bytes() + payload
    atomic_bytes(path, payload)


def _build_action(review_dir, config, output_root):
    bundle = Path(review_dir)
    _check_paths(bundle, output_root)
    reject_embedded_secrets(config)
    manifest, samples, _ = _read_parent(bundle)
    parent_sha = sha256(bundle / "dataset_manifest.json")
    code = _code_identity()
    identity = {"schema_version": "wam-derived-identity-v1",
                "derivation_id": None, "parent_bundle": str(bundle.resolve()),
                "parent_manifest_sha256": parent_sha,
                "parent_dataset_version": manifest.get("dataset_version"),
                "code_manifest": code["files"], "code_manifest_sha256": code["sha256"],
                "config_sha256": digest(_frozen_config(config)),
                "base_derivation_id": None, "annotation": None, "created_at": timestamp()}
    identity["derivation_id"] = "wam_" + digest([SCHEMA_VERSION, parent_sha, code["sha256"],
                                                 identity["config_sha256"]])[:24]
    target = Path(output_root) / "derived" / "wam" / identity["derivation_id"]
    manifest_payload, created = _freeze(
        target, lambda staging: _write_candidate(staging, bundle, manifest, samples, config, identity))
    eligibility = read_json(target / "eligibility.json")
    report = read_json(target / "report.json")
    profiles = {profile: {"candidate": sum(item["profiles"][profile]["candidate"] for item in eligibility["samples"]),
                          "eligible": sum(item["profiles"][profile]["eligible"] for item in eligibility["samples"])}
                for profile in (config.get("profiles") or []) if profile in eligibility["samples"][0]["profiles"]}
    return {"ok": True, "action": "build", "derivation_id": identity["derivation_id"],
            "derived_dir": str(target), "created": created,
            "training_release_created": False, "profiles": profiles, "report": report,
            "candidate_digest": eligibility["samples"][0]["candidate_digest"]}


def _annotate_action(review_dir, config, output_root):
    base_id = config.get("derivation_id")
    if not base_id:
        raise ValueError("derivation_id_required")
    bundle = Path(review_dir)
    _check_paths(bundle, output_root)
    reject_embedded_secrets(config)
    base_dir = Path(output_root) / "derived" / "wam" / base_id
    _verify_directory(base_dir)
    identity = read_json(base_dir / "identity.json")
    if digest(_frozen_config(config)) != identity.get("config_sha256"):
        raise ValueError("derivation_config_changed")
    scale, extrinsics = _unified_evidence(config)
    parent = Path(identity["parent_bundle"])
    if Path(review_dir).resolve() != parent.resolve():
        raise ValueError("review_dir_does_not_match_derivation")
    manifest, samples, _ = _read_parent(parent)
    if sha256(parent / "dataset_manifest.json") != identity["parent_manifest_sha256"]:
        raise ValueError("parent_bundle_changed")
    model = (config.get("annotation") or {}).get("model")
    if not isinstance(model, dict):
        raise ValueError("annotation_model_missing")
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    tasks = [json.loads(line) for line in (base_dir / "tasks.jsonl").read_text().splitlines() if line.strip()]
    cache_root = (Path(output_root) / "derived" / "wam_annotations" / base_id
                  / digest(model)[:16])
    annotated = []
    for task in tasks:
        sample = samples_by_id[task["sample_id"]]
        media = _sample_media(parent, sample, manifest)
        media["pts"] = (sample.get("quality") or {}).get("pts") or []
        instruction = (task.get("instruction") or {})
        result = annotate_navigation_tasks([{
            "task_id": task["task_id"], "sample_id": task["sample_id"],
            "task_start_frame": task["task_start_frame"], "task_end_frame": task["task_end_frame"],
            "history_frame_indices": task.get("history_frame_indices") or [],
            "instruction": instruction.get("instruction"),
            "instruction_verified": instruction.get("admitted") is True,
        }], media, model, cache_root)[0]
        annotated.append((task, result))
    annotation_digests = [result["content_digest"] for _, result in annotated]
    new_identity = dict(identity,
                        derivation_id="wam_" + digest([base_id, annotation_digests])[:24],
                        base_derivation_id=base_id,
                        annotation={"model": {key: model.get(key) for key in ("model", "revision")},
                                    "content_digests": annotation_digests,
                                    "config_sha256": digest(model)},
                        created_at=timestamp())
    target = Path(output_root) / "derived" / "wam" / new_identity["derivation_id"]

    def builder(staging):
        for name in ("geometry_checks.json", "motion_labels.npz", "goal_labels.npz", "config.json"):
            shutil.copyfile(base_dir / name, staging / name)
        annotations = staging / "annotations"
        annotations.mkdir()
        merged_tasks = []
        for task, result in annotated:
            receipt = cache_root / task["task_id"]
            if receipt.is_dir():
                shutil.copytree(receipt, annotations / task["task_id"], dirs_exist_ok=True)
            merged = dict(task, instruction=result)
            merged["content_digest"] = digest({"task": merged["task_id"], "goal": merged.get("goal"),
                                               "instruction": merged.get("instruction")})
            merged_tasks.append(merged)
        _write_jsonl(staging / "tasks.jsonl", merged_tasks)
        shutil.copyfile(base_dir / "windows.jsonl", staging / "windows.jsonl")
        geometry_map = read_json(base_dir / "geometry_checks.json")["samples"]
        windows_by_sample = _windows_by_sample(base_dir / "windows.jsonl")
        policy = _eligibility_policy(config, list(geometry_map.values()), new_identity)
        if scale is not None:
            policy["metric_scale"] = scale
        if extrinsics is not None:
            policy["body_extrinsics"] = extrinsics
        eligibility_samples = []
        for sample in samples:
            sid = sample["sample_id"]
            evaluation = _sample_evaluation(
                sample, geometry_map[sid], windows_by_sample.get(sid, []),
                [task for task in merged_tasks if task["sample_id"] == sid], [], policy,
                new_identity["parent_manifest_sha256"])
            eligibility_samples.append({
                "sample_id": sid, "candidate_digest": evaluation["candidate_digest"],
                "candidate_identity": evaluation["candidate_identity"],
                "profiles": evaluation["profiles"],
                "windows": [window["window_id"] for window in windows_by_sample.get(sid, []) if window.get("valid")],
                "tasks": [task["task_id"] for task in merged_tasks
                          if task["sample_id"] == sid and task.get("goal") and task["goal"].get("valid")],
            })
        atomic_json(staging / "identity.json", new_identity)
        atomic_json(staging / "eligibility.json",
                    {"schema_version": "wam-eligibility-v1", "samples": eligibility_samples})
        report = read_json(base_dir / "report.json")
        report["annotated_tasks"] = len(merged_tasks)
        report["annotation_model"] = new_identity["annotation"]["model"]
        atomic_json(staging / "report.json", report)
        files = inventory(staging)
        payload = {"schema_version": SCHEMA_VERSION, "complete": True,
                   "derivation_id": new_identity["derivation_id"],
                   "base_derivation_id": base_id,
                   "parent_manifest_sha256": new_identity["parent_manifest_sha256"],
                   "files": files}
        atomic_json(staging / "manifest.json", payload)
        return payload

    manifest_payload, created = _freeze(target, builder)
    failed_tasks = [task["task_id"] for task, result in annotated if result.get("execution") != "succeeded"]
    return {"ok": not failed_tasks, "action": "annotate", "failed_tasks": failed_tasks,
            "derivation_id": new_identity["derivation_id"],
            "base_derivation_id": base_id, "derived_dir": str(target), "created": created,
            "training_release_created": False,
            "annotation_model": new_identity["annotation"]["model"]}


def _windows_by_sample(path):
    grouped = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            window = json.loads(line)
            grouped.setdefault(window["sample_id"], []).append(window)
    return grouped


def _tasks_by_sample(path):
    grouped = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            task = json.loads(line)
            grouped.setdefault(task["sample_id"], []).append(task)
    return grouped


def _admit_reviewed_instructions(tasks, reviews, digests):
    for task in tasks:
        instruction = task.get("instruction")
        if not instruction or instruction.get("admitted"):
            continue
        for review in reviews:
            if review.get("profile") not in (*VLA_PROFILES, "all"):
                continue
            if review.get("decision") != "keep" or review.get("candidate_digest") != digests.get(task["sample_id"]):
                continue
            scope = review.get("scope") or review.get("task_id")
            if scope not in {task["task_id"], "all", None}:
                continue
            instruction.update({"admitted": True, "review_status": "verified"})
            break
    return tasks


def _copy_clip(staging, bundle, sample, segment, videos):
    artifact = (sample.get("segments") or {}).get("artifact_dir")
    source = Path(bundle) / artifact / segment["media"]
    relative = f"videos/{sample['sample_id']}_{segment['segment_id']}.mp4"
    target = Path(staging) / relative
    if relative not in videos:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        videos[relative] = sha256(target)
    return relative, videos[relative]


def _source_groups(config, samples, parent_bundle, selected_sample_ids):
    """显式分组优先；否则按源视频哈希并组，并合并父包的重复对。"""
    if config.get("sample_groups"):
        return config["sample_groups"]
    selected = set(selected_sample_ids)
    rows = [sample for sample in samples if sample["sample_id"] in selected]
    by_source = {}
    for sample in rows:
        sha = (sample.get("source") or {}).get("sha256") or sample["sample_id"]
        by_source.setdefault(sha, []).append(sample["sample_id"])
    parent = {sample_id: sample_id for ids in by_source.values() for sample_id in ids}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for ids in by_source.values():
        for sample_id in ids[1:]:
            union(ids[0], sample_id)

    duplicates = Path(parent_bundle) / "duplicates.json"
    if duplicates.is_file():
        for pair in (read_json(duplicates).get("pairs") or []):
            left, right = pair.get("left"), pair.get("right")
            if left in parent and right in parent:
                union(left, right)
    merged = {}
    for sample_id in parent:
        merged.setdefault(find(sample_id), []).append(sample_id)
    source_by_sample = {sample["sample_id"]: (sample.get("source") or {}).get("sha256")
                        for sample in rows}
    groups = []
    for members in merged.values():
        members = sorted(members)
        shas = {source_by_sample.get(member) for member in members if source_by_sample.get(member)}
        groups.append({"group_id": "source_" + digest(members)[:16], "sample_ids": members,
                       "source_sha256": shas.pop() if len(shas) == 1 else None})
    return groups


def _validate_groups(groups, selected_sample_ids):
    covered = {sample_id for group in groups for sample_id in group.get("sample_ids", [])}
    if sorted(set(selected_sample_ids) - covered):
        raise ValueError("split_group_missing")


def _write_release(staging, bundle, derived, samples, config, selected_profiles, reviews,
                   identity, split_result, release_id, tasks):
    videos, windows_out, tasks_out, goals_out, labels_raw, pretrain_out = {}, [], [], [], [], []
    seen_windows, seen_tasks, seen_pretrain = set(), set(), set()
    profile_counts = {profile: 0 for profile in selected_profiles}
    skipped = []
    motion = np.load(derived / "motion_labels.npz", allow_pickle=False)
    motion_by_window = {}
    for index, window_id in enumerate(motion["window_id"]):
        motion_by_window.setdefault(str(window_id), []).append(index)
    goals_npz = np.load(derived / "goal_labels.npz", allow_pickle=False)
    goals_by_task = {}
    for index, task_id in enumerate(goals_npz["task_id"]):
        goals_by_task.setdefault(str(task_id), []).append(index)
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    windows_by_sample = _windows_by_sample(derived / "windows.jsonl")
    for profile, sample_ids in selected_profiles.items():
        for sample_id in sample_ids:
            sample = samples_by_id[sample_id]
            split = split_result["samples"].get(sample_id)
            if profile == WAM_PROFILE:
                for window in windows_by_sample.get(sample_id, []):
                    if not window.get("valid") or window["window_id"] in seen_windows:
                        continue
                    mapped = map_source_frames(bundle, sample,
                                         window["history_frame_indices"] + window["future_frame_indices"])
                    if mapped is None:
                        skipped.append({"profile": profile, "window_id": window["window_id"],
                                        "reason": "frame_mapping_failed"})
                        continue
                    video, video_sha = _copy_clip(staging, bundle, sample, mapped["segment"], videos)
                    windows_out.append({
                        "schema_version": "wam-release-window-v1", "profile": profile,
                        "window_id": window["window_id"], "sample_id": sample_id, "split": split,
                        "video": video, "video_sha256": video_sha,
                        "source_frame_range": mapped["source_frame_range"],
                        "history": mapped["rows"][:len(window["history_frame_indices"])],
                        "future": mapped["rows"][len(window["history_frame_indices"]):],
                        "training_input_frame_indices": list(window["training_input_frame_indices"]),
                        "target_frame_indices": list(window["target_frame_indices"]),
                        "coordinate_frame_id": window["coordinate_frame_id"],
                        "scale_status": window.get("scale_status"),
                        "scale_domain_id": window.get("scale_domain_id"),
                        "text": window.get("text"),
                    })
                    seen_windows.add(window["window_id"])
                    profile_counts[profile] += 1
                    labels_raw.extend(motion_by_window.get(window["window_id"], []))
            elif profile in VLA_PROFILES:
                for task in tasks:
                    if task["sample_id"] != sample_id or task["task_id"] in seen_tasks:
                        continue
                    goal = task.get("goal") or {}
                    if not goal.get("valid"):
                        skipped.append({"profile": profile, "task_id": task["task_id"],
                                        "reason": "invalid_goal"})
                        continue
                    if (task.get("instruction") or {}).get("admitted") is not True:
                        skipped.append({"profile": profile, "task_id": task["task_id"],
                                        "reason": "instruction_not_admitted"})
                        continue
                    if profile == "vla_goal3d_native_v1" and goal.get("units") != "source_native_units":
                        skipped.append({"profile": profile, "task_id": task["task_id"],
                                        "reason": "native_goal_units_not_native"})
                        continue
                    if profile.endswith("metric_v1") and not goal.get("metric_ready"):
                        skipped.append({"profile": profile, "task_id": task["task_id"],
                                        "reason": "metric_goal_missing"})
                        continue
                    observations = []
                    for target in task.get("goals") or [goal]:
                        if not target.get("valid"):
                            continue
                        history = target.get("training_input_frame_indices") or []
                        if not history or history[-1] != target.get("anchor_frame_index"):
                            raise ValueError("navigation_goal_history_mismatch")
                        mapped = map_source_frames(bundle, sample, history)
                        if mapped is None:
                            continue
                        video, video_sha = _copy_clip(staging, bundle, sample, mapped["segment"], videos)
                        observations.append({"anchor_frame_index": target["anchor_frame_index"],
                                             "video": video, "video_sha256": video_sha,
                                             "source_frame_range": mapped["source_frame_range"],
                                             "history": mapped["rows"], "goal": target})
                    if not observations:
                        skipped.append({"profile": profile, "task_id": task["task_id"],
                                        "reason": "frame_mapping_failed"})
                        continue
                    first = observations[0]
                    tasks_out.append({
                        "schema_version": "wam-release-task-v1", "profile": profile,
                        "task_id": task["task_id"], "sample_id": sample_id, "split": split,
                        "video": first["video"], "video_sha256": first["video_sha256"],
                        "source_frame_range": first["source_frame_range"],
                        "history": first["history"], "observations": observations,
                        "instruction": task.get("instruction"),
                        "goal": first["goal"], "goals": [o["goal"] for o in observations],
                        "coordinate_frame_id": task.get("coordinate_frame_id"),
                    })
                    seen_tasks.add(task["task_id"])
                    profile_counts[profile] += 1
                    anchors = {o["anchor_frame_index"] for o in observations}
                    goals_out.extend(index for index in goals_by_task.get(task["task_id"], [])
                                     if bool(goals_npz["valid"][index])
                                     and int(goals_npz["anchor_frame_index"][index]) in anchors)
            elif profile == "video_pretrain":
                segments = segments_by_sample(sample)
                if not segments:
                    skipped.append({"profile": profile, "sample_id": sample_id,
                                    "reason": "segment_missing"})
                for segment in segments.values():
                    key = (sample_id, segment["segment_id"])
                    if key in seen_pretrain:
                        continue
                    video, video_sha = _copy_clip(staging, bundle, sample, segment, videos)
                    rows = [{"source_frame_index": source,
                             "local_frame_index": row["segment_frame_index"],
                             "source_pts_seconds": row["source_pts_seconds"],
                             "clip_pts_seconds": row["clip_pts_seconds"]}
                            for source, row in sorted(mapping_rows(bundle, sample, segment).items())]
                    pretrain_out.append({"schema_version": "wam-pretrain-clip-v1",
                                         "profile": profile, "sample_id": sample_id,
                                         "segment_id": segment["segment_id"], "split": split,
                                         "video": video, "video_sha256": video_sha,
                                         "frames": rows})
                    seen_pretrain.add(key)
                    profile_counts[profile] += 1
    if all(count == 0 for count in profile_counts.values()):
        raise ValueError("no_exportable_items")
    empty_profiles = [profile for profile, count in profile_counts.items() if count == 0]
    included_profiles = sorted(profile for profile, count in profile_counts.items() if count > 0)
    motion_selected = {key: value for key, value in {
        "window_id": motion["window_id"][labels_raw],
        "anchor_frame_index": motion["anchor_frame_index"][labels_raw],
        "future_frame_index": motion["future_frame_index"][labels_raw],
        "delta_t": motion["delta_t"][labels_raw],
        "relative_transform": motion["relative_transform"][labels_raw],
        "translation_start_camera": motion["translation_start_camera"][labels_raw],
        "rotation_vector_rad": motion["rotation_vector_rad"][labels_raw],
        "valid": motion["valid"][labels_raw],
        "coordinate_frame_id": motion["coordinate_frame_id"][labels_raw],
        "scale_status": motion["scale_status"][labels_raw],
        "scale_domain_id": motion["scale_domain_id"][labels_raw],
        "metric_ground_truth": motion["metric_ground_truth"][labels_raw],
    }.items()}
    goals_selected = {key: value[goals_out] for key, value in {
        "task_id": goals_npz["task_id"], "sample_id": goals_npz["sample_id"],
        "anchor_frame_index": goals_npz["anchor_frame_index"],
        "goal_frame_index": goals_npz["goal_frame_index"],
        "goal_camera": goals_npz["goal_camera"], "goal_meters": goals_npz["goal_meters"],
        "goal_body": goals_npz["goal_body"], "units": goals_npz["units"],
        "metric_ready": goals_npz["metric_ready"], "valid": goals_npz["valid"],
        "scale_status": goals_npz["scale_status"], "scale_domain_id": goals_npz["scale_domain_id"],
        "coordinate_frame_id": goals_npz["coordinate_frame_id"],
    }.items()}
    _write_jsonl(staging / "windows.jsonl", windows_out)
    _write_jsonl(staging / "tasks.jsonl", tasks_out)
    if pretrain_out:
        _write_jsonl(staging / "video_pretrain.jsonl", pretrain_out)
    _write_npz(staging / "motion_labels.npz", motion_selected)
    _write_npz(staging / "goal_labels.npz", goals_selected)
    metadata = {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "profiles": included_profiles,
        "requested_profiles": sorted(selected_profiles),
        "empty_profiles": empty_profiles,
        "profile_counts": profile_counts,
        "skipped_items": skipped,
        "split": split_result["counts"], "empty_splits": split_result["empty_splits"],
        "group_splits": {group_id: {"split": info["split"], "sample_ids": info["sample_ids"]}
                         for group_id, info in split_result["groups"].items()},
        "target_coordinate_frame": ((config.get("policy") or {}).get("eligibility") or {}).get("target_coordinate_frame"),
        "normalization_scope": "train_only",
        "coordinate_frames": sorted({window["coordinate_frame_id"] for window in windows_out}
                                    | {task["coordinate_frame_id"] for task in tasks_out}),
        "scale_domains": sorted({window.get("scale_domain_id") for window in windows_out
                                 if window.get("scale_domain_id")}
                                | {value for value in goals_selected["scale_domain_id"].tolist() if value}),
        "counts": {"windows": len(windows_out), "tasks": len(tasks_out),
                   "motion_labels": int(len(labels_raw)), "goal_labels": int(len(goals_out)),
                   "video_pretrain_clips": len(pretrain_out)},
        "derivation_id": identity["derivation_id"],
        "training_release_created": True,
    }
    atomic_json(staging / "metadata.json", metadata)
    files = inventory(staging)
    payload = {"schema_version": RELEASE_SCHEMA_VERSION, "complete": True,
               "release_id": release_id, "derivation_id": identity["derivation_id"],
               "profiles": included_profiles, "files": files}
    atomic_json(staging / "manifest.json", payload)
    return payload


def _export_action(review_dir, config, output_root, require_eligible):
    derivation_id = config.get("derivation_id")
    if not derivation_id:
        raise ValueError("derivation_id_required")
    bundle = Path(review_dir)
    _check_paths(bundle, output_root)
    reject_embedded_secrets(config)
    derived = Path(output_root) / "derived" / "wam" / derivation_id
    _verify_directory(derived)
    identity = read_json(derived / "identity.json")
    if digest(_frozen_config(config)) != identity.get("config_sha256"):
        raise ValueError("derivation_config_changed")
    scale, extrinsics = _unified_evidence(config)
    parent = Path(identity["parent_bundle"])
    if Path(review_dir).resolve() != parent.resolve():
        raise ValueError("review_dir_does_not_match_derivation")
    manifest, samples, _ = _read_parent(parent)
    if sha256(parent / "dataset_manifest.json") != identity["parent_manifest_sha256"]:
        raise ValueError("parent_bundle_changed")
    geometry_map = read_json(derived / "geometry_checks.json")["samples"]
    windows_by_sample = _windows_by_sample(derived / "windows.jsonl")
    tasks = [json.loads(line) for line in (derived / "tasks.jsonl").read_text().splitlines() if line.strip()]
    reviews = config.get("reviews") or []
    stored = read_json(derived / "eligibility.json")["samples"]
    digests = {item["sample_id"]: item["candidate_digest"] for item in stored}
    tasks = _admit_reviewed_instructions(tasks, reviews, digests)
    tasks_by_sample = {}
    for task in tasks:
        tasks_by_sample.setdefault(task["sample_id"], []).append(task)
    policy = _eligibility_policy(config, list(geometry_map.values()), identity)
    if scale is not None:
        policy["metric_scale"] = scale
    if extrinsics is not None:
        policy["body_extrinsics"] = extrinsics
    evaluations = {}
    for sample in samples:
        sid = sample["sample_id"]
        evaluations[sid] = _sample_evaluation(
            sample, geometry_map[sid], windows_by_sample.get(sid, []),
            tasks_by_sample.get(sid, []), reviews, policy, identity["parent_manifest_sha256"])
    profiles = config.get("profiles") or list(evaluations[samples[0]["sample_id"]]["profiles"])
    selected_profiles, failed_profiles = {}, []
    for profile in profiles:
        eligible = [sid for sid, evaluation in evaluations.items()
                    if evaluation["profiles"].get(profile, {}).get("eligible")]
        candidates = [sid for sid, evaluation in evaluations.items()
                      if evaluation["profiles"].get(profile, {}).get("candidate")]
        if require_eligible:
            selected_profiles[profile] = eligible
            if not eligible:
                failed_profiles.append(profile)
        else:
            selected_profiles[profile] = candidates
    if not require_eligible:
        report = {"schema_version": "wam-export-candidate-v1",
                  "derivation_id": derivation_id,
                  "profiles": {profile: {"samples": selected_profiles[profile]}
                               for profile in profiles},
                  "training_release_created": False}
        reports = Path(output_root) / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        atomic_json(reports / f"export_candidate_{derivation_id}.json", report)
        return {"ok": True, "action": "export", "training_release_created": False,
                "candidate_report": report}
    if not any(selected_profiles.values()):
        return {"ok": False, "action": "export", "training_release_created": False,
                "failed_profiles": failed_profiles, "reasons": ["no_eligible_items"]}
    selected_sample_ids = sorted({sample_id for ids in selected_profiles.values() for sample_id in ids})
    groups = _source_groups(config, samples, identity["parent_bundle"], selected_sample_ids)
    _validate_groups(groups, selected_sample_ids)
    split_result = assign_source_splits(groups, seed=config.get("split_seed", 0),
                                        existing_splits=config.get("existing_splits"))
    missing_splits = [sample_id for sample_id in selected_sample_ids
                      if sample_id not in split_result["samples"]]
    if missing_splits:
        raise ValueError("split_group_missing")
    selected_window_ids = sorted(
        window["window_id"]
        for profile, sample_ids in selected_profiles.items() if profile == WAM_PROFILE
        for sample_id in sample_ids
        for window in windows_by_sample.get(sample_id, []) if window.get("valid"))
    vla_samples = {sample_id for profile, ids in selected_profiles.items()
                   if profile in VLA_PROFILES for sample_id in ids}
    selected_task_ids = sorted(task["task_id"] for task in tasks
                               if task["sample_id"] in vla_samples
                               and (task.get("instruction") or {}).get("admitted") is True)
    selected_content = {"profiles": selected_profiles, "reviews": reviews,
                        "windows": selected_window_ids, "tasks": selected_task_ids}
    release_id = "release_" + digest([derivation_id, selected_content, identity["config_sha256"]])[:24]
    release_dir = Path(output_root) / "training_releases" / release_id
    try:
        payload, created = _freeze(
            release_dir,
            lambda staging: _write_release(staging, bundle, derived, samples, config,
                                           selected_profiles, reviews, identity, split_result,
                                           release_id, tasks),
            missing_code="release_manifest_missing")
    except ValueError as error:
        if str(error) == "no_exportable_items":
            return {"ok": False, "action": "export", "training_release_created": False,
                    "failed_profiles": sorted(selected_profiles),
                    "reasons": ["no_exportable_items"]}
        raise
    metadata = read_json(release_dir / "metadata.json")
    failed_profiles = list(dict.fromkeys(failed_profiles + metadata.get("empty_profiles", [])))
    return {"ok": not failed_profiles, "action": "export",
            "training_release_created": True, "release_id": release_id,
            "release_dir": str(release_dir), "created": created,
            "profiles": metadata.get("profile_counts",
                                     {profile: len(selected_profiles[profile]) for profile in profiles}),
            "failed_profiles": failed_profiles}


def build_wam_dataset(review_dir, config, output_root, require_eligible=False):
    action = (config or {}).get("action", "build")
    if action == "build":
        return _build_action(review_dir, config, output_root)
    if action == "annotate":
        return _annotate_action(review_dir, config, output_root)
    if action == "export":
        return _export_action(review_dir, config, output_root, require_eligible)
    raise ValueError("unknown_wam_action")


def _verify_release(release_dir):
    release_dir = Path(release_dir)
    manifest_path = release_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("release_manifest_missing")
    manifest = read_json(manifest_path)
    if manifest.get("complete") is not True:
        raise ValueError("release_incomplete")
    check_files(release_dir, manifest["files"])
    return manifest


def _clip_pts(video):
    _, pts = probe(video)
    return pts


def _decode_mapped(video, probed, rows, source_range, tolerance=1e-3):
    if any(not (source_range[0] <= row["source_frame_index"] < source_range[1]) for row in rows):
        raise ValueError("source_frame_not_in_release")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError("release_video_unavailable")
    frames = []
    try:
        for row in rows:
            local = row["local_frame_index"]
            if not 0 <= local < len(probed):
                raise ValueError("release_frame_out_of_range")
            if abs(probed[local] - row["clip_pts_seconds"]) > tolerance:
                raise ValueError("release_clip_pts_mismatch")
            capture.set(cv2.CAP_PROP_POS_FRAMES, local)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("release_frame_decode_failed")
            frames.append(frame)
    finally:
        capture.release()
    return frames


def _npz_dict(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_wam_window(release_dir, window_id):
    release = Path(release_dir)
    _verify_release(release)
    records = [json.loads(line) for line in (release / "windows.jsonl").read_text().splitlines() if line.strip()]
    record = next((item for item in records if item["window_id"] == window_id
                   and item.get("profile") == WAM_PROFILE), None)
    if record is None:
        raise ValueError("wam_window_not_found")
    video = release / record["video"]
    probed = _clip_pts(video)
    history = _decode_mapped(video, probed, record["history"], record["source_frame_range"])
    future = _decode_mapped(video, probed, record["future"], record["source_frame_range"])
    labels = _npz_dict(release / "motion_labels.npz")
    selected = []
    for index, item_window in enumerate(labels["window_id"]):
        if str(item_window) == window_id:
            selected.append({key: (value[index].tolist() if hasattr(value[index], "tolist") else value[index])
                             for key, value in labels.items()})
    return {"window_id": window_id, "window": record, "history_frames": history,
            "future_frames": future, "labels": selected, "split": record.get("split")}


def load_navigation_sample(release_dir, sample_id):
    release = Path(release_dir)
    _verify_release(release)
    tasks = [json.loads(line) for line in (release / "tasks.jsonl").read_text().splitlines() if line.strip()]
    tasks = [task for task in tasks if task["sample_id"] == sample_id]
    if not tasks:
        raise ValueError("navigation_sample_not_found")
    goals = _npz_dict(release / "goal_labels.npz")
    results = []
    for task in tasks:
        observations = []
        clip_times = {}
        records = task.get("observations") or [{"video": task["video"],
                    "history": task["history"], "source_frame_range": task["source_frame_range"],
                    "goal": task["goal"]}]
        for record in records:
            goal = record["goal"]
            indices = [row["source_frame_index"] for row in record["history"]]
            if not indices or indices[-1] != goal.get("anchor_frame_index"):
                raise ValueError("navigation_goal_history_mismatch")
            video = release / record["video"]
            if record["video"] not in clip_times:
                clip_times[record["video"]] = _clip_pts(video)
            history = _decode_mapped(video, clip_times[record["video"]], record["history"],
                                     record["source_frame_range"])
            observations.append({"goal": goal, "history_frames": history,
                                 "history_frame_indices": indices,
                                 "video": record["video"]})
        task_goals = []
        for index, item_task in enumerate(goals["task_id"]):
            if str(item_task) == task["task_id"]:
                task_goals.append({key: (value[index].tolist() if hasattr(value[index], "tolist") else value[index])
                                   for key, value in goals.items()})
        instruction = (task.get("instruction") or {}).get("instruction")
        results.append({"task_id": task["task_id"], "instruction": instruction,
                        "instruction_origin": (task.get("instruction") or {}).get("instruction_origin"),
                        "goal": task.get("goal"), "goals": task_goals,
                        "history_frames": observations[0]["history_frames"],
                        "observations": observations, "split": task.get("split"),
                        "video": task["video"]})
    return {"sample_id": sample_id, "tasks": results}

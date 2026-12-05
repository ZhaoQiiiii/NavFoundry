"""从冻结复核包与派生目录导出标准候选数据包。

导出层只读取上游清单中列出的文件，复制共享媒体、标签和证据，生成用途索引、
包内相对引用与追溯清单。候选包不是训练发布：``training_release_created`` 与
``training_eligible`` 恒为 false，人工审核与训练准入规则保持不变。
"""
import io
import json
import re
import shutil
import uuid
from pathlib import Path

import numpy as np

from common.storage.local import (
    atomic_bytes,
    atomic_json,
    canonical,
    check_files,
    digest,
    inventory,
    read_json,
    sha256,
)
from drone_pipeline.tasks.conversion.dataset_export.media_bundle import map_source_frames
from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle_contract import (
    CANDIDATE_BUNDLES_DIR,
    CANDIDATE_SCHEMA_VERSION,
    DERIVED_MANIFEST_PATH,
    EXPORTER_VERSION,
    INDEX_PATHS,
    MANIFEST_PATH,
    PARENT_MANIFEST_PATH,
    PATH_MAPPING_PATH,
    STATUS_PATH,
    relative_parts,
    validate_candidate_manifest,
)
from drone_pipeline.tasks.evaluation.manifest_validate.candidate_bundle import (
    verify_candidate_bundle,
)

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
WAM_PROFILE = "wam_camera_motion_native_v1"
CODE_FILES = (
    "drone_pipeline/tasks/conversion/dataset_export/candidate_bundle.py",
    "drone_pipeline/tasks/conversion/dataset_export/candidate_bundle_contract.py",
    "drone_pipeline/tasks/conversion/dataset_export/media_bundle.py",
)


def require_identifier(value, field):
    if not isinstance(value, str) or not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError("candidate_invalid_identifier: " + field)
    return value


def require_child_name(value, field):
    if (not isinstance(value, str) or not value or ".." in Path(value).parts
            or Path(value).name != value):
        raise ValueError("candidate_invalid_identifier: " + field)
    return value


def exporter_identity():
    runtime = Path(__file__).resolve().parents[4]
    files = [{"path": relative, "sha256": sha256(runtime / relative)}
             for relative in CODE_FILES]
    files.sort(key=lambda row: row["path"])
    return {"version": EXPORTER_VERSION, "code_files": files, "code_sha256": digest(files)}


def read_parent(review_dir):
    review = Path(review_dir)
    manifest_path = review / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("candidate_parent_manifest_missing")
    manifest = read_json(manifest_path)
    files = {row["path"] for row in manifest.get("files") or []}
    if "samples.jsonl" not in files:
        raise ValueError("candidate_parent_inventory_incomplete")
    check_files(review, manifest.get("files") or [])
    samples = [json.loads(line) for line in
               (review / "samples.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    return review, manifest, samples, files


def read_derived(derived_dir, review, parent_sha):
    derived = Path(derived_dir)
    manifest_path = derived / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("candidate_derived_manifest_missing")
    manifest = read_json(manifest_path)
    if manifest.get("complete") is not True:
        raise ValueError("candidate_derived_incomplete")
    files = {row["path"] for row in manifest.get("files") or []}
    required = {"identity.json", "config.json", "geometry_checks.json", "motion_labels.npz",
                "goal_labels.npz", "windows.jsonl", "tasks.jsonl", "eligibility.json",
                "report.json"}
    if required - files:
        raise ValueError("candidate_derived_inventory_incomplete")
    check_files(derived, manifest.get("files") or [])
    identity = read_json(derived / "identity.json")
    if Path(identity.get("parent_bundle", "")).resolve() != review.resolve():
        raise ValueError("candidate_derived_parent_mismatch")
    if identity.get("parent_manifest_sha256") != parent_sha:
        raise ValueError("candidate_parent_manifest_changed")
    if manifest.get("derivation_id") != identity.get("derivation_id"):
        raise ValueError("candidate_derived_identity_mismatch")
    if manifest.get("parent_manifest_sha256") != parent_sha:
        raise ValueError("candidate_parent_manifest_changed")
    return derived, manifest, identity, files


def check_output_scope(review, derived, output_root):
    root = Path(output_root).resolve()
    for input_dir in (review.resolve(), derived.resolve()):
        if root == input_dir or root.is_relative_to(input_dir) or input_dir.is_relative_to(root):
            raise ValueError("candidate_output_overlaps_input")


def verify_frozen_target(target, bundle_id, parent_sha, derived_sha):
    manifest_path = target / MANIFEST_PATH
    if not manifest_path.is_file():
        raise ValueError("candidate_bundle_corrupt: manifest_missing")
    try:
        manifest = read_json(manifest_path)
        validate_candidate_manifest(manifest)
        if manifest.get("bundle_id") != bundle_id:
            raise ValueError("bundle_id_mismatch")
        if (manifest.get("parent") or {}).get("manifest_sha256") != parent_sha:
            raise ValueError("parent_manifest_sha256_mismatch")
        if (manifest.get("derived") or {}).get("manifest_sha256") != derived_sha:
            raise ValueError("derived_manifest_sha256_mismatch")
        verification = verify_candidate_bundle(target)
        if not verification["passed"]:
            raise ValueError("; ".join(verification["errors"]))
    except ValueError as error:
        raise ValueError("candidate_bundle_corrupt: " + str(error)) from None
    return manifest


def export_result(bundle_id, bundle_dir, manifest, created):
    return {"ok": True, "bundle_id": bundle_id, "bundle_dir": str(bundle_dir),
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "training_release_created": False, "created": created,
            "counts": manifest["counts"], "missing": manifest["missing"]}


def export_candidate_bundle(review_dir, derived_dir, output_root):
    """导出（或复用）一个标准候选包；输入必须是冻结父包与已完成派生目录。"""
    review, parent_manifest, samples, parent_files = read_parent(review_dir)
    parent_sha = sha256(review / "dataset_manifest.json")
    derived, derived_manifest, identity, derived_files = read_derived(
        derived_dir, review, parent_sha)
    derived_sha = sha256(derived / "manifest.json")
    check_output_scope(review, derived, output_root)
    exporter = exporter_identity()
    bundle_id = "candidate_" + digest([CANDIDATE_SCHEMA_VERSION, exporter["code_sha256"],
                                       parent_sha, derived_sha])[:24]
    bundles_root = Path(output_root) / CANDIDATE_BUNDLES_DIR
    target = bundles_root / bundle_id
    if target.exists():
        manifest = verify_frozen_target(target, bundle_id, parent_sha, derived_sha)
        return export_result(bundle_id, target, manifest, False)
    bundles_root.mkdir(parents=True, exist_ok=True)
    staging = bundles_root / (".staging-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        manifest = write_bundle(staging, bundle_id, review, parent_manifest, samples,
                                 parent_files, parent_sha, derived, derived_files,
                                 derived_sha, identity, exporter)
        validate_candidate_manifest(manifest)
        check_files(staging, manifest["files"])
        verification = verify_candidate_bundle(staging)
        if not verification["passed"]:
            raise ValueError("candidate_bundle_verification_failed: "
                             + "; ".join(verification["errors"][:3]))
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return export_result(bundle_id, target, manifest, True)


def write_bundle(staging, bundle_id, review, parent_manifest, samples, parent_files,
                  parent_sha, derived, derived_files, derived_sha, identity, exporter):
    mapping_rows = []
    missing = []
    skipped_items = []

    def record(relative, role, source, original_sha256, transform):
        mapping_rows.append({"path": relative, "role": role, "source": source,
                             "original_sha256": original_sha256,
                             "sha256": sha256(staging / relative),
                             "transform": transform})

    def write_generated(relative, payload, role, source, transform="generated"):
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(destination, payload)
        record(relative, role, source, None, transform)
        return relative

    def write_json(relative, payload, role, source):
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(destination, payload)
        record(relative, role, source, None, "generated")
        return relative

    def copy_from_parent(relative, target, role, allow_unlisted=False):
        if relative not in parent_files and not allow_unlisted:
            raise ValueError("candidate_source_not_in_inventory: " + relative)
        source = review / relative
        original = sha256(source)
        destination = staging / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256(destination) != original:
            raise ValueError("candidate_copy_hash_mismatch: " + relative)
        record(target, role, {"kind": "parent", "path": relative}, original, "copy")
        return target

    def copy_from_derived(relative, target, role, allow_unlisted=False):
        if relative not in derived_files and not allow_unlisted:
            raise ValueError("candidate_source_not_in_inventory: " + relative)
        source = derived / relative
        original = sha256(source)
        destination = staging / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256(destination) != original:
            raise ValueError("candidate_copy_hash_mismatch: " + relative)
        record(target, role, {"kind": "derived", "path": relative}, original, "copy")
        return target

    copy_from_parent("dataset_manifest.json", PARENT_MANIFEST_PATH, "parent_manifest",
                     allow_unlisted=True)
    copy_from_derived("manifest.json", DERIVED_MANIFEST_PATH, "derived_manifest",
                      allow_unlisted=True)
    for name, role in (("identity.json", "derived_identity"),
                       ("config.json", "derived_config"),
                       ("eligibility.json", "derived_eligibility"),
                       ("geometry_checks.json", "derived_geometry")):
        copy_from_derived(name, "metadata/provenance/" + name, role)
    copy_from_derived("report.json", "reports/metrics/derived_report.json", "derived_report")
    copy_from_derived("motion_labels.npz", "dataset/labels/camera_motion.npz", "motion_labels")
    copy_from_derived("goal_labels.npz", "dataset/labels/navigation_goals.npz", "goal_labels")

    for relative in sorted(parent_files):
        if relative.startswith("logs/"):
            copy_from_parent(relative, "reports/logs/" + relative[len("logs/"):], "parent_log")
        if relative.startswith("outputs/"):
            copy_from_parent(relative, "metadata/evidence/" + relative, "parent_output")

    geometry = read_json(derived / "geometry_checks.json").get("samples") or {}
    trajectory_paths = {}
    trajectory_domains = {}
    for sample in samples:
        sample_id = require_identifier(sample.get("sample_id"), "sample_id")
        domains = (geometry.get(sample_id) or {}).get("domains") or []
        accepted = [domain for domain in domains if domain.get("status") == "accepted"
                    and domain.get("rows")]
        trajectory_domains[sample_id] = accepted
        for domain in accepted:
            coordinate_frame_id = require_identifier(domain.get("coordinate_frame_id"),
                                                     "coordinate_frame_id")
            rows = domain["rows"]
            arrays = {
                "c2w": np.asarray([row["c2w"] for row in rows], dtype=float).reshape(-1, 4, 4),
                "intrinsics": np.asarray([row["intrinsics"] for row in rows],
                                         dtype=float).reshape(-1, 4),
                "source_frame_index": np.asarray([row["source_frame_index"] for row in rows],
                                                 dtype=np.int64),
                "source_pts_seconds": np.asarray([row["source_pts_seconds"] for row in rows],
                                                 dtype=np.float64),
            }
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            target = f"dataset/trajectories/{sample_id}_{coordinate_frame_id}.npz"
            write_generated(target, buffer.getvalue(), "trajectory",
                            {"kind": "derived_geometry", "path": "geometry_checks.json",
                             "sample_id": sample_id,
                             "coordinate_frame_id": coordinate_frame_id})
            trajectory_paths[(sample_id, coordinate_frame_id)] = target

    raw_assets = {}
    segment_rows = []
    segment_contexts = {}
    sample_media = {}
    for sample in samples:
        sample_id = require_identifier(sample.get("sample_id"), "sample_id")
        register = (sample.get("register") or {}).get("artifact_dir")
        video_path = None
        if isinstance(register, str):
            parts = relative_parts(register)
            base = review.joinpath(*parts)
            candidates = sorted({base / "video.mp4", *base.glob("*/video.mp4")})
            candidates = [path for path in candidates
                          if path.is_file() and not path.is_symlink()
                          and path.relative_to(review).as_posix() in parent_files]
            if len(candidates) == 1:
                video_path = candidates[0]
        asset_id = None
        if video_path is None:
            missing.append({"kind": "raw_video", "sample_id": sample_id,
                            "reason": "register_video_missing"})
        else:
            content_sha = sha256(video_path)
            asset_id = "asset_" + content_sha
            target = f"dataset/raw/{asset_id}.mp4"
            if target not in raw_assets:
                copy_from_parent(video_path.relative_to(review).as_posix(), target, "raw_video")
                raw_assets[target] = content_sha
        sample_media[sample_id] = {"asset_id": asset_id}

        segments_meta = sample.get("segments") or {}
        contexts = []
        if segments_meta.get("execution") == "succeeded":
            artifact_dir = segments_meta.get("artifact_dir")
            relative_parts(artifact_dir)
            seen = set()
            for segment in segments_meta.get("segments") or []:
                segment_id = require_identifier(segment.get("segment_id"), "segment_id")
                if segment_id in seen:
                    raise ValueError("candidate_duplicate_segment_id: " + segment_id)
                seen.add(segment_id)
                media_name = require_child_name(segment.get("media"), "segment_media")
                mapping_name = require_child_name(segment.get("mapping"), "segment_mapping")
                media_relative = artifact_dir.rstrip("/") + "/" + media_name
                mapping_relative = artifact_dir.rstrip("/") + "/" + mapping_name
                clip = f"dataset/clips/{sample_id}_{segment_id}.mp4"
                mapping = f"dataset/mappings/{sample_id}_{segment_id}.jsonl"
                copy_from_parent(media_relative, clip, "clip")
                copy_from_parent(mapping_relative, mapping, "frame_mapping")
                window_id = segment.get("analysis_window_id")
                domain, trajectory = segment_domain(
                    trajectory_domains.get(sample_id) or [], window_id, trajectory_paths,
                    sample_id)
                domain_id = domain.get("coordinate_frame_id") if domain else None
                if trajectory is None:
                    missing.append({"kind": "trajectory", "sample_id": sample_id,
                                    "segment_id": segment_id,
                                    "reason": "coordinate_frame_missing"})
                caption_relative = f"outputs/{segment_id}/caption.json"
                caption_target = None
                if caption_relative in parent_files:
                    caption_record = read_json(review / caption_relative)
                    if isinstance(caption_record.get("caption"), str) and caption_record["caption"].strip():
                        caption_target = f"dataset/annotations/captions/{sample_id}_{segment_id}.json"
                        copy_from_parent(caption_relative, caption_target, "caption")
                    else:
                        missing.append({"kind": "caption", "sample_id": sample_id,
                                        "segment_id": segment_id, "reason": "caption_missing"})
                else:
                    missing.append({"kind": "caption", "sample_id": sample_id,
                                    "segment_id": segment_id, "reason": "caption_missing"})
                context = {
                    "sample_id": sample_id, "segment_id": segment_id,
                    "analysis_window_id": window_id,
                    "start_frame": int(segment["start_frame"]),
                    "end_frame_exclusive": int(segment["end_frame_exclusive"]),
                    "coordinate_frame_id": domain_id, "video": clip, "mapping": mapping,
                    "trajectory": trajectory, "caption": caption_target,
                }
                contexts.append(context)
                segment_rows.append({
                    "schema_version": "candidate-segment-v1", "sample_id": sample_id,
                    "asset_id": asset_id, "segment_id": segment_id,
                    "analysis_window_id": window_id,
                    "coordinate_frame_id": domain_id,
                    "coordinate_frame": coordinate_frame_domain(domain) if domain else None,
                    "source_frame_range": [context["start_frame"],
                                           context["end_frame_exclusive"]],
                    "video": clip, "mapping": mapping, "trajectory": trajectory,
                    "caption": caption_target,
                })
        else:
            missing.append({"kind": "segments", "sample_id": sample_id,
                            "reason": "segments_unavailable"})
        segment_contexts[sample_id] = contexts

    for sample_id in list(sample_media):
        artifact_dir = (next((sample for sample in samples
                              if sample.get("sample_id") == sample_id), {})
                        .get("qwen") or {}).get("artifact_dir")
        if isinstance(artifact_dir, str):
            prefix = artifact_dir.rstrip("/") + "/"
            for relative in sorted(parent_files):
                if relative.startswith(prefix):
                    remainder = relative[len(prefix):]
                    copy_from_parent(relative, f"metadata/evidence/{sample_id}/qwen/{remainder}",
                                     "qwen_evidence")

    tasks = [json.loads(line) for line in
             (derived / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    task_samples = {}
    instructions = {}
    for task in tasks:
        sample_id = require_identifier(task.get("sample_id"), "sample_id")
        task_id = require_identifier(task.get("task_id"), "task_id")
        task_samples[task_id] = sample_id
        instruction = task.get("instruction") or {}
        if not isinstance(instruction, dict) or not instruction.get("instruction"):
            missing.append({"kind": "instruction", "sample_id": sample_id,
                            "task_id": task_id, "reason": "instruction_missing"})
            continue
        receipt_relative = f"annotations/{task_id}/result.json"
        target = f"dataset/annotations/instructions/{sample_id}_{task_id}.json"
        if receipt_relative in derived_files:
            copy_from_derived(receipt_relative, target, "instruction")
        else:
            write_json(target, instruction, "instruction",
                       {"kind": "derived", "path": "tasks.jsonl", "task_id": task_id})
        instructions[task_id] = target

    model_output_samples = set()
    for relative in sorted(derived_files):
        if relative.startswith("annotations/"):
            parts = relative.split("/")
            if len(parts) < 3:
                continue
            task_id = require_identifier(parts[1], "task_id")
            remainder = "/".join(parts[2:])
            copy_from_derived(relative,
                              f"metadata/model_outputs/{task_id}/{remainder}", "model_output")
            if task_id in task_samples:
                model_output_samples.add(task_samples[task_id])
    for sample in samples:
        sample_id = require_identifier(sample.get("sample_id"), "sample_id")
        if sample_id not in model_output_samples:
            missing.append({"kind": "model_outputs", "sample_id": sample_id,
                            "reason": "model_outputs_missing"})

    sample_by_id = {}
    for sample in samples:
        sample_id = require_identifier(sample.get("sample_id"), "sample_id")
        sample_by_id[sample_id] = sample
    with np.load(derived / "motion_labels.npz", allow_pickle=False) as data:
        motion_by_window = {}
        for index, window_id in enumerate(np.asarray(data["window_id"]).tolist()):
            motion_by_window.setdefault(str(window_id), []).append(index)
    with np.load(derived / "goal_labels.npz", allow_pickle=False) as data:
        goal_rows = {}
        for index, task_id in enumerate(np.asarray(data["task_id"]).tolist()):
            if bool(data["valid"][index]):
                anchor = int(data["anchor_frame_index"][index])
                goal_rows.setdefault((str(task_id), anchor), []).append(index)

    windows = [json.loads(line) for line in
               (derived / "windows.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    wam_rows = []
    for window in windows:
        sample_id = require_identifier(window.get("sample_id"), "sample_id")
        window_id = require_identifier(window.get("window_id"), "window_id")
        coordinate_frame_id = require_identifier(window.get("coordinate_frame_id"),
                                                 "coordinate_frame_id")
        history_frames = list(window.get("history_frame_indices") or [])
        future_frames = list(window.get("future_frame_indices") or [])
        mapped = map_source_frames(review, sample_by_id[sample_id],
                                   history_frames + future_frames)
        if mapped is None:
            skipped_items.append({"kind": "wam_window", "window_id": window_id,
                                  "sample_id": sample_id,
                                  "reason": "frame_mapping_failed"})
            continue
        segment_id = require_identifier(mapped["segment"]["segment_id"], "segment_id")
        context = next((item for item in segment_contexts.get(sample_id) or []
                        if item["segment_id"] == segment_id), None)
        label_rows = motion_by_window.get(window_id, [])
        if context is None:
            skipped_items.append({"kind": "wam_window", "window_id": window_id,
                                  "sample_id": sample_id,
                                  "reason": "frame_mapping_failed"})
            continue
        if not label_rows:
            skipped_items.append({"kind": "wam_window", "window_id": window_id,
                                  "sample_id": sample_id, "reason": "labels_missing"})
            continue
        wam_rows.append({
            "schema_version": "candidate-wam-window-v1", "profile": WAM_PROFILE,
            "window_id": window_id, "sample_id": sample_id,
            "coordinate_frame_id": coordinate_frame_id,
            "split": window.get("split"), "scale_status": window.get("scale_status"),
            "scale_domain_id": window.get("scale_domain_id"),
            "source_frame_range": mapped["source_frame_range"],
            "history_frame_indices": history_frames,
            "future_frame_indices": future_frames,
            "history": mapped["rows"][:len(history_frames)],
            "future": mapped["rows"][len(history_frames):],
            "anchor_frame_index": window.get("anchor_frame_index"),
            "endpoint_frame_index": window.get("endpoint_frame_index"),
            "segment_id": segment_id,
            "video": context["video"], "mapping": context["mapping"],
            "trajectory": context["trajectory"],
            "labels": {"file": "dataset/labels/camera_motion.npz",
                       "row_indices": label_rows},
            "text": window.get("text"),
        })

    vla_rows = []
    for task in tasks:
        sample_id = require_identifier(task.get("sample_id"), "sample_id")
        task_id = require_identifier(task.get("task_id"), "task_id")
        observations = []
        for goal in task.get("goals") or []:
            if goal.get("valid") is not True:
                continue
            anchor = goal.get("anchor_frame_index")
            history = list(goal.get("training_input_frame_indices") or [])
            if not history or history[-1] != anchor:
                skipped_items.append({"kind": "vla_observation", "task_id": task_id,
                                      "anchor_frame_index": anchor,
                                      "reason": "navigation_goal_history_mismatch"})
                continue
            mapped = map_source_frames(review, sample_by_id[sample_id], history)
            if mapped is None:
                skipped_items.append({"kind": "vla_observation", "task_id": task_id,
                                      "anchor_frame_index": anchor,
                                      "reason": "frame_mapping_failed"})
                continue
            segment_id = require_identifier(mapped["segment"]["segment_id"], "segment_id")
            context = next((item for item in segment_contexts.get(sample_id) or []
                            if item["segment_id"] == segment_id), None)
            if context is None:
                skipped_items.append({"kind": "vla_observation", "task_id": task_id,
                                      "anchor_frame_index": anchor,
                                      "reason": "frame_mapping_failed"})
                continue
            observations.append({
                "anchor_frame_index": anchor, "segment_id": segment_id,
                "video": context["video"],
                "source_frame_range": mapped["source_frame_range"],
                "history": mapped["rows"], "goal": goal,
                "goal_labels": {"file": "dataset/labels/navigation_goals.npz",
                                "row_indices": goal_rows.get((task_id, anchor), [])},
            })
        if not observations:
            skipped_items.append({"kind": "vla_task", "task_id": task_id,
                                  "reason": "no_mappable_observation"})
            continue
        vla_rows.append({
            "schema_version": "candidate-vla-task-v1", "task_id": task_id,
            "sample_id": sample_id,
            "coordinate_frame_id": task.get("coordinate_frame_id"),
            "task_start_frame": task.get("task_start_frame"),
            "task_end_frame": task.get("task_end_frame"),
            "goal_origin": task.get("goal_origin"),
            "instruction": instructions.get(task_id),
            "goal": observations[0]["goal"],
            "goals": [observation["goal"] for observation in observations],
            "observations": observations,
        })

    atomic_bytes(staging / INDEX_PATHS["segments"],
                 b"".join(canonical(row) + b"\n" for row in segment_rows))
    record(INDEX_PATHS["segments"], "index", {"kind": "generated", "name": "segments"},
           None, "generated")
    atomic_bytes(staging / INDEX_PATHS["wam_windows"],
                 b"".join(canonical(row) + b"\n" for row in wam_rows))
    record(INDEX_PATHS["wam_windows"], "index", {"kind": "generated", "name": "wam_windows"},
           None, "generated")
    atomic_bytes(staging / INDEX_PATHS["vla_tasks"],
                 b"".join(canonical(row) + b"\n" for row in vla_rows))
    record(INDEX_PATHS["vla_tasks"], "index", {"kind": "generated", "name": "vla_tasks"},
           None, "generated")

    with np.load(derived / "motion_labels.npz", allow_pickle=False) as data:
        motion_count = int(len(data["window_id"]))
    with np.load(derived / "goal_labels.npz", allow_pickle=False) as data:
        goal_count = int(len(data["task_id"]))
    counts = {
        "samples": len(samples), "assets": len(raw_assets), "segments": len(segment_rows),
        "clips": len({row["video"] for row in segment_rows}),
        "mappings": len({row["mapping"] for row in segment_rows}),
        "trajectories": len(trajectory_paths),
        "wam_windows": len(wam_rows), "wam_window_candidates": len(windows),
        "vla_tasks": len(vla_rows), "vla_task_candidates": len(tasks),
        "motion_labels": motion_count, "navigation_goals": goal_count,
        "captions": sum(1 for row in segment_rows if row["caption"]),
        "instructions": len(instructions),
    }
    profiles = profile_status(derived)
    parent_version = parent_manifest.get("dataset_version")
    if not isinstance(parent_version, str) or not parent_version:
        raise ValueError("candidate_parent_version_missing")

    readme = "\n".join([
        "# 候选数据包",
        "",
        f"- bundle_id: {bundle_id}",
        f"- schema_version: {CANDIDATE_SCHEMA_VERSION}",
        "- bundle_kind: candidate",
        "- training_release_created: false",
        "- training_eligible: false",
        f"- parent: {parent_version} ({parent_sha})",
        f"- derived: {identity['derivation_id']} ({derived_sha})",
        f"- samples: {counts['samples']}, segments: {counts['segments']}, "
        f"wam_windows: {counts['wam_windows']}, vla_tasks: {counts['vla_tasks']}",
        "",
        "本包是候选数据包，只用于检查/预览，不是正式训练发布。",
        "人工审核记录、训练准入规则和正式训练 loader 均未改变。",
        "所有读取路径均为包内相对路径；缺失项见 reports/summary.json。",
    ]) + "\n"
    write_generated("README.md", readme.encode("utf-8"), "readme",
                    {"kind": "generated", "name": "readme"})

    status = {
        "schema_version": CANDIDATE_SCHEMA_VERSION, "bundle_kind": "candidate",
        "complete": True, "training_release_created": False, "training_eligible": False,
        "parent": {"dataset_version": parent_version, "manifest_sha256": parent_sha},
        "derived": {"derivation_id": identity["derivation_id"],
                    "manifest_sha256": derived_sha, "profiles": profiles},
        "counts": counts, "missing": missing,
    }
    write_json(STATUS_PATH, status, "status", {"kind": "generated", "name": "status"})
    summary = {
        "schema_version": "candidate-bundle-summary-v1", "bundle_id": bundle_id,
        "counts": counts, "profiles": sorted(profiles), "missing": missing,
        "skipped_items": skipped_items, "training_release_created": False,
        "training_eligible": False,
    }
    write_json("reports/summary.json", summary, "report",
               {"kind": "generated", "name": "summary"})

    mapping_payload = {"schema_version": "candidate-path-mapping-v1",
                       "bundle_id": bundle_id,
                       "files": sorted(mapping_rows, key=lambda row: row["path"])}
    atomic_json(staging / PATH_MAPPING_PATH, mapping_payload)

    files = inventory(staging)
    manifest = {
        "schema_version": CANDIDATE_SCHEMA_VERSION, "bundle_id": bundle_id,
        "bundle_kind": "candidate", "complete": True,
        "training_release_created": False, "training_eligible": False,
        "parent": {"dataset_version": parent_version, "manifest_sha256": parent_sha},
        "derived": {"derivation_id": identity["derivation_id"],
                    "base_derivation_id": identity.get("base_derivation_id"),
                    "manifest_sha256": derived_sha,
                    "annotation": identity.get("annotation")},
        "exporter": exporter, "profiles": sorted(profiles), "counts": counts,
        "indexes": dict(INDEX_PATHS), "missing": missing, "files": files,
    }
    atomic_json(staging / MANIFEST_PATH, manifest)
    return manifest


def segment_domain(domains, window_id, trajectory_paths, sample_id):
    matching = [domain for domain in domains if domain.get("window_id") == window_id]
    if not matching and len(domains) == 1 and domains[0].get("window_id") is None:
        matching = domains
    if len(matching) != 1:
        return None, None
    domain = matching[0]
    coordinate_frame_id = domain["coordinate_frame_id"]
    return domain, trajectory_paths.get((sample_id, coordinate_frame_id))


def coordinate_frame_domain(domain):
    intrinsics = domain.get("intrinsics") or {}
    return {
        "coordinate_frame_id": domain.get("coordinate_frame_id"),
        "window_id": domain.get("window_id"),
        "origin": domain.get("origin"),
        "backend": domain.get("backend"),
        "camera_axes": domain.get("camera_axes"),
        "pose_format": domain.get("pose_format"),
        "intrinsics_units": intrinsics.get("units"),
        "image_size": intrinsics.get("image_size"),
        "scale_status": domain.get("scale_status"),
        "scale_domain_id": domain.get("scale_domain_id"),
        "metric_ground_truth": domain.get("metric_ground_truth"),
        "frame_range": domain.get("frame_range"),
        "valid_ranges": domain.get("valid_ranges"),
        "missing": domain.get("missing"),
    }


def profile_status(derived):
    eligibility = read_json(derived / "eligibility.json")
    profiles = {}
    for sample in eligibility.get("samples") or []:
        for name, value in (sample.get("profiles") or {}).items():
            entry = profiles.setdefault(name, {"candidate": 0, "eligible": 0, "reasons": []})
            entry["candidate"] += int(bool(value.get("candidate")))
            entry["eligible"] += int(bool(value.get("eligible")))
            entry["reasons"] = sorted(set(entry["reasons"]) | set(value.get("reasons") or []))
    return profiles

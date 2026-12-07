"""三维导航目标与回顾性导航指令。

目标点使用任务终点的相机中心，在同一轨迹域内按 `inv(T_anchor) @ T_goal` 变换到
锚点相机坐标；跨域终点拒绝，固定 WAM 窗口尾帧不当作最终任务目标。原生尺度只
生成原生候选；米制目标需要同域、已核验的尺度证据，机体目标还需要已核验且单位
一致的相机到机体外参。缺少证据时记录缺项，不用单位阵或米制标签替代。

指令优先采用已核验的原始导航指令；没有时由共享 VLM 基于任务范围离线证据生成
回顾性候选，保存请求、响应和模型身份。生成或未审核的指令只作候选，不获得训练
准入；场景 Caption 不能直接充当导航指令。
"""
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np

from video2data.common.inference import SharedModelClient
from video2data.common.io.video import sample_indices
from video2data.common.storage.local import atomic_json, digest, read_json

SCHEMA_VERSION = "navigation-goal-v1"
INSTRUCTION_SCHEMA_VERSION = "navigation-instruction-v1"
PROMPT_VERSION = "retrospective-navigation-instruction-v2"
PROMPT = (
    "你在阅读一段第一视角视频在任务范围内的抽帧证据。请写出一条只描述可见终点关系的"
    "中文导航指令候选，供离线复核使用。不要编造未观察到的成功、无碰撞或可达性；"
    "有明确可见终点时 status=generated；终点不清晰时 status=no_visible_goal，证据不足时"
    "status=insufficient_evidence，后两种情况必须返回 instruction=null。"
    "evidence_frames 只能引用给出的原视频帧号。只返回 JSON：instruction,status,evidence_frames。"
)
INSTRUCTION_SCHEMA = {
    "type": "object",
    "properties": {
        "instruction": {"type": ["string", "null"], "minLength": 5, "maxLength": 500},
        "status": {"type": ["string", "null"],
                   "enum": ["generated", "insufficient_evidence", "no_visible_goal", None]},
        "evidence_frames": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["instruction", "evidence_frames"],
    "additionalProperties": False,
}


def _matrix(value):
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return matrix if matrix.shape == (4, 4) else None


def _choose_goal(domain, rows, task, geometry):
    if task.get("goal_frame_index") is not None:
        frame = int(task["goal_frame_index"])
        row = rows.get(frame)
        if row is not None:
            return row, None, task.get("goal_origin") or "explicit"
        elsewhere = any(row["source_frame_index"] == frame
                        for other in geometry.get("domains", []) for row in other.get("rows", []))
        return None, ("cross_domain_goal" if elsewhere else "goal_pose_missing"), None
    start = int(task.get("task_start_frame", 0))
    frame_range = domain.get("frame_range") or [0, 0]
    end = int(task.get("task_end_frame", frame_range[1] + 1))
    candidates = [row for frame, row in rows.items() if start <= frame < end]
    if not candidates:
        return None, "no_valid_goal", None
    return max(candidates, key=lambda row: row["source_frame_index"]), None, "hindsight_terminal"


def _invalid(task, anchor, goal_row, reason):
    record = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task.get("task_id"),
        "sample_id": task.get("sample_id"),
        "anchor_frame_index": anchor,
        "goal_frame_index": goal_row["source_frame_index"] if goal_row else None,
        "goal_origin": task.get("goal_origin"),
        "coordinate_frame_id": task.get("coordinate_frame_id"),
        "valid": False,
        "reason": reason,
        "task_success": "unknown",
        "reachability": "unknown",
        "strict_eligible": False,
        "training_input_frame_indices": list(task.get("history_frame_indices") or []),
    }
    record["content_digest"] = digest({key: record[key] for key in (
        "task_id", "sample_id", "anchor_frame_index", "goal_frame_index", "goal_origin",
        "coordinate_frame_id", "valid", "reason")})
    return record


def build_navigation_goals(geometry, tasks, anchor_frames, policy):
    settings = policy or {}
    domains = {domain["coordinate_frame_id"]: domain
               for domain in (geometry or {}).get("domains", [])
               if domain.get("status") == "accepted"}
    goals = []
    for task in tasks:
        domain = domains.get(task.get("coordinate_frame_id"))
        if domain is None:
            goals.extend(_invalid(task, anchor, None, "domain_missing") for anchor in anchor_frames)
            continue
        rows = {row["source_frame_index"]: row for row in domain.get("rows", [])}
        goal_row, goal_reason, goal_origin = _choose_goal(domain, rows, task, geometry)
        if goal_row is None:
            goals.extend(_invalid(task, anchor, None, goal_reason) for anchor in anchor_frames)
            continue
        start = int(task.get("task_start_frame", domain.get("frame_range", [0, 0])[0]))
        end = int(task.get("task_end_frame", domain.get("frame_range", [0, 0])[1] + 1))
        for anchor in anchor_frames:
            anchor_row = rows.get(anchor)
            if anchor_row is None:
                goals.append(_invalid(task, anchor, goal_row, "anchor_pose_missing"))
                continue
            if not start <= anchor < end:
                goals.append(_invalid(task, anchor, goal_row, "anchor_outside_task"))
                continue
            goals.append(_goal(task, domain, anchor_row, goal_row, goal_origin, settings))
    return goals


def _goal(task, domain, anchor_row, goal_row, goal_origin, policy):
    relative = np.linalg.inv(np.asarray(anchor_row["c2w"], dtype=float)) @ np.asarray(goal_row["c2w"], dtype=float)
    goal_camera = relative[:3, 3]
    missing = []
    units, metric_ready, goal_meters = "source_native_units", False, None
    scale = policy.get("scale") or {}
    if scale.get("verified") is True:
        if scale.get("unit") != "m":
            missing.append("scale_unit_not_metric")
        elif scale.get("scale_domain_id") is None:
            missing.append("scale_domain_missing")
        elif scale.get("scale_domain_id") != domain.get("scale_domain_id"):
            missing.append("scale_domain_mismatch")
        else:
            factor = scale.get("factor")
            if (isinstance(factor, (int, float)) and not isinstance(factor, bool)
                    and math.isfinite(factor) and factor > 0):
                goal_meters = (goal_camera * float(factor)).tolist()
                units, metric_ready = "m", True
            else:
                missing.append("invalid_scale_factor")
    else:
        missing.append("metric_scale_unverified")
    goal_body, body_metric_ready = None, False
    extrinsics = policy.get("body_extrinsics") or {}
    transform = _matrix(extrinsics.get("T_body_camera"))
    if transform is None:
        missing.append("body_extrinsics_missing")
    elif not np.isfinite(transform).all():
        missing.append("body_extrinsics_invalid")
    elif extrinsics.get("verified") is not True:
        missing.append("body_extrinsics_unverified")
    elif extrinsics.get("units") != "m":
        missing.append("extrinsics_units_inconsistent")
    elif not metric_ready:
        missing.append("body_extrinsics_requires_metric_scale")
    else:
        goal_body = (transform[:3, :3] @ np.asarray(goal_meters) + transform[:3, 3]).tolist()
        body_metric_ready = True
    record = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task.get("task_id"),
        "sample_id": task.get("sample_id"),
        "anchor_frame_index": anchor_row["source_frame_index"],
        "goal_frame_index": goal_row["source_frame_index"],
        "goal_pts_seconds": goal_row["source_pts_seconds"],
        "goal_origin": goal_origin,
        "target_entity": "camera_center",
        "coordinate_frame_id": domain["coordinate_frame_id"],
        "scale_status": domain.get("scale_status", "unknown"),
        "scale_domain_id": domain.get("scale_domain_id"),
        "units": units,
        "metric_ready": metric_ready,
        "goal_camera": goal_camera.tolist(),
        "goal_meters": goal_meters,
        "goal_body": goal_body,
        "body_metric_ready": body_metric_ready,
        "valid": True,
        "reason": None,
        "task_success": "unknown",
        "reachability": "unknown",
        "strict_eligible": False,
        "missing": missing,
        "training_input_frame_indices": list(task.get("history_frame_indices") or []),
    }
    record["content_digest"] = digest({key: record[key] for key in (
        "task_id", "sample_id", "anchor_frame_index", "goal_frame_index", "goal_origin",
        "coordinate_frame_id", "units", "goal_camera", "goal_meters", "goal_body", "missing")})
    return record


def _evidence_indices(pts, start, end, model):
    if not isinstance(pts, list) or not (0 <= start < end <= len(pts)):
        raise ValueError("invalid_task_frame_range")
    samples = pts[start:end]
    if len(samples) < 2:
        return [start]
    rate = model.get("sample_fps", 1)
    limit = model.get("max_frames", 8)
    if (not isinstance(limit, int) or not 2 <= limit <= 24
            or not isinstance(rate, (int, float)) or not 0 < rate <= 8):
        raise ValueError("invalid_evidence_sampling")
    return [start + offset for offset in sample_indices(samples, rate=rate, limit=limit)]


def _extract_frames(video_path, indices, folder):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("video_unavailable")
    frames = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("annotation_frame_decode_failed")
            path = folder / f"frame_{index:06d}.jpg"
            cv2.imwrite(str(path), frame)
            frames.append(path)
    finally:
        capture.release()
    return frames


def _payload(model, evidence, frames):
    from video2data.tasks.annotation.vlm_caption.vlm_client import img_to_data_url
    content = [{"type": "text", "text": json.dumps(
        {"task": "retrospective_navigation_instruction", "evidence": evidence}, ensure_ascii=False)}]
    for frame, item in zip(frames, evidence):
        content.append({"type": "text", "text": f"原视频帧号 {item['source_frame_index']}，PTS {item['pts']} 秒。"})
        content.append({"type": "image_url", "image_url": {
            "url": img_to_data_url(frame, model.get("max_image_side", 512), 90)}})
    payload = {
        "model": model["model"],
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": model.get("max_output_tokens", 512),
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "navigation_instruction", "strict": True,
                                            "schema": INSTRUCTION_SCHEMA}},
    }
    if model.get("supports_chat_template_kwargs"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _parse_response(text, shown):
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = "\n".join(stripped.splitlines()[1:-1])
    value = json.loads(stripped)
    if not isinstance(value, dict):
        raise ValueError("instruction_schema_invalid")
    frames = value.get("evidence_frames")
    if not isinstance(frames, list) or any(type(index) is not int or index not in shown for index in frames):
        raise ValueError("instruction_schema_invalid")
    instruction = value.get("instruction")
    if instruction is not None and value.get("status") in {"insufficient_evidence", "no_visible_goal"}:
        raise ValueError("instruction_status_conflict")
    if instruction is None:
        if value.get("status") in {"insufficient_evidence", "no_visible_goal"}:
            return {"instruction": None, "evidence_frames": frames, "status": value["status"]}
        raise ValueError("instruction_schema_invalid")
    if not isinstance(instruction, str) or not 5 <= len(instruction.strip()) <= 500:
        raise ValueError("instruction_schema_invalid")
    if value.get("status") not in {None, "generated"}:
        raise ValueError("instruction_schema_invalid")
    if not frames:
        raise ValueError("instruction_evidence_required")
    return {"instruction": instruction.strip(), "evidence_frames": frames, "status": "generated"}


def _record(task, task_hash, **fields):
    record = {
        "schema_version": INSTRUCTION_SCHEMA_VERSION,
        "task_id": task.get("task_id"),
        "sample_id": task.get("sample_id"),
        "execution": "succeeded",
        "instruction": None,
        "instruction_origin": None,
        "instruction_status": "unavailable",
        "review_status": "pending",
        "admitted": False,
        "evidence_frames": [],
        "evidence_pts_seconds": [],
        "evidence_scope": "offline_task_range",
        "training_input_frame_indices": list(task.get("history_frame_indices") or []),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": digest(PROMPT),
        "model": None,
        "task_sha256": task_hash,
        "receipts": [],
        "reason": None,
        "seconds": None,
    }
    record.update(fields)
    record["content_digest"] = digest({key: record[key] for key in (
        "task_id", "sample_id", "instruction", "instruction_origin", "instruction_status",
        "review_status", "admitted", "evidence_frames", "task_sha256")})
    return record


def annotate_navigation_tasks(tasks, media, model, output_dir):
    output_dir = Path(output_dir)
    results = []
    for task in tasks:
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("invalid_task_id")
        task_hash = digest(task)
        folder = output_dir / task_id
        result_path = folder / "result.json"
        if result_path.is_file():
            saved = read_json(result_path)
            if saved.get("task_sha256") != task_hash:
                raise ValueError("annotation_receipt_does_not_match_task")
            if saved.get("execution") == "succeeded":
                results.append(saved)
                continue
        folder.mkdir(parents=True, exist_ok=True)
        if task.get("instruction"):
            verified = task.get("instruction_verified") is True
            record = _record(task, task_hash, instruction=task["instruction"],
                             instruction_origin="original",
                             instruction_status="verified" if verified else "unverified",
                             review_status="verified" if verified else "pending",
                             admitted=verified,
                             model={key: model.get(key) for key in ("model", "revision")})
            atomic_json(result_path, record)
            results.append(record)
            continue
        started = time.monotonic()
        try:
            video_path, pts = media.get("video_path"), media.get("pts")
            if not video_path or not isinstance(pts, list):
                raise ValueError("video_or_pts_missing")
            indices = _evidence_indices(pts, int(task.get("task_start_frame")),
                                        int(task.get("task_end_frame")), model)
            frames = _extract_frames(video_path, indices, folder)
            evidence = [{"source_frame_index": index, "pts": pts[index]} for index in indices]
            payload = _payload(model, evidence, frames)
            atomic_json(folder / "request.json", {
                "prompt": PROMPT, "prompt_version": PROMPT_VERSION, "prompt_sha256": digest(PROMPT),
                "payload_sha256": digest(payload), "evidence": evidence,
                "model": {key: model.get(key) for key in ("model", "revision")},
                "task_sha256": task_hash})
            client = SharedModelClient(model)
            response = client.post(payload, {"task_id": task_id, "sample_id": task.get("sample_id"),
                                             "source_sha256": (media.get("source_reference") or {}).get("source_sha256")})
            atomic_json(folder / "response.json", response)
            parsed = _parse_response(response["choices"][0]["message"]["content"], set(indices))
            receipts = list(client.receipts)
            if parsed["instruction"] is None:
                record = _record(task, task_hash, instruction=None,
                                 instruction_origin=None, instruction_status=parsed["status"],
                                 evidence_frames=parsed["evidence_frames"],
                                 evidence_pts_seconds=[pts[index] for index in parsed["evidence_frames"]],
                                 model={key: model.get(key) for key in ("model", "revision")},
                                 receipts=receipts, reason=parsed["status"],
                                 seconds=time.monotonic() - started)
            else:
                record = _record(task, task_hash, instruction=parsed["instruction"],
                                 instruction_origin="hindsight_generated",
                                 instruction_status="generated_pending_review",
                                 evidence_frames=parsed["evidence_frames"],
                                 evidence_pts_seconds=[pts[index] for index in parsed["evidence_frames"]],
                                 model={key: model.get(key) for key in ("model", "revision")},
                                 receipts=receipts, seconds=time.monotonic() - started)
        except (ValueError, RuntimeError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            reason = (str(error) if isinstance(error, (ValueError, RuntimeError))
                      and re.fullmatch(r"[a-z0-9_]{1,96}", str(error)) else type(error).__name__)
            record = _record(task, task_hash, execution="failed", instruction_status="failed",
                             model={key: model.get(key) for key in ("model", "revision")},
                             reason=reason, seconds=time.monotonic() - started)
        atomic_json(result_path, record)
        results.append(record)
    return results

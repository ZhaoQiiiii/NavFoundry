"""候选数据包只读解码：按 clip PTS 映射取帧，不重新推理或校准。

读取结果始终标记 bundle_kind=candidate 与 training_eligible=false，仅供检查/
预览，不替代正式训练准入。读取前先独立验包，移动目录并隐藏上游后仍可工作。
"""
import json
from pathlib import Path

import cv2
import numpy as np

from video2data.common.io.video import probe
from video2data.common.storage.local import read_json
from video2data.tasks.conversion.dataset_export.candidate_bundle_contract import (
    CANDIDATE_SCHEMA_VERSION,
    MANIFEST_PATH,
    resolve_candidate_file,
)
from video2data.tasks.evaluation.manifest_validate.candidate_bundle import (
    verify_candidate_bundle,
)

PTS_TOLERANCE = 1e-3


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def index_rows(root, relative):
    path = resolve_candidate_file(root, relative)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def npz_rows(root, relative, indices):
    path = resolve_candidate_file(root, relative)
    with np.load(path, allow_pickle=False) as data:
        if not data.files:
            raise ValueError("candidate_npz_empty")
        length = len(data[data.files[0]])
        rows = []
        for index in indices:
            if type(index) is not int or not 0 <= index < length:
                raise ValueError("candidate_row_out_of_range")
            rows.append({key: plain(data[key][index]) for key in data.files})
    return rows


def verified_manifest(bundle_root):
    verification = verify_candidate_bundle(bundle_root)
    if not verification["passed"]:
        raise ValueError("candidate_bundle_verification_failed: "
                         + "; ".join(verification["errors"][:3]))
    return read_json(Path(bundle_root) / MANIFEST_PATH)


def decode_rows(root, video_relative, rows, probed=None):
    video = resolve_candidate_file(root, video_relative)
    if probed is None:
        _, probed = probe(video)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError("candidate_video_unavailable")
    frames = []
    try:
        for row in rows:
            local = row["local_frame_index"]
            if type(local) is not int or not 0 <= local < len(probed):
                raise ValueError("candidate_frame_out_of_range")
            if abs(probed[local] - row["clip_pts_seconds"]) > PTS_TOLERANCE:
                raise ValueError("candidate_clip_pts_mismatch")
            capture.set(cv2.CAP_PROP_POS_FRAMES, local)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("candidate_frame_decode_failed")
            frames.append(frame)
    finally:
        capture.release()
    return frames


def candidate_header(manifest):
    return {"bundle_kind": "candidate", "training_eligible": False,
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "bundle_id": manifest["bundle_id"]}


def load_candidate_window(bundle_root, window_id):
    root = Path(bundle_root)
    manifest = verified_manifest(root)
    rows = index_rows(root, manifest["indexes"]["wam_windows"])
    record = next((row for row in rows if row["window_id"] == window_id), None)
    if record is None:
        raise ValueError("candidate_window_not_found")
    history = decode_rows(root, record["video"], record["history"])
    future = decode_rows(root, record["video"], record["future"])
    labels = npz_rows(root, record["labels"]["file"], record["labels"]["row_indices"])
    return {**candidate_header(manifest), "window_id": window_id, "window": record,
            "history_frames": history, "future_frames": future,
            "labels": labels, "split": record.get("split")}


def load_candidate_task(bundle_root, task_id):
    root = Path(bundle_root)
    manifest = verified_manifest(root)
    rows = index_rows(root, manifest["indexes"]["vla_tasks"])
    record = next((row for row in rows if row["task_id"] == task_id), None)
    if record is None:
        raise ValueError("candidate_task_not_found")
    probed = {}
    observations = []
    for observation in record["observations"]:
        video = observation["video"]
        if video not in probed:
            _, probed[video] = probe(resolve_candidate_file(root, video))
        frames = decode_rows(root, video, observation["history"], probed[video])
        observations.append({
            "anchor_frame_index": observation["anchor_frame_index"],
            "history_frame_indices": [item["source_frame_index"]
                                      for item in observation["history"]],
            "history_frames": frames, "video": video,
            "goal": observation["goal"],
            "goals": npz_rows(root, observation["goal_labels"]["file"],
                              observation["goal_labels"]["row_indices"]),
        })
    instruction = (read_json(resolve_candidate_file(root, record["instruction"]))
                   if record.get("instruction") else None)
    return {**candidate_header(manifest), "task_id": task_id,
            "instruction": instruction, "goal": record.get("goal"),
            "observations": observations}

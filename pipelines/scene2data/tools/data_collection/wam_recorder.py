"""Raw WAM recording writer.

Pure Python: no ROS or numpy imports.  ``DataSaver`` feeds frame and event
rows; the exporter in ``tools/wam_dataset`` only consumes recordings whose
``recording.json`` is closed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = "zerofoundry/wam-recording-v1"
RECORDING_FILE = "recording.json"
FRAMES_FILE = "frames.jsonl"
EVENTS_FILE = "events.jsonl"


class RecordingError(RuntimeError):
    """Raised when a recording cannot be created or written."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _vector(value: Any, length: int, name: str) -> list:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise RecordingError("%s must be a %d-vector" % (name, length))
    parsed = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RecordingError("%s must contain numbers" % name)
        number = float(item)
        if not math.isfinite(number):
            raise RecordingError("%s must be finite" % name)
        parsed.append(number)
    return parsed


def _orientation_wxyz(value: Any, order: str) -> list:
    quat = _vector(value, 4, "orientation")
    if order == "xyzw":
        quat = [quat[3], quat[0], quat[1], quat[2]]
    elif order != "wxyz":
        raise RecordingError("orientation_order must be xyzw or wxyz")
    norm = math.sqrt(sum(item * item for item in quat))
    if norm <= 0.0:
        raise RecordingError("orientation must be non-zero")
    quat = [item / norm for item in quat]
    if quat[0] < 0:
        quat = [-item for item in quat]
    return quat


class WamRecorder:
    """Append-only raw recording for one collected sample directory."""

    def __init__(self, directory: Path, metadata: Dict[str, Any]):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (self.directory / RECORDING_FILE).exists():
            raise RecordingError(
                "recording_already_exists: %s" % (self.directory / RECORDING_FILE))
        if not isinstance(metadata, dict):
            raise RecordingError("metadata must be a dict")

        self.metadata = copy.deepcopy(metadata)
        self.recording_id = "rec_%s_%s" % (
            time.strftime("%Y%m%dT%H%M%S", time.gmtime()),
            uuid.uuid4().hex[:8],
        )
        self.created_at_ns = time.time_ns()
        self.closed = False
        self._lock = threading.RLock()
        self._frame_count = 0
        self._event_count = 0
        self._plan_ids = []
        self._plan_set = set()
        self._heartbeat_count = 0
        self._raw_goal_ids = []
        self._adjusted_goal_ids = []
        self._effective_goal_id = None

        self._frames_handle = open(
            self.directory / FRAMES_FILE, "a", encoding="utf-8")
        self._events_handle = open(
            self.directory / EVENTS_FILE, "a", encoding="utf-8")
        self._recording = {
            "schema": SCHEMA,
            "recording_id": self.recording_id,
            "created_at_ns": self.created_at_ns,
            "closed": False,
            "closed_at_ns": None,
            "status": None,
            "metadata": self.metadata,
            "clock": {"unit": "ns", "source": "ros"},
            "paths": {"frames": FRAMES_FILE, "events": EVENTS_FILE},
        }
        self._write_recording()

    def _write_recording(self) -> None:
        path = self.directory / RECORDING_FILE
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(
            json.dumps(self._recording, ensure_ascii=False,
                       indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temp, path)

    def _append(self, handle, row: Dict[str, Any]) -> None:
        handle.write(json.dumps(
            row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()

    def _resolve_relative(self, relative: Any, label: str) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise RecordingError("%s must be a relative path" % label)
        path = Path(relative)
        if path.is_absolute():
            raise RecordingError("%s must be relative: %s" % (label, relative))
        root = self.directory.resolve()
        full = (root / path).resolve()
        if full != root and root not in full.parents:
            raise RecordingError("%s escapes recording directory: %s"
                                 % (label, relative))
        return full

    def _write_dropped(self, frame_id: int, reason: str,
                       details: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "event": "frame_dropped",
            "stamp_ns": time.time_ns(),
            "details": {
                "frame_id": frame_id,
                "reason": reason,
            },
        }
        if details:
            payload["details"].update(details)
        self._write_event(payload)

    def write_frame(self, row: Dict[str, Any]) -> bool:
        """Append one successful frame.  Missing/invalid images produce an event."""
        with self._lock:
            if self.closed:
                raise RecordingError("recording is closed")
            if not isinstance(row, dict):
                raise RecordingError("frame row must be a dict")
            row = copy.deepcopy(row)
            frame_id = row.get("frame_id")
            if not _is_int(frame_id) or frame_id < 0:
                raise RecordingError("frame_id must be a non-negative int")
            valid = row.get("valid", True)
            if not isinstance(valid, bool):
                raise RecordingError("valid must be a bool")

            for key in ("rgb", "depth"):
                relative = row.get(key)
                if relative is None:
                    continue
                try:
                    path = self._resolve_relative(relative, key)
                except RecordingError as exc:
                    self._write_dropped(
                        frame_id, "invalid_path", {"path": relative,
                                                   "error": str(exc)})
                    return False
                if not path.is_file():
                    self._write_dropped(
                        frame_id, "missing_file", {"path": relative})
                    return False
            if not valid:
                self._write_dropped(
                    frame_id, row.get("reason", "invalid_frame"))
                return False

            state_stamp = row.get("state_stamp_ns")
            if not _is_int(state_stamp) or state_stamp < 0:
                raise RecordingError("state_stamp_ns must be a non-negative int")
            for key in ("rgb_stamp_ns", "depth_stamp_ns",
                        "render_pose_stamp_ns", "sync_error_ns"):
                value = row.get(key)
                if value is not None and (not _is_int(value) or value < 0):
                    raise RecordingError("%s must be a non-negative int" % key)

            row["position"] = _vector(row.get("position"), 3, "position")
            order = row.get("orientation_order")
            if order not in ("xyzw", "wxyz"):
                raise RecordingError("orientation_order must be xyzw or wxyz")
            row["orientation"] = _vector(
                row.get("orientation"), 4, "orientation")
            row["orientation_wxyz"] = _orientation_wxyz(
                row["orientation"], order)

            for key in ("velocity", "acceleration", "jerk"):
                if row.get(key) is not None:
                    row[key] = _vector(row[key], 3, key)
            for prefix in ("reference", "render_pose"):
                pos_key = prefix + "_position"
                ori_key = prefix + "_orientation"
                if row.get(pos_key) is not None:
                    row[pos_key] = _vector(row[pos_key], 3, pos_key)
                if row.get(ori_key) is not None:
                    row[ori_key] = _vector(row[ori_key], 4, ori_key)
                    ori_order = row.get(prefix + "_orientation_order", order)
                    row[prefix + "_orientation_order"] = ori_order
                    row[prefix + "_orientation_wxyz"] = _orientation_wxyz(
                        row[ori_key], ori_order)

            row["recording_id"] = self.recording_id
            self._append(self._frames_handle, row)
            self._frame_count += 1
            return True

    def _derive_plan_id(self, details: Dict[str, Any]) -> str:
        trajectory_id = details.get("trajectory_id")
        if _is_int(trajectory_id) and trajectory_id > 0:
            return "traj_%d" % trajectory_id
        basis = {
            key: details.get(key)
            for key in ("start_WT_pos", "coef_pos_x", "coef_pos_y",
                        "coef_pos_z", "time_pos")
        }
        digest = hashlib.sha1(
            json.dumps(basis, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
        return "plan_%s" % digest

    def write_event(self, event: Dict[str, Any]) -> None:
        with self._lock:
            if self.closed:
                raise RecordingError("recording is closed")
            self._write_event(event)

    def _write_event(self, event: Dict[str, Any]) -> None:
        if not isinstance(event, dict):
            raise RecordingError("event must be a dict")
        event = copy.deepcopy(event)
        name = event.get("event")
        if not isinstance(name, str) or not name.strip():
            raise RecordingError("event must be a non-empty string")
        stamp = event.get("stamp_ns")
        if stamp is None:
            stamp = time.time_ns()
        elif not _is_int(stamp) or stamp < 0:
            raise RecordingError("stamp_ns must be a non-negative int")
        event["stamp_ns"] = stamp
        received = event.get("received_stamp_ns")
        if received is None:
            received = time.time_ns()
        elif not _is_int(received) or received < 0:
            raise RecordingError("received_stamp_ns must be a non-negative int")
        event["received_stamp_ns"] = received
        details = event.get("details", {})
        if not isinstance(details, dict):
            raise RecordingError("details must be a dict")
        event["details"] = details

        if name == "goal":
            goal_id = details.get("goal_id")
            source = details.get("source")
            if not isinstance(goal_id, str) or not goal_id:
                raise RecordingError("goal_id is required")
            if source == "raw":
                self._raw_goal_ids.append(goal_id)
                if self._effective_goal_id is None:
                    self._effective_goal_id = goal_id
            elif source == "adjusted":
                if not isinstance(details.get("adjusts_goal_id"), str):
                    raise RecordingError("adjusts_goal_id is required")
                self._adjusted_goal_ids.append(goal_id)
                self._effective_goal_id = goal_id
            else:
                raise RecordingError("goal source must be raw or adjusted")
            details["effective"] = goal_id == self._effective_goal_id

        elif name in ("plan", "trajectory"):
            heartbeat = bool(details.get("heartbeat", event.get("heartbeat", False)))
            if heartbeat:
                event["event"] = "plan_heartbeat"
                self._heartbeat_count += 1
                self._append(self._events_handle, self._stamp_event(event))
                return
            plan_id = (details.get("plan_id") or event.get("plan_id")
                       or self._derive_plan_id(details))
            if not isinstance(plan_id, str) or not plan_id:
                raise RecordingError("plan_id is required")
            details["plan_id"] = plan_id
            if plan_id in self._plan_set:
                event["event"] = "plan_duplicate"
            else:
                event["event"] = "plan"
                self._plan_set.add(plan_id)
                self._plan_ids.append(plan_id)

        self._append(self._events_handle, self._stamp_event(event))

    def _stamp_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        event["event_index"] = self._event_count
        event["recording_id"] = self.recording_id
        self._event_count += 1
        return event

    def close(self, status: Dict[str, Any]) -> None:
        with self._lock:
            if self.closed:
                return
            if not isinstance(status, dict):
                raise RecordingError("status must be a dict")
            self.closed = True
            self._recording.update({
                "closed": True,
                "closed_at_ns": time.time_ns(),
                "status": copy.deepcopy(status),
                "frame_count": self._frame_count,
                "event_count": self._event_count,
                "plans": list(self._plan_ids),
                "plan_count": len(self._plan_ids),
                "heartbeat_count": self._heartbeat_count,
                "goal_timeline": {
                    "raw_goal_ids": list(self._raw_goal_ids),
                    "adjusted_goal_ids": list(self._adjusted_goal_ids),
                    "effective_goal_id": self._effective_goal_id,
                },
            })
            self._write_recording()
            self._frames_handle.close()
            self._events_handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close({"state": "exception" if exc_type else "ok"})
        return False

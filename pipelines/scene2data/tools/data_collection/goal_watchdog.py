"""Goal Sender 无进展检测与目标失败区域记录。"""

import math
import os
import time
from pathlib import Path

from scene_state import append_failed_target

GOAL_UNREACHABLE_EXIT = 42
DEFAULT_STALL_TIMEOUT_S = 10.0
DEFAULT_NO_MOTION_TIMEOUT_S = 3.0
DEFAULT_PROGRESS_EPSILON_M = 0.05
DEFAULT_STALL_SPEED_MPS = 0.05
DEFAULT_MOVEMENT_EPSILON_M = 0.25
DEFAULT_EXCLUDE_RADIUS_M = 2.0
NO_MOTION_REASON = "goal_no_motion"
STALL_REASON = "goal_stalled"


def _positive_float(name, default):
    raw = os.environ.get(name, "")
    if raw in ("", None):
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def watchdog_from_env():
    return GoalStallWatchdog(
        timeout_s=_positive_float("GOAL_STALL_TIMEOUT", DEFAULT_STALL_TIMEOUT_S),
        no_motion_timeout_s=_positive_float(
            "GOAL_NO_MOTION_TIMEOUT", DEFAULT_NO_MOTION_TIMEOUT_S),
        progress_epsilon=_positive_float(
            "GOAL_PROGRESS_EPS", DEFAULT_PROGRESS_EPSILON_M),
        speed_threshold=_positive_float(
            "GOAL_STALL_SPEED", DEFAULT_STALL_SPEED_MPS),
        movement_epsilon=_positive_float(
            "GOAL_MOVEMENT_EPS", DEFAULT_MOVEMENT_EPSILON_M),
    )


def exclude_radius_from_env():
    return _positive_float("TARGET_EXCLUDE_RADIUS", DEFAULT_EXCLUDE_RADIUS_M)


class GoalStallWatchdog:
    """目标距离长时间没有改善、且速度接近静止时判定目标不可达。"""

    def __init__(self, timeout_s=DEFAULT_STALL_TIMEOUT_S,
                 no_motion_timeout_s=DEFAULT_NO_MOTION_TIMEOUT_S,
                 progress_epsilon=DEFAULT_PROGRESS_EPSILON_M,
                 speed_threshold=DEFAULT_STALL_SPEED_MPS,
                 movement_epsilon=DEFAULT_MOVEMENT_EPSILON_M):
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if no_motion_timeout_s <= 0:
            raise ValueError("no_motion_timeout_s must be positive")
        if progress_epsilon < 0:
            raise ValueError("progress_epsilon must be non-negative")
        if speed_threshold < 0:
            raise ValueError("speed_threshold must be non-negative")
        if movement_epsilon <= 0:
            raise ValueError("movement_epsilon must be positive")
        self.timeout_s = float(timeout_s)
        self.no_motion_timeout_s = float(no_motion_timeout_s)
        self.progress_epsilon = float(progress_epsilon)
        self.speed_threshold = float(speed_threshold)
        self.movement_epsilon = float(movement_epsilon)
        self.start_time = None
        self.start_distance = None
        self.best_distance = float("inf")
        self.last_progress = None
        self.moved = False
        self.reason = None

    def reset(self, now):
        self.start_time = float(now)
        self.start_distance = None
        self.best_distance = float("inf")
        self.last_progress = float(now)
        self.moved = False
        self.reason = None

    def update(self, distance, speed, now):
        now = float(now)
        if self.start_time is None:
            self.start_time = now
        if self.last_progress is None:
            self.last_progress = now
        if math.isfinite(distance):
            if self.start_distance is None:
                self.start_distance = float(distance)
            if not math.isfinite(self.best_distance):
                self.best_distance = float(distance)
            elif distance < self.best_distance - self.progress_epsilon:
                self.best_distance = float(distance)
                self.last_progress = now
            if distance < self.start_distance - self.movement_epsilon:
                self.moved = True
        if speed >= self.speed_threshold:
            return False
        if not self.moved:
            if (now - self.start_time) >= self.no_motion_timeout_s:
                self.reason = NO_MOTION_REASON
                return True
            return False
        if (now - self.last_progress) >= self.timeout_s:
            self.reason = STALL_REASON
            return True
        return False


def failure_position(center, target, last_position=None):
    """失败区域优先取显式中心，其次目标点，最后才是无人机最后位置。"""
    if center is not None:
        return center
    if target is not None:
        return target
    return last_position


def record_target_failure(path, target, reason, target_type=None, **details):
    """追加一条目标失败记录到场景状态；供后续目标生成排除同一区域。"""
    if not path:
        return
    target_type = target_type or os.environ.get("TARGET_TYPE", "") or "unknown"
    target = {
        "x": float(target["x"]),
        "y": float(target["y"]),
        "z": float(target["z"]),
    }
    payload = {
        "schema": "zero-foundry/target-failure-v1",
        "target": target,
        "reason": str(reason),
        "radius_m": float(
            details.pop("radius_m", None) or exclude_radius_from_env()),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    payload.update({
        key: value for key, value in details.items()
        if (isinstance(value, (str, int, float, bool)) or value is None)
        and not (isinstance(value, float) and not math.isfinite(value))
    })
    append_failed_target(Path(path).parent, target_type, payload)

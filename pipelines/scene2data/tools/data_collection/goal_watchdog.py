"""Goal Sender 无进展检测与目标失败区域记录。"""

import json
import math
import os
import time
from pathlib import Path

GOAL_UNREACHABLE_EXIT = 42
DEFAULT_STALL_TIMEOUT_S = 10.0
DEFAULT_PROGRESS_EPSILON_M = 0.05
DEFAULT_STALL_SPEED_MPS = 0.05
DEFAULT_EXCLUDE_RADIUS_M = 2.0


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
        progress_epsilon=_positive_float(
            "GOAL_PROGRESS_EPS", DEFAULT_PROGRESS_EPSILON_M),
        speed_threshold=_positive_float(
            "GOAL_STALL_SPEED", DEFAULT_STALL_SPEED_MPS),
    )


def exclude_radius_from_env():
    return _positive_float("TARGET_EXCLUDE_RADIUS", DEFAULT_EXCLUDE_RADIUS_M)


class GoalStallWatchdog:
    """目标距离长时间没有改善、且速度接近静止时判定目标不可达。"""

    def __init__(self, timeout_s=DEFAULT_STALL_TIMEOUT_S,
                 progress_epsilon=DEFAULT_PROGRESS_EPSILON_M,
                 speed_threshold=DEFAULT_STALL_SPEED_MPS):
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if progress_epsilon < 0:
            raise ValueError("progress_epsilon must be non-negative")
        if speed_threshold < 0:
            raise ValueError("speed_threshold must be non-negative")
        self.timeout_s = float(timeout_s)
        self.progress_epsilon = float(progress_epsilon)
        self.speed_threshold = float(speed_threshold)
        self.best_distance = float("inf")
        self.last_progress = None

    def reset(self, now):
        self.best_distance = float("inf")
        self.last_progress = float(now)

    def update(self, distance, speed, now):
        now = float(now)
        if self.last_progress is None:
            self.last_progress = now
        if not math.isfinite(self.best_distance):
            self.best_distance = float(distance)
        elif distance < self.best_distance - self.progress_epsilon:
            self.best_distance = float(distance)
            self.last_progress = now
        if speed >= self.speed_threshold:
            return False
        return (now - self.last_progress) >= self.timeout_s


def record_target_failure(path, target, reason, **details):
    """追加一条目标失败记录；供后续目标生成排除同一区域。"""
    if not path:
        return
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
    failure_path = Path(path)
    failure_path.parent.mkdir(parents=True, exist_ok=True)
    with failure_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")

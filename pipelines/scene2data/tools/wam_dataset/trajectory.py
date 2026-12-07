"""Constrained Bernstein fitting and previous-plan conditioning for Phase 2."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_LIMITS = {
    "max_position_error_m": 0.05,
    "max_velocity_error_mps": 0.2,
    "max_acceleration_error_mps2": 0.5,
    "horizon_s": 1.6,
    "degree": 7,
}


def _limits(limits: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = dict(DEFAULT_LIMITS)
    if limits:
        merged.update(limits)
    return merged


def _basis(u: np.ndarray, degree: int) -> np.ndarray:
    from math import comb
    u = np.asarray(u, dtype=np.float64)
    return np.stack([
        comb(degree, k) * (u ** k) * ((1.0 - u) ** (degree - k))
        for k in range(degree + 1)
    ], axis=1)


def _evaluate(ctrl: np.ndarray, u: np.ndarray, horizon: float,
              order: int) -> np.ndarray:
    coeffs = np.asarray(ctrl, dtype=np.float64)
    degree = coeffs.shape[0] - 1
    for _ in range(order):
        coeffs = (degree / horizon) * (coeffs[1:] - coeffs[:-1])
        degree -= 1
    return _basis(u, degree) @ coeffs


def _constrained(init_pva: np.ndarray, horizon: float) -> np.ndarray:
    p0 = init_pva[0:3]
    v0 = init_pva[3:6]
    a0 = init_pva[6:9]
    b0 = p0
    b1 = b0 + (horizon / 7.0) * v0
    b2 = 2.0 * b1 - b0 + (horizon * horizon / 42.0) * a0
    return np.stack([b0, b1, b2])


def fit_action(times: np.ndarray, pvaj_body: np.ndarray,
               init_pva: np.ndarray,
               limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fit degree-7 Bernstein control points with b0..b2 constrained.

    ``times`` are seconds relative to the anchor (the first value is the
    anchor); ``pvaj_body`` is [N, 12] position/velocity/acceleration/jerk in
    the current body frame.  The endpoint at t=horizon is always evaluated
    explicitly, even when the input grid stops at 47/30 s.
    """
    settings = _limits(limits)
    horizon = float(settings["horizon_s"])
    degree = int(settings["degree"])
    if degree != 7:
        return {
            "valid": False, "reason": "unsupported_degree",
            "ctrl": np.zeros((8, 3)), "free": np.zeros((5, 3)),
            "errors": {}, "endpoint_time": horizon,
            "endpoint_position": np.zeros(3),
        }

    times = np.asarray(times, dtype=np.float64)
    pvaj = np.asarray(pvaj_body, dtype=np.float64)
    init = np.asarray(init_pva, dtype=np.float64)
    if times.ndim != 1 or len(times) < degree + 1:
        return _invalid("too_few_points", settings)
    if pvaj.ndim != 2 or pvaj.shape[0] != len(times) or pvaj.shape[1] < 3:
        return _invalid("invalid_pvaj_shape", settings)
    if init.shape != (9,) or not np.all(np.isfinite(init)):
        return _invalid("invalid_initial_state", settings)

    relative = times - times[0]
    if relative[-1] < 0.0 or relative[-1] > horizon + 1e-6:
        return _invalid("beyond_horizon", settings)
    u = relative / horizon
    basis = _basis(u, degree)
    constrained = _constrained(init, horizon)
    residual = pvaj[:, 0:3] - basis[:, :3] @ constrained
    free, _, _, _ = np.linalg.lstsq(basis[:, 3:], residual, rcond=None)
    ctrl = np.concatenate([constrained, free], axis=0)
    if not np.all(np.isfinite(ctrl)):
        return _invalid("non_finite_fit", settings)

    position_fit = _evaluate(ctrl, u, horizon, 0)
    position_error = float(np.max(np.linalg.norm(
        position_fit - pvaj[:, 0:3], axis=1)))
    errors = {"position_max": position_error}
    velocity_fit = acceleration_fit = None
    if pvaj.shape[1] >= 6 and np.all(np.isfinite(pvaj[:, 3:6])):
        velocity_fit = _evaluate(ctrl, u, horizon, 1)
        errors["velocity_max"] = float(np.max(np.linalg.norm(
            velocity_fit - pvaj[:, 3:6], axis=1)))
    if pvaj.shape[1] >= 9 and np.all(np.isfinite(pvaj[:, 6:9])):
        acceleration_fit = _evaluate(ctrl, u, horizon, 2)
        errors["acceleration_max"] = float(np.max(np.linalg.norm(
            acceleration_fit - pvaj[:, 6:9], axis=1)))

    endpoint_u = np.asarray([1.0])
    endpoint_position = _evaluate(ctrl, endpoint_u, horizon, 0)[0]

    valid = (
        errors["position_max"] <= settings["max_position_error_m"]
        and errors.get("velocity_max", 0.0)
        <= settings["max_velocity_error_mps"]
        and errors.get("acceleration_max", 0.0)
        <= settings["max_acceleration_error_mps2"]
    )
    return {
        "valid": bool(valid),
        "reason": "" if valid else "fit_over_limits",
        "ctrl": ctrl,
        "free": ctrl[3:],
        "errors": errors,
        "endpoint_time": horizon,
        "endpoint_position": endpoint_position,
    }


def _invalid(reason: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    horizon = float(settings["horizon_s"])
    return {
        "valid": False,
        "reason": reason,
        "ctrl": np.zeros((8, 3)),
        "free": np.zeros((5, 3)),
        "errors": {},
        "endpoint_time": horizon,
        "endpoint_position": np.zeros(3),
    }


def _quat_to_rot(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0:
        raise ValueError("orientation must be non-zero")
    w, x, y, z = quat / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _power_derivative(coefficients: Sequence[float], t: float,
                      order: int) -> float:
    value = 0.0
    for power, coefficient in enumerate(coefficients):
        if power < order:
            continue
        factor = math.factorial(power) / math.factorial(power - order)
        value += factor * float(coefficient) * (t ** (power - order))
    return value


def super_coefficients(details: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse SUPER's per-piece descending power coefficients.

    ``getCoeffMat()`` writes each segment highest-power first; the evaluator
    below works in ascending order, so every segment is reversed here.
    """
    time_pos = details.get("time_pos")
    axes_raw = [
        details.get("coef_pos_x"),
        details.get("coef_pos_y"),
        details.get("coef_pos_z"),
    ]
    if not isinstance(time_pos, (list, tuple)) or not time_pos:
        return None
    if not all(isinstance(values, (list, tuple)) for values in axes_raw):
        return None
    try:
        durations = [float(value) for value in time_pos]
        piece_num = int(details.get("piece_num_pos", len(durations)))
        order = int(details.get("order_pos", 7))
    except (TypeError, ValueError):
        return None
    if piece_num < 1 or order < 1 or len(durations) != piece_num:
        return None
    if any(not math.isfinite(value) or value <= 0.0 for value in durations):
        return None
    width = order + 1
    axes = []
    for values in axes_raw:
        if len(values) != piece_num * width:
            return None
        parsed = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            if not math.isfinite(value):
                return None
            parsed.append(value)
        axes.append([
            list(reversed(parsed[piece * width:(piece + 1) * width]))
            for piece in range(piece_num)
        ])
    return {
        "durations": durations,
        "order": order,
        "axes": axes,
        "total_duration": float(sum(durations)),
    }


def evaluate_power_plan(details: Dict[str, Any],
                        times: Sequence[float]) -> Optional[np.ndarray]:
    """Evaluate a SUPER plan at times relative to its own start."""
    plan = super_coefficients(details)
    if plan is None:
        return None
    values = np.asarray(times, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        return None
    if values.size and (values[0] < -1e-9
                        or values[-1] > plan["total_duration"] + 1e-9):
        return None
    starts = [0.0]
    for duration in plan["durations"][:-1]:
        starts.append(starts[-1] + duration)
    pvaj = np.zeros((len(values), 12), dtype=np.float64)
    for row, stamp in enumerate(values):
        piece = 0
        while (piece + 1 < len(starts)
               and stamp > starts[piece] + plan["durations"][piece] + 1e-12):
            piece += 1
        local = stamp - starts[piece]
        if local > plan["durations"][piece] + 1e-9:
            return None
        for axis, blocks in enumerate(plan["axes"]):
            derivatives = [
                _power_derivative(blocks[piece], local, order)
                for order in range(4)
            ]
            pvaj[row, axis] = derivatives[0]
            pvaj[row, 3 + axis] = derivatives[1]
            pvaj[row, 6 + axis] = derivatives[2]
            pvaj[row, 9 + axis] = derivatives[3]
    return pvaj


def plan_ctrl_world(details: Dict[str, Any], horizon: float = 1.6,
                    hz: float = 30.0,
                    limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fit the SUPER plan to Bernstein control points covering ``horizon``."""
    sample_count = int(round(horizon * hz)) + 1
    times = np.linspace(0.0, horizon, sample_count)
    pvaj = evaluate_power_plan(details, times)
    if pvaj is None:
        return {
            "valid": False, "reason": "plan_coverage",
            "ctrl": np.zeros((8, 3)), "errors": {},
            "horizon_s": horizon,
        }
    settings = _limits(limits)
    settings["horizon_s"] = float(horizon)
    init_pva = np.concatenate([pvaj[0, 0:3], pvaj[0, 3:6], pvaj[0, 6:9]])
    fitted = fit_action(times, pvaj, init_pva, settings)
    fitted["horizon_s"] = float(horizon)
    return fitted


def _power_trajectory(details: Dict[str, Any], horizon: float,
                      hz: float = 30.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    times = np.linspace(0.0, horizon, int(round(horizon * hz)) + 1)
    pvaj = evaluate_power_plan(details, times)
    if pvaj is None:
        return None
    return times, pvaj


def _plan_time(event: Dict[str, Any], key: str) -> Optional[float]:
    value = event.get(key)
    if value is not None:
        return float(value)
    details = event.get("details") or {}
    value = details.get(key)
    if value is not None:
        return float(value)
    return None


def previous_condition(events: List[Dict[str, Any]],
                       previous_anchor: Optional[float],
                       anchor_state: Dict[str, Any],
                       limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return the previous plan as 8 control points in the current body frame.

    Only plans published at or before ``previous_anchor`` are eligible.  A
    plan is used as the world-frame Bernstein trajectory from its own start
    time; the returned control points are translated/rotated into the current
    anchor's body frame.
    """
    settings = _limits(limits)
    zeros = np.zeros((8, 3), dtype=np.float64)
    if previous_anchor is None:
        return {
            "available": False, "ctrl": zeros, "plan_ref": None,
            "reason": "no_previous_anchor",
        }

    eligible = []
    for index, event in enumerate(events):
        if event.get("event") != "plan":
            continue
        details = event.get("details") or {}
        if details.get("heartbeat"):
            continue
        publish = _plan_time(event, "time_s")
        if publish is None:
            stamp = event.get("stamp_ns", 0)
            publish = float(stamp) / 1e9
        if publish > previous_anchor + 1e-9:
            continue
        start = _plan_time(event, "start_time_s")
        if start is None:
            start = publish
        if start > previous_anchor + 1e-9:
            continue
        if start + float(settings["horizon_s"]) <= previous_anchor + 1e-9:
            continue
        eligible.append((publish, start, index, event))
    if not eligible:
        return {
            "available": False, "ctrl": zeros, "plan_ref": None,
            "reason": "no_eligible_plan",
        }

    publish, start, _, event = max(eligible, key=lambda item: (item[0], item[2]))
    details = event.get("details") or {}
    plan_id = details.get("plan_id") or event.get("plan_id")
    plan_ref = {
        "plan_id": plan_id,
        "publish_time_s": publish,
        "start_time_s": start,
    }

    ctrl_world = details.get("ctrl_world")
    if ctrl_world is not None:
        ctrl_world = np.asarray(ctrl_world, dtype=np.float64)
        if ctrl_world.shape != (8, 3) or not np.all(np.isfinite(ctrl_world)):
            return {
                "available": False, "ctrl": zeros, "plan_ref": plan_ref,
                "reason": "invalid_ctrl_world",
            }
    else:
        trajectory = _power_trajectory(details, float(settings["horizon_s"]))
        if trajectory is None:
            return {
                "available": False, "ctrl": zeros, "plan_ref": plan_ref,
                "reason": "unsupported_plan",
            }
        times, pvaj = trajectory
        init_pva = np.concatenate([pvaj[0, 0:3], pvaj[0, 3:6], pvaj[0, 6:9]])
        fitted = fit_action(times, pvaj, init_pva, settings)
        if not fitted["valid"]:
            return {
                "available": False, "ctrl": zeros, "plan_ref": plan_ref,
                "reason": fitted["reason"],
                "errors": fitted["errors"],
            }
        ctrl_world = fitted["ctrl"]

    position = np.asarray(
        anchor_state.get("position"), dtype=np.float64)
    quat = np.asarray(
        anchor_state.get("orientation_wxyz"), dtype=np.float64)
    if position.shape != (3,) or quat.shape != (4,):
        return {
            "available": False, "ctrl": zeros, "plan_ref": plan_ref,
            "reason": "invalid_anchor_state",
        }
    rotation = _quat_to_rot(quat)
    ctrl_body = (rotation.T @ (ctrl_world - position).T).T
    return {
        "available": True,
        "ctrl": ctrl_body,
        "plan_ref": plan_ref,
        "reason": "",
    }

"""Training-package contract for scene2data WAM exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "zerofoundry-wam-training-v1"
PROFILE = "zerowam-flowpilot-depth-v1"

DEPTH_HEIGHT = 96
DEPTH_WIDTH = 160
WINDOW_FRAMES = 9
STATE_GOAL_DIM = 25
ACTION_DEGREE = 7
ACTION_HORIZON_S = 1.6
ACTION_FREE_POINTS = 5
WINDOW_OFFSETS_S = [round(0.2 * index, 10) for index in range(WINDOW_FRAMES)]

MODEL_CONTRACT = {
    "depth_height": DEPTH_HEIGHT,
    "depth_width": DEPTH_WIDTH,
    "window_frames": WINDOW_FRAMES,
    "action_degree": ACTION_DEGREE,
    "action_horizon_s": ACTION_HORIZON_S,
    "action_free_points": ACTION_FREE_POINTS,
    "state_goal_dim": STATE_GOAL_DIM,
}

PHASE1_ARRAYS = ("sample_ids", "frame_indices", "timestamps", "state_goal")
PHASE2_ARRAYS = (
    "sample_indices", "v_cmd", "action_free", "prev_ctrl", "prev_available",
)
CONVENTION_KEYS = ("depth", "state_frame", "quat_order", "goal")


class ContractError(ValueError):
    """Raised when a WAM training package violates the frozen contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(root: Path, relative: Any, label: str) -> Path:
    _require(isinstance(relative, str) and bool(relative.strip()),
             "%s: missing relative path" % label)
    candidate = Path(relative)
    _require(not candidate.is_absolute(),
             "%s: absolute path not allowed: %s" % (label, relative))
    root_resolved = root.resolve()
    full = (root_resolved / candidate).resolve()
    _require(full == root_resolved or root_resolved in full.parents,
             "%s: path escapes dataset root: %s" % (label, relative))
    return full


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / "dataset.json"
    _require(path.is_file(), "missing_dataset_json: %s" % path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ContractError("invalid_dataset_json: %s" % exc) from exc
    _require(isinstance(payload, dict), "invalid_dataset_json: root is not object")
    return payload


def _validate_model(manifest: dict[str, Any]) -> None:
    model = manifest.get("model")
    _require(isinstance(model, dict), "missing_model_profile")
    for key, expected in MODEL_CONTRACT.items():
        value = model.get(key)
        if isinstance(expected, float):
            ok = isinstance(value, (int, float)) and abs(float(value) - expected) < 1e-9
        else:
            ok = isinstance(value, int) and not isinstance(value, bool) and value == expected
        _require(ok, "model_profile_mismatch: %s" % key)
    offsets = model.get("window_offsets_s")
    _require(isinstance(offsets, list) and len(offsets) == WINDOW_FRAMES,
             "model_profile_mismatch: window_offsets_s")
    try:
        offsets_array = np.asarray(offsets, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractError("model_profile_mismatch: window_offsets_s") from exc
    _require(np.allclose(offsets_array, np.asarray(WINDOW_OFFSETS_S, dtype=np.float64),
                         atol=1e-9, rtol=0.0),
             "model_profile_mismatch: window_offsets_s")


def _validate_conventions(manifest: dict[str, Any]) -> None:
    conventions = manifest.get("conventions")
    _require(isinstance(conventions, dict), "missing_conventions")
    for key in CONVENTION_KEYS:
        value = conventions.get(key)
        _require(isinstance(value, str) and bool(value.strip()),
                 "missing_conventions: %s" % key)
    _require(conventions["state_frame"] == "body",
             "unsupported_convention: state_frame")
    _require(conventions["quat_order"] == "wxyz",
             "unsupported_convention: quat_order")


def _validate_phases(manifest: dict[str, Any]) -> None:
    phases = manifest.get("phases")
    _require(isinstance(phases, dict), "missing_phases")
    for key in ("1", "2"):
        _require(isinstance(phases.get(key), bool),
                 "missing_phases: %s" % key)
    _require(phases["1"] is True, "phase1_must_be_declared")


def _array(npz: Any, key: str, label: str) -> np.ndarray:
    _require(key in npz, "%s: missing %s" % (label, key))
    return npz[key]


def _validate_common_arrays(samples: Any, clip_id: str) -> dict[str, np.ndarray]:
    label = "clip %s samples" % clip_id
    arrays = {key: _array(samples, key, label) for key in PHASE1_ARRAYS}

    sample_ids = arrays["sample_ids"]
    frame_indices = arrays["frame_indices"]
    timestamps = arrays["timestamps"]
    state_goal = arrays["state_goal"]

    _require(sample_ids.ndim == 1, "%s: sample_ids must be 1-D" % label)
    _require(sample_ids.dtype.kind == "U", "%s: sample_ids must be unicode" % label)
    _require(len(set(sample_ids.tolist())) == len(sample_ids),
             "%s: duplicate sample_ids" % label)

    _require(frame_indices.dtype == np.int64,
             "%s: frame_indices must be int64" % label)
    _require(frame_indices.shape == (len(sample_ids), WINDOW_FRAMES),
             "%s: frame_indices shape" % label)
    _require(timestamps.dtype == np.float64,
             "%s: timestamps must be float64" % label)
    _require(timestamps.shape == frame_indices.shape, "%s: timestamps shape" % label)
    _require(state_goal.dtype == np.float32,
             "%s: state_goal must be float32" % label)
    _require(state_goal.shape == (len(sample_ids), STATE_GOAL_DIM),
             "%s: state_goal shape" % label)
    _require(np.all(np.isfinite(state_goal)), "%s: non_finite state_goal" % label)
    _require(np.all(np.isfinite(timestamps)), "%s: non_finite timestamps" % label)
    _require(np.all(np.diff(frame_indices, axis=1) > 0),
             "%s: frame_indices must be strictly increasing per window" % label)
    _require(np.all(np.diff(timestamps, axis=1) > 0),
             "%s: timestamps must be strictly increasing per window" % label)
    return arrays


def _validate_clip(root: Path, clip: Any) -> dict[str, Any]:
    _require(isinstance(clip, dict), "invalid_clip: not an object")
    clip_id = clip.get("clip_id")
    _require(isinstance(clip_id, str) and bool(clip_id.strip()),
             "invalid_clip: missing clip_id")
    label = "clip %s" % clip_id

    f = clip.get("F")
    s = clip.get("S")
    k = clip.get("K")
    for name, value in (("F", f), ("S", s), ("K", k)):
        _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                 "%s: %s must be non-negative int" % (label, name))
    _require(k <= s, "%s: K must not exceed S" % label)
    _require(isinstance(clip.get("source_recording_id"), str)
             and bool(clip["source_recording_id"].strip()),
             "%s: missing source_recording_id" % label)
    _require(isinstance(clip.get("scene_id"), str)
             and bool(clip["scene_id"].strip()),
             "%s: missing scene_id" % label)
    _require(isinstance(clip.get("split"), str) and bool(clip["split"].strip()),
             "%s: missing split" % label)

    depth_path = _resolve_path(root, clip.get("depth"), "%s depth" % label)
    samples_path = _resolve_path(root, clip.get("samples"), "%s samples" % label)
    phase2_rel = clip.get("phase2_samples")
    phase2_path = (_resolve_path(root, phase2_rel, "%s phase2_samples" % label)
                   if phase2_rel is not None else None)

    files = clip.get("files")
    _require(isinstance(files, dict), "%s: missing files" % label)
    for key in (clip.get("depth"), clip.get("samples")):
        _require(key in files, "%s: files missing %s" % (label, key))
    if phase2_path is not None:
        _require(phase2_rel in files, "%s: files missing %s" % (label, phase2_rel))
    for relative, expected in files.items():
        full = _resolve_path(root, relative, "%s files" % label)
        _require(full.is_file(), "%s: missing file %s" % (label, relative))
        _require(_sha256_file(full) == expected,
                 "%s: digest mismatch %s" % (label, relative))

    _require(depth_path.is_file(), "%s: missing depth.npy" % label)
    depth = np.load(depth_path, mmap_mode="r", allow_pickle=False)
    _require(depth.shape == (f, DEPTH_HEIGHT, DEPTH_WIDTH),
             "%s: depth shape" % label)
    _require(depth.dtype == np.float32, "%s: depth must be float32" % label)

    _require(samples_path.is_file(), "%s: missing samples.npz" % label)
    with np.load(samples_path, allow_pickle=False) as samples:
        arrays = _validate_common_arrays(samples, clip_id)
    _require(len(arrays["sample_ids"]) == s, "%s: S does not match samples" % label)

    frame_indices = arrays["frame_indices"]
    _require(np.all(frame_indices >= 0) and np.all(frame_indices < f),
             "%s: frame_indices out of range" % label)
    used = np.unique(frame_indices)
    _require(np.all(np.isfinite(depth[used])),
             "%s: non_finite referenced depth" % label)

    phase2: dict[str, np.ndarray] | None = None
    if k > 0:
        _require(phase2_path is not None and phase2_path.is_file(),
                 "%s: K>0 but phase2_samples.npz missing" % label)
        with np.load(phase2_path, allow_pickle=False) as stored:
            phase2 = {key: _array(stored, key, "%s phase2" % label)
                      for key in PHASE2_ARRAYS}
        _validate_phase2_arrays(phase2, s, k, label)
    else:
        _require(phase2_path is None and not (
            root / "clips" / clip_id / "phase2_samples.npz").exists(),
            "%s: phase2_samples.npz exists with K=0" % label)

    return {
        "manifest": clip,
        "depth": depth,
        "frame_indices": frame_indices,
        "timestamps": arrays["timestamps"],
        "state_goal": arrays["state_goal"],
        "sample_ids": arrays["sample_ids"],
        "phase2": phase2,
    }


def _validate_phase2_arrays(phase2: dict[str, np.ndarray], s: int, k: int,
                            label: str) -> None:
    sample_indices = phase2["sample_indices"]
    v_cmd = phase2["v_cmd"]
    action_free = phase2["action_free"]
    prev_ctrl = phase2["prev_ctrl"]
    prev_available = phase2["prev_available"]

    _require(sample_indices.dtype == np.int64,
             "%s: sample_indices must be int64" % label)
    _require(sample_indices.shape == (k,), "%s: sample_indices shape" % label)
    _require(np.all(sample_indices >= 0) and np.all(sample_indices < s),
             "%s: sample_indices out of range" % label)
    _require(np.all(np.diff(sample_indices) > 0),
             "%s: sample_indices must be unique and ascending" % label)

    _require(v_cmd.dtype == np.float32, "%s: v_cmd must be float32" % label)
    _require(v_cmd.shape == (k,), "%s: v_cmd shape" % label)
    _require(np.all(np.isfinite(v_cmd)) and np.all(v_cmd > 0),
             "%s: v_cmd must be finite and positive" % label)

    _require(action_free.dtype == np.float32,
             "%s: action_free must be float32" % label)
    _require(action_free.shape == (k, ACTION_FREE_POINTS, 3),
             "%s: action_free shape" % label)
    _require(np.all(np.isfinite(action_free)), "%s: non_finite action_free" % label)

    _require(prev_ctrl.dtype == np.float32,
             "%s: prev_ctrl must be float32" % label)
    _require(prev_ctrl.shape == (k, 8, 3), "%s: prev_ctrl shape" % label)
    _require(np.all(np.isfinite(prev_ctrl)), "%s: non_finite prev_ctrl" % label)

    _require(prev_available.dtype == np.bool_,
             "%s: prev_available must be bool" % label)
    _require(prev_available.shape == (k,), "%s: prev_available shape" % label)
    _require(np.all(prev_ctrl[~prev_available] == 0.0),
             "%s: unavailable prev_ctrl must be zero" % label)


def _validate(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    root = Path(root)
    manifest = _load_manifest(root)
    _require(manifest.get("schema_version") == SCHEMA_VERSION,
             "unsupported_schema_version: %s" % manifest.get("schema_version"))
    _require(manifest.get("profile") == PROFILE,
             "unsupported_profile: %s" % manifest.get("profile"))
    _validate_model(manifest)
    _validate_conventions(manifest)
    _validate_phases(manifest)

    clips_raw = manifest.get("clips")
    _require(isinstance(clips_raw, list) and bool(clips_raw), "missing_clips")
    clips: dict[str, dict[str, Any]] = {}
    for clip in clips_raw:
        info = _validate_clip(root, clip)
        clip_id = clip["clip_id"]
        _require(clip_id not in clips, "duplicate clip_id: %s" % clip_id)
        clips[clip_id] = info

    any_phase2 = any(info["manifest"]["K"] > 0 for info in clips.values())
    if manifest["phases"]["2"]:
        _require(any_phase2, "phase2_not_declared_when_empty")
    else:
        _require(not any_phase2, "phase2_data_without_declaration")
    return manifest, clips


def validate_dataset(root: Path) -> dict[str, Any]:
    """Validate an export directory and return its manifest."""
    manifest, _ = _validate(Path(root))
    return manifest


def _selection(values: Any, size: int, label: str) -> np.ndarray:
    _require(isinstance(values, (list, tuple, np.ndarray)),
             "%s: must be a sequence" % label)
    items = list(values)
    _require(bool(items), "%s: must not be empty" % label)
    parsed = []
    for value in items:
        _require(isinstance(value, (int, np.integer))
                 and not isinstance(value, (bool, np.bool_)),
                 "%s: index must be int" % label)
        index = int(value)
        _require(0 <= index < size, "%s: index out of range: %s" % (label, index))
        parsed.append(index)
    _require(len(set(parsed)) == len(parsed), "%s: duplicate index" % label)
    return np.asarray(parsed, dtype=np.int64)


def load_batch(root: Path, clip_id: str, sample_indices: list[int],
               phase: int) -> dict[str, Any]:
    """Load a batch for Phase 1 or Phase 2.

    For phase=1, ``sample_indices`` address rows of ``samples.npz``.
    For phase=2, they address rows of ``phase2_samples.npz``; the returned
    depth/state-goal arrays are joined from the referenced Phase-1 rows.
    """
    _require(phase in (1, 2), "unsupported_phase: %s" % phase)
    manifest, clips = _validate(Path(root))
    info = clips.get(clip_id)
    _require(info is not None, "unknown_clip: %s" % clip_id)
    _require(manifest["phases"][str(phase)] is True,
             "phase%s_unavailable: %s" % (phase, clip_id))

    phase1_rows = _selection(
        sample_indices, len(info["sample_ids"]), "sample_indices")
    if phase == 1:
        common = phase1_rows
        phase2_sel = None
    else:
        phase2 = info["phase2"]
        _require(phase2 is not None, "phase2_unavailable: %s" % clip_id)
        phase2_sel = _selection(
            sample_indices, len(phase2["sample_indices"]),
            "phase2_sample_indices")
        common = phase2["sample_indices"][phase2_sel]

    frame_indices = info["frame_indices"][common]
    depth = np.asarray(info["depth"][frame_indices], dtype=np.float32)
    depth = depth[:, :, None, :, :]
    _require(np.all(np.isfinite(depth)), "non_finite_depth: %s" % clip_id)

    result: dict[str, Any] = {
        "phase": phase,
        "depth": depth,
        "state_goal": np.array(info["state_goal"][common], dtype=np.float32),
        "sample_ids": np.array(info["sample_ids"][common]),
        "frame_indices": np.array(info["frame_indices"][common]),
        "timestamps": np.array(info["timestamps"][common]),
    }
    if phase == 2:
        assert phase2_sel is not None
        phase2 = info["phase2"]
        result.update({
            "v_cmd": np.array(phase2["v_cmd"][phase2_sel], dtype=np.float32),
            "action_free": np.array(
                phase2["action_free"][phase2_sel], dtype=np.float32),
            "prev_ctrl": np.array(
                phase2["prev_ctrl"][phase2_sel], dtype=np.float32),
            "prev_available": np.array(
                phase2["prev_available"][phase2_sel], dtype=np.bool_),
        })
    return result

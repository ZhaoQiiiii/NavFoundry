#!/usr/bin/env python3
"""Rewrite existing finalized samples onto a uniform fixed-rate time grid."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_MANAGER = TOOLS_ROOT / "data_manager"
if str(DATA_MANAGER) not in sys.path:
    sys.path.insert(0, str(DATA_MANAGER))

from records_generator import build_records, write_records  # noqa: E402
from resample import resample_sample  # noqa: E402
from sample_buffer import SampleBuffer  # noqa: E402
from sample_summary import summarize_sample  # noqa: E402


def measured_fps(timestamps):
    return float(1.0 / np.median(np.diff(timestamps)))


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True,
                   allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(tmp, path)


def resample_sample_dir(sample_dir, fps=30.0, apply=False):
    sample_dir = Path(sample_dir)
    record_path = sample_dir / "record.json"
    if not record_path.is_file():
        return skipped(0, "missing record.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "ok":
        return skipped(0, "record status is not ok")

    timestamps = np.load(sample_dir / "timestamps.npy", allow_pickle=False)
    with np.load(sample_dir / "trajectory.npz", allow_pickle=False) as data:
        positions = np.array(data["p"])
        velocities = np.array(data["v"])
        quaternions = np.array(data["q"])
    source_frames = int(len(timestamps))
    resampled = resample_sample(
        timestamps, positions, velocities, quaternions, fps)
    if resampled is None:
        return skipped(source_frames, "gap too large or span too short")

    result = {
        "status": "dry-run",
        "source_frames": source_frames,
        "target_frames": int(len(resampled.timestamps)),
        "reason": None,
    }
    if not apply:
        return result

    depth = np.load(
        sample_dir / "depth.npy", mmap_mode="r", allow_pickle=False)
    rgb_path = sample_dir / "rgb.npy"
    rgb = (np.load(rgb_path, mmap_mode="r", allow_pickle=False)
           if rgb_path.is_file() else None)
    if int(depth.shape[0]) != source_frames:
        raise ValueError("depth frame count does not match timestamps")
    if rgb is not None and int(rgb.shape[0]) != source_frames:
        raise ValueError("rgb frame count does not match timestamps")

    converting_path = record_path.with_name("record.json.converting")
    os.replace(record_path, converting_path)
    meta_path = sample_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_world = meta.get("world_from_sequence")
    buffer = SampleBuffer(
        record_color=rgb is not None, record_depth=True, fps=fps)
    for index in range(source_frames):
        state = (
            float(positions[index, 0]), float(positions[index, 1]),
            float(positions[index, 2]),
            float(velocities[index, 0]), float(velocities[index, 1]),
            float(velocities[index, 2]),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        depth_frame = np.asarray(depth[index])
        depth_mm = np.where(
            np.isfinite(depth_frame) & (depth_frame > 0),
            np.rint(depth_frame * 1000.0), 0).astype(np.uint16)
        buffer.append_frame(
            rgb[index] if rgb is not None else None,
            depth_mm, timestamps[index], state, quaternions[index])
    counts = buffer.finalize(sample_dir)

    meta["fps"] = measured_fps(np.load(sample_dir / "timestamps.npy"))
    meta["time_sampling"] = "uniform"
    if old_world is not None:
        try:
            meta["world_from_sequence"] = (
                np.asarray(old_world, dtype=np.float64)
                @ np.asarray(counts.world_from_sequence,
                             dtype=np.float64)).tolist()
        except (TypeError, ValueError):
            meta["world_from_sequence"] = counts.world_from_sequence
    else:
        meta["world_from_sequence"] = counts.world_from_sequence
    write_json(meta_path, meta)

    summary = summarize_sample(sample_dir)
    if not summary["valid"]:
        raise RuntimeError(
            "resampled sample is invalid: %s" % summary["errors"])

    record["frames"] = int(counts.frames)
    record["rgb_frames"] = int(counts.rgb_frames)
    record["depth_frames"] = int(counts.depth_frames)
    files = {}
    for name in ("depth.npy", "trajectory.npz", "timestamps.npy",
                 "meta.json", "rgb.npy"):
        path = sample_dir / name
        if path.is_file():
            files[name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    record["files"] = files
    write_json(record_path, record)
    converting_path.unlink()

    scene_dir = sample_dir.parent.parent
    if (scene_dir / "records.json").is_file():
        try:
            write_records(scene_dir, build_records(scene_dir))
        except Exception as exc:
            print("[warning] 刷新 %s 失败: %s"
                  % (scene_dir / "records.json", exc), file=sys.stderr)

    result["status"] = "converted"
    return result


def skipped(source_frames, reason):
    return {
        "status": "skipped",
        "source_frames": int(source_frames),
        "target_frames": None,
        "reason": reason,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Rewrite scene2data samples onto a uniform time grid.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("samples", nargs="+", type=Path)
    args = parser.parse_args(argv)

    failures = 0
    for sample in args.samples:
        try:
            result = resample_sample_dir(sample, args.fps, args.apply)
        except Exception as exc:
            failures += 1
            print("[error] %s: %s" % (sample, exc), file=sys.stderr)
            continue
        detail = "" if result["reason"] is None else " (%s)" % result["reason"]
        print("[%s] %s: %s -> %s%s" % (
            result["status"], sample, result["source_frames"],
            result["target_frames"], detail))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

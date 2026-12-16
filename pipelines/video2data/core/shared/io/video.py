import json

import math

import subprocess

from fractions import Fraction

from pathlib import Path

import cv2

import numpy as np

from video2data.core.shared.storage.local import atomic_json, atomic_bytes, canonical, digest
from video2data.core.shared.utils.timing import timed



@timed('media.subprocess')
def command(args, timeout=180):
    p = subprocess.run(args, capture_output=True, timeout=timeout)
    if p.returncode:
        raise ValueError("media_command_failed")
    return p.stdout


@timed('media.ffprobe_pts')
def probe(path):
    value = json.loads(command(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_streams", "-show_frames", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration,codec_name:frame=best_effort_timestamp_time",
        "-of", "json", str(path)]))
    stream = value["streams"][0]
    pts = [float(f["best_effort_timestamp_time"]) if "best_effort_timestamp_time" in f else None
           for f in value["frames"]]
    if not pts or any(p is None or not math.isfinite(p) for p in pts):
        raise ValueError("missing_or_nonfinite_pts")
    stream["fps"] = float(Fraction(stream["avg_frame_rate"]))
    return stream, pts


def validate_long_edge(value):
    if value is None or value == 0:
        return 0
    if not isinstance(value, int) or value < 64:
        raise ValueError("invalid_inference_long_edge")
    return value


def scale_filter(width, height, long_edge):
    if max(width, height) <= long_edge:
        return None
    target = long_edge - long_edge % 2
    if width >= height:
        return f"scale={target}:-2"
    return f"scale=-2:{target}"


@timed('segments.transcode_and_validate')
def extract_clip(source_path, output, start, end, long_edge=None, source_size=None):
    # Keep source-frame order without a container edit list trimming the final
    # frame on some FFmpeg versions. Do not force CFR or silently duplicate frames.
    filters = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
    if long_edge:
        if source_size is None:
            stream, _ = probe(source_path)
            source_size = (stream["width"], stream["height"])
        scale = scale_filter(source_size[0], source_size[1], long_edge)
        if scale:
            filters += f",{scale}"
    command(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(source_path), "-vf",
             filters,
             "-vsync", "0", "-an", "-c:v", "libx264", "-threads", "2",
             "-preset", "fast", "-crf", "18", "-bf", "0", "-use_editlist", "0",
             "-movflags", "+faststart", "-y", str(output)])
    _, pts = probe(output)
    if len(pts) != end-start:
        raise ValueError("segment_frame_count_mismatch")
    return pts


def sample_indices(pts, rate=2, limit=24):
    if not pts or rate <= 0 or limit < 2 or any(b <= a for a,b in zip(pts, pts[1:])):
        raise ValueError("invalid_sampling_timeline")
    targets = np.arange(pts[0], pts[-1], 1/rate)
    indexes = sorted(set([0, len(pts)-1] + [int(np.argmin(np.abs(np.asarray(pts)-t))) for t in targets]))
    if len(indexes) > limit:
        indexes = [indexes[i] for i in np.linspace(0, len(indexes)-1, limit, dtype=int)]
    return indexes


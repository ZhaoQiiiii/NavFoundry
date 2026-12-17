"""Generate the single self-contained review page for a sequence dataset."""

import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from video2data.core.shared.storage.local import atomic_bytes, read_json, safe_child
from video2data.core.shared.lineage.package import build_package_lineage

PREVIEW_BUDGET_BYTES = 16 * 1024 * 1024
PREVIEW_MAX_EDGE = 256
PREVIEW_JPEG_QUALITY = 80
PREVIEW_SAMPLE_POSITIONS = 64
TRAJECTORY_DISPLAY_POINTS = 512
VIDEO_BUDGET_BYTES = 32 * 1024 * 1024
SEQUENCE_VIDEO_FPS = 12
SEQUENCE_VIDEO_MAX_WIDTH = 384
SOURCE_VIDEO_FPS = 8
SOURCE_VIDEO_WIDTH = 480
VIDEO_CRF = 30
REVIEW_DECISIONS_SCHEMA = "zero-foundry/sequence-review-decisions"
REVIEW_PAGE_SCHEMA = "zero-foundry/sequence-review-page"


def read_staged_json(staging_root, relative):
    return read_json(safe_child(staging_root, relative))


def portable_source_text(value):
    if isinstance(value, str) and value.strip() and Path(value).is_absolute():
        return Path(value).name or value
    return value


def portable_source_document(document):
    if not isinstance(document, dict):
        return document
    portable = dict(document)
    if isinstance(portable.get("aliases"), list):
        portable["aliases"] = [portable_source_text(alias)
                               for alias in portable["aliases"]]
    if "origin_name" in portable:
        portable["origin_name"] = portable_source_text(
            portable["origin_name"])
    return portable


def source_display_name(source):
    origin_name = portable_source_text(source.get("origin_name"))
    if isinstance(origin_name, str) and origin_name.strip():
        return origin_name
    aliases = [portable_source_text(alias)
               for alias in (source.get("aliases") or [])]
    if aliases:
        return Path(str(aliases[0])).name
    return "video_" + str(source.get("video_id", ""))[:12]


def frame_indices(frame_count):
    if frame_count <= 0:
        return []
    return sorted({0, frame_count // 2, frame_count - 1})


def resize_preview(image):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= PREVIEW_MAX_EDGE:
        return image
    scale = PREVIEW_MAX_EDGE / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height),
                      interpolation=cv2.INTER_AREA)


def encode_preview(image):
    contiguous = np.ascontiguousarray(image)
    resized = resize_preview(contiguous)
    ok, buffer = cv2.imencode(
        ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    if not ok:
        raise ValueError("preview_encode_failed")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def depth_preview_image(depth, index):
    values = np.clip(
        np.nan_to_num(np.asarray(depth[index], dtype=np.float64) / 20.0,
                      nan=0.0),
        0.0, 1.0)
    return (values * 255.0).astype(np.uint8)


def rgb_preview_image(rgb, index):
    color = np.asarray(rgb[index])
    if color.ndim != 3 or color.shape[2] != 3:
        raise ValueError("preview_rgb_shape_invalid")
    return np.ascontiguousarray(color[..., ::-1])


def validate_sequence_files(staging_root, sequence):
    frames = int(sequence["frames"])
    files = sequence["files"]
    for name in ("depth", "trajectory", "timestamps", "meta", "record"):
        relative = files.get(name)
        if not isinstance(relative, str) or not relative:
            raise ValueError("preview_file_missing: " + name)
        if not safe_child(staging_root, relative).is_file():
            raise FileNotFoundError("preview_file_missing: " + relative)
    depth = np.load(safe_child(staging_root, files["depth"]), mmap_mode="r")
    if depth.ndim != 3 or depth.shape[0] != frames:
        raise ValueError("preview_depth_shape_mismatch")
    if sequence.get("record_color"):
        rgb_path = files.get("rgb")
        if not isinstance(rgb_path, str) or not rgb_path:
            raise ValueError("preview_file_missing: rgb")
        if not safe_child(staging_root, rgb_path).is_file():
            raise FileNotFoundError("preview_file_missing: " + rgb_path)
        rgb = np.load(safe_child(staging_root, rgb_path), mmap_mode="r")
        if rgb.ndim != 4 or rgb.shape[0] != frames:
            raise ValueError("preview_rgb_shape_mismatch")
    read_json(safe_child(staging_root, files["meta"]))
    read_json(safe_child(staging_root, files["record"]))


def render_sequence_previews(staging_root, sequence):
    frames = int(sequence["frames"])
    depth_path = safe_child(staging_root, sequence["files"]["depth"])
    depth = np.load(depth_path, mmap_mode="r")
    if depth.ndim != 3 or depth.shape[0] != frames:
        raise ValueError("preview_depth_shape_mismatch")
    rgb = None
    rgb_path = sequence["files"].get("rgb")
    if sequence.get("record_color") and rgb_path:
        rgb = np.load(safe_child(staging_root, rgb_path), mmap_mode="r")
        if rgb.ndim != 4 or rgb.shape[0] != frames:
            raise ValueError("preview_rgb_shape_mismatch")
    previews = []
    for index in frame_indices(frames):
        row = {"frame_index": int(index),
               "depth": encode_preview(depth_preview_image(depth, index))}
        if rgb is not None:
            row["rgb"] = encode_preview(rgb_preview_image(rgb, index))
        previews.append(row)
    return previews


def project_trajectory_points(positions):
    count = min(len(positions), PREVIEW_SAMPLE_POSITIONS)
    if count == 0:
        return [], []
    indices = sorted(set(
        int(round(value)) for value in np.linspace(0, len(positions) - 1, count)))
    points = np.asarray(positions, dtype=np.float64)[indices, :2]
    return points, indices


def trajectory_svg(positions):
    if len(positions) == 0:
        return ""
    points, _ = project_trajectory_points(positions)
    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    y_min = float(points[:, 1].min())
    y_max = float(points[:, 1].max())
    scale = max(x_max - x_min, y_max - y_min, 1e-9)

    def map_point(x_value, y_value):
        x_coord = 10.0 + (x_value - x_min) / scale * 80.0
        y_coord = 90.0 - (y_value - y_min) / scale * 80.0
        return x_coord, y_coord

    projected = [map_point(float(x), float(y)) for x, y in points]
    coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in projected)
    start_x, start_y = projected[0]
    end_x, end_y = projected[-1]
    return (
        '<svg viewBox="0 0 100 100" width="160" height="160" '
        'role="img" aria-label="二维轨迹">'
        f'<polyline points="{coordinates}" fill="none" '
        'stroke="#2563eb" stroke-width="2"/>'
        f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" r="3" fill="#2e7d32"/>'
        f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="3" fill="#b3261e"/>'
        '</svg>')


def sampled_indices(count, limit):
    if count <= 0 or limit <= 0:
        return []
    if count <= limit:
        return list(range(count))
    return sorted(set(int(round(value))
                      for value in np.linspace(0, count - 1, limit)))


DEPTH_STOPS = (
    (0, (0, 0, 0)),
    (48, (20, 40, 120)),
    (110, (0, 180, 220)),
    (170, (80, 210, 80)),
    (215, (240, 210, 40)),
    (255, (230, 50, 30)),
)


def depth_color_lut():
    xs = np.asarray([stop[0] for stop in DEPTH_STOPS], dtype=np.float64)
    colors = np.asarray([stop[1] for stop in DEPTH_STOPS], dtype=np.float64)
    levels = np.arange(256, dtype=np.float64)
    channels = [np.interp(levels, xs, colors[:, channel])
                for channel in range(3)]
    return np.stack(channels, axis=1).round().astype(np.uint8)


def preview_video_size(height, width, max_width):
    if height <= 0 or width <= 0 or height < 16 or width < 16 \
            or max_width <= 0:
        return None
    scale = min(1.0, float(max_width) / float(max(height, width)))
    output_width = max(2, int(round(width * scale)))
    output_height = max(2, int(round(height * scale)))
    output_width -= output_width % 2
    output_height -= output_height % 2
    if output_width < 16 or output_height < 16:
        return None
    return output_width, output_height


def mp4_data_uri(payload):
    return "data:video/mp4;base64," + base64.b64encode(payload).decode(
        "ascii")


def ffmpeg_executable():
    return shutil.which("ffmpeg")


def encode_mp4_from_source(ffmpeg, source_path, start_time, duration,
                           frame_count, width, height):
    if not ffmpeg or frame_count < 2 or width < 16 or height < 16:
        return None
    try:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "clip.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", f"{max(0.0, float(start_time)):.6f}",
                "-i", str(source_path),
                "-t", f"{max(float(duration), 0.01):.6f}",
                "-vf",
                f"fps={SEQUENCE_VIDEO_FPS},"
                f"scale={width}:{height}:flags=lanczos",
                "-frames:v", str(frame_count),
                "-an",
                "-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(VIDEO_CRF),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-map_metadata", "-1", str(output),
            ]
            completed = subprocess.run(
                command, capture_output=True, timeout=120, check=False)
            if completed.returncode != 0 or not output.is_file():
                return None
            payload = output.read_bytes()
    except Exception:
        return None
    return payload or None


def encode_mp4_from_depth(ffmpeg, depth_path, indices, width, height):
    if not ffmpeg or len(indices) < 2 or width < 16 or height < 16:
        return None
    try:
        depth = np.load(depth_path, mmap_mode="r")
        if depth.ndim != 3:
            return None
        frames = np.asarray(
            depth[np.asarray(indices, dtype=np.int64)], dtype=np.float32)
        del depth
    except Exception:
        return None
    finite = frames[np.isfinite(frames)]
    if finite.size == 0:
        return None
    low, high = np.percentile(finite, [2.0, 98.0])
    low = float(low)
    high = float(high)
    if not np.isfinite(low) or not np.isfinite(high):
        return None
    if high <= low:
        high = low + max(1.0, abs(low) * 0.01)
    lut = depth_color_lut()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "depth.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(SEQUENCE_VIDEO_FPS),
                "-i", "-", "-an",
                "-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(VIDEO_CRF),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-map_metadata", "-1", str(output),
            ]
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE)
            try:
                for frame in frames:
                    normalized = (
                        np.nan_to_num(frame, nan=low, posinf=high, neginf=low)
                        - low) / (high - low)
                    levels = (np.clip(normalized, 0.0, 1.0)
                              * 255.0).astype(np.uint8)
                    colored = lut[levels]
                    if colored.shape[1] != width \
                            or colored.shape[0] != height:
                        colored = cv2.resize(
                            colored, (width, height),
                            interpolation=cv2.INTER_AREA)
                    process.stdin.write(
                        np.ascontiguousarray(colored).tobytes())
                process.stdin.flush()
                process.communicate(timeout=120)
            except Exception:
                try:
                    process.kill()
                except OSError:
                    pass
                try:
                    process.wait(timeout=10)
                except Exception:
                    pass
                return None
            if process.returncode != 0 or not output.is_file():
                return None
            payload = output.read_bytes()
    except Exception:
        return None
    if not payload:
        return None
    return payload, low, high


def render_sequence_media(source_path, staging_root, sequence, media_fps):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg or not source_path:
        return None
    source_path = Path(source_path)
    if not source_path.is_file():
        return None
    try:
        depth_path = safe_child(staging_root, sequence["files"]["depth"])
        timestamps_path = safe_child(
            staging_root, sequence["files"]["timestamps"])
        depth = np.load(depth_path, mmap_mode="r")
        try:
            if depth.ndim != 3 \
                    or depth.shape[0] != int(sequence["frames"]):
                return None
            height, width = int(depth.shape[1]), int(depth.shape[2])
        finally:
            del depth
        size = preview_video_size(
            height, width, SEQUENCE_VIDEO_MAX_WIDTH)
        if size is None:
            return None
        video_width, video_height = size
        timestamps = np.asarray(
            np.load(timestamps_path), dtype=np.float64)
        if timestamps.ndim != 1 \
                or len(timestamps) != int(sequence["frames"]) \
                or not np.isfinite(timestamps).all() \
                or len(timestamps) < 2:
            return None
        deltas = np.diff(timestamps)
        median_delta = (float(np.median(deltas)) if len(deltas)
                        else 1.0 / 24.0)
        if median_delta <= 0:
            return None
        duration = float(timestamps[-1] - timestamps[0]) + median_delta
        if duration <= 0:
            return None
        frame_count = max(2, int(round(duration * media_fps)))
        frame_count = min(frame_count, len(timestamps))
        indices = sampled_indices(len(timestamps), frame_count)
        if len(indices) < 2:
            return None
        rgb_payload = encode_mp4_from_source(
            ffmpeg, source_path, float(timestamps[0]), duration,
            len(indices), video_width, video_height)
        if rgb_payload is None:
            return None
        depth_result = encode_mp4_from_depth(
            ffmpeg, depth_path, indices, video_width, video_height)
        if depth_result is None:
            return None
        depth_payload, low, high = depth_result
        return {
            "rgb": mp4_data_uri(rgb_payload),
            "depth": mp4_data_uri(depth_payload),
            "fps": media_fps,
            "frames": len(indices),
            "width": video_width,
            "height": video_height,
            "depth_min": low,
            "depth_max": high,
        }
    except Exception:
        return None


def render_source_media(source_path):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg or not source_path:
        return None
    source_path = Path(source_path)
    if not source_path.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "source.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(source_path),
                "-vf",
                f"fps={SOURCE_VIDEO_FPS},"
                f"scale={SOURCE_VIDEO_WIDTH}:-2:flags=lanczos",
                "-an",
                "-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(VIDEO_CRF),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-map_metadata", "-1", str(output),
            ]
            completed = subprocess.run(
                command, capture_output=True, timeout=180, check=False)
            if completed.returncode != 0 or not output.is_file():
                return None
            payload = output.read_bytes()
        if not payload:
            return None
        return {
            "src": mp4_data_uri(payload),
            "fps": SOURCE_VIDEO_FPS,
            "note": "转码预览",
        }
    except Exception:
        return None


def trajectory_display_points(positions, quaternions):
    indices = sampled_indices(len(positions), TRAJECTORY_DISPLAY_POINTS)
    points = [[round(float(value), 5) for value in positions[index]]
              for index in indices]
    rotations = None
    if isinstance(quaternions, np.ndarray) and quaternions.ndim == 2 \
            and quaternions.shape[1] == 4 \
            and len(quaternions) == len(positions):
        values = np.asarray(quaternions, dtype=np.float64)
        if np.isfinite(values).all():
            rotations = [[round(float(value), 6) for value in values[index]]
                         for index in indices]
    return points, rotations


def trajectory_velocities(positions, timestamps):
    positions = np.asarray(positions, dtype=np.float64)
    count = len(positions)
    if count < 2:
        return np.zeros((count, 3), dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if times.ndim != 1 or len(times) != count \
            or not np.isfinite(times).all():
        return np.zeros((count, 3), dtype=np.float64)
    deltas = np.diff(times)
    if np.any(deltas <= 0):
        return np.zeros((count, 3), dtype=np.float64)
    steps = np.diff(positions, axis=0) / deltas[:, None]
    velocities = np.zeros((count, 3), dtype=np.float64)
    if count == 2:
        velocities[:] = steps[0]
        return velocities
    velocities[0] = steps[0]
    velocities[-1] = steps[-1]
    velocities[1:-1] = (steps[:-1] + steps[1:]) * 0.5
    return velocities


def sequence_trajectory_summary(staging_root, sequence):
    trajectory_path = safe_child(staging_root, sequence["files"]["trajectory"])
    timestamps_path = safe_child(staging_root, sequence["files"]["timestamps"])
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        positions = np.asarray(trajectory["p"], dtype=np.float64)
        try:
            quaternions = (np.asarray(trajectory["q"], dtype=np.float64)
                           if "q" in trajectory.files else None)
        except (TypeError, ValueError):
            quaternions = None
        intrinsics_available = "intrinsics" in trajectory.files
    timestamps = np.asarray(np.load(timestamps_path), dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 \
            or not np.isfinite(positions).all() \
            or not np.isfinite(timestamps).all():
        raise ValueError("preview_trajectory_invalid")
    displacement = 0.0
    if len(positions) > 1:
        displacement = float(
            np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    display_points, display_rotations = trajectory_display_points(
        positions, quaternions)
    velocities = trajectory_velocities(positions, timestamps)
    display_indices = sampled_indices(len(positions), TRAJECTORY_DISPLAY_POINTS)
    display_velocities = [
        [round(float(value), 4) for value in velocities[index]]
        for index in display_indices
    ]
    return {
        "frames": len(positions),
        "start_timestamp": float(timestamps[0]) if len(timestamps) else None,
        "end_timestamp": float(timestamps[-1]) if len(timestamps) else None,
        "start_position": positions[0].tolist() if len(positions) else None,
        "end_position": positions[-1].tolist() if len(positions) else None,
        "displacement": displacement,
        "coordinate_domain": sequence.get("coordinate_domain"),
        "intrinsics_available": bool(intrinsics_available),
        "positions": display_points,
        "velocities": display_velocities,
        "quaternions": display_rotations,
        "svg": trajectory_svg(positions),
    }


def source_video_paths(snapshot):
    mapping = {}
    for entry in (snapshot or {}).get("sources") or []:
        if not isinstance(entry, dict):
            continue
        candidate = entry.get("path")
        if not isinstance(candidate, str):
            aliases = entry.get("aliases") or []
            candidate = aliases[0] if aliases else None
        if not isinstance(candidate, str) or not Path(candidate).is_file():
            continue
        for key in (entry.get("sha256"), entry.get("video_id")):
            if isinstance(key, str) and key:
                mapping[key] = Path(candidate)
    return mapping


def build_review_data(staging_root, index, snapshot):
    staging_root = Path(staging_root)
    root_summary = read_staged_json(staging_root, "reports/summary.json")
    root_duplicates = read_staged_json(staging_root, "reports/duplicates.json")
    remaining_budget = PREVIEW_BUDGET_BYTES
    budget_exhausted = False
    remaining_video_budget = VIDEO_BUDGET_BYTES
    ffmpeg = ffmpeg_executable()
    video_paths = source_video_paths(snapshot)
    index_sources = index.get("sources") or []
    raw_source_documents = {}
    resolved_source_videos = {}
    original_videos = {}
    for source in index_sources:
        video_id = source["video_id"]
        raw_document = read_staged_json(
            staging_root, source["source_path"])
        raw_source_documents[video_id] = raw_document
        resolved = video_paths.get(video_id)
        if resolved is None:
            for alias in raw_document.get("aliases") or []:
                if isinstance(alias, str) and Path(alias).is_file():
                    resolved = Path(alias)
                    break
        resolved_source_videos[video_id] = resolved
        original_video = None
        if ffmpeg and resolved is not None and remaining_video_budget > 0:
            try:
                original_video = render_source_media(resolved)
            except Exception:
                original_video = None
            if original_video is not None:
                media_cost = len(original_video.get("src") or "")
                if media_cost <= remaining_video_budget:
                    remaining_video_budget -= media_cost
                else:
                    original_video = None
        original_videos[video_id] = original_video
    source_payloads = []
    payload_by_sequence = {}
    for source in index_sources:
        video_id = source["video_id"]
        raw_source_document = raw_source_documents[video_id]
        source_document = portable_source_document(raw_source_document)
        report_summary = read_staged_json(
            staging_root, source["reports"]["summary"])
        stage_reports = {}
        for stage_path in source["reports"].get("stages") or []:
            stage_name = Path(stage_path).stem
            stage_reports[stage_name] = read_staged_json(
                staging_root, stage_path)
        sequence_payloads = []
        for sequence in (row for row in index.get("sequences") or []
                         if row["video_id"] == video_id):
            validate_sequence_files(staging_root, sequence)
            trajectory = sequence_trajectory_summary(staging_root, sequence)
            previews = []
            preview_omitted = False
            preview_omitted_reason = None
            if not budget_exhausted:
                generated = render_sequence_previews(staging_root, sequence)
                generated_bytes = sum(
                    len(row["depth"]) + len(row.get("rgb", ""))
                    for row in generated)
                if generated_bytes <= remaining_budget:
                    previews = generated
                    remaining_budget -= generated_bytes
                else:
                    budget_exhausted = True
            if budget_exhausted and not previews:
                preview_omitted = True
                preview_omitted_reason = "page_size_budget"
            payload = {
                "sequence_id": sequence["sequence_id"],
                "video_id": sequence["video_id"],
                "relative_path": sequence["relative_path"],
                "source_frame_range": list(sequence["source_frame_range"]),
                "analysis_window_id": sequence["analysis_window_id"],
                "coordinate_domain": sequence["coordinate_domain"],
                "split": sequence["split"],
                "frames": sequence["frames"],
                "scale_status": sequence["scale_status"],
                "geometry_status": sequence.get("geometry_status"),
                "shot_start": sequence.get("shot_start"),
                "start_reason": sequence.get("start_reason"),
                "end_reason": sequence.get("end_reason"),
                "time_gap_threshold_seconds": sequence.get(
                    "time_gap_threshold_seconds"),
                "record_color": bool(sequence.get("record_color")),
                "intrinsics_source": sequence.get("intrinsics_source"),
                "native_intrinsics": bool(sequence.get("native_intrinsics")),
                "previews": previews,
                "preview_omitted": preview_omitted,
                "preview_omitted_reason": preview_omitted_reason,
                "media": None,
                "trajectory": trajectory,
            }
            payload_by_sequence[id(sequence)] = payload
            sequence_payloads.append(payload)
        source_payloads.append({
            "video_id": video_id,
            "name": source_display_name(source),
            "aliases": [portable_source_text(alias)
                        for alias in (source.get("aliases") or [])],
            "origin_name": portable_source_text(source.get("origin_name")),
            "split": source.get("split"),
            "status": source.get("status") or "unknown",
            "reasons": list(source.get("reasons") or []),
            "counts": dict(source.get("counts") or {}),
            "source": source_document,
            "report_summary": report_summary,
            "stage_reports": stage_reports,
            "original_video": original_videos.get(video_id),
            "sequences": sequence_payloads,
        })
    if ffmpeg:
        for sequence in index.get("sequences") or []:
            payload = payload_by_sequence.get(id(sequence))
            if payload is None or remaining_video_budget <= 0:
                continue
            resolved = resolved_source_videos.get(sequence["video_id"])
            if resolved is None:
                continue
            try:
                candidate_media = render_sequence_media(
                    resolved, staging_root, sequence, SEQUENCE_VIDEO_FPS)
            except Exception:
                candidate_media = None
            if candidate_media is None:
                continue
            media_cost = (len(candidate_media.get("rgb") or "")
                          + len(candidate_media.get("depth") or ""))
            if media_cost <= remaining_video_budget:
                payload["media"] = candidate_media
                remaining_video_budget -= media_cost
    counts = dict(index.get("counts") or {})
    return {
        "schema": REVIEW_PAGE_SCHEMA,
        "dataset_id": index["dataset_id"],
        "counts": counts,
        "processing_complete": bool(snapshot.get("processing_complete", False)),
        "sequence_available": bool(int(counts.get("sequences", 0) or 0) > 0),
        "training_eligible": False,
        "decisions_schema": REVIEW_DECISIONS_SCHEMA,
        "root_reports": {"summary": root_summary,
                         "duplicates": root_duplicates},
        "sources": source_payloads,
        "lineage": build_package_lineage(snapshot, index),
    }


def json_for_script(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)
    return (text.replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026"))


PAGE_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ZeroFoundry 数据集复核</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f6fb;
      --panel: #ffffff;
      --panel-soft: #f8fafd;
      --line: #dbe3ef;
      --line-strong: #b9c7da;
      --text: #182230;
      --muted: #5d6b7e;
      --accent: #2563eb;
      --accent-soft: #eaf1ff;
      --accent-line: #9bbdf5;
      --green: #15803d;
      --amber: #b45309;
      --red: #dc2626;
      --gray: #94a3b8;
      --space-1: 4px;
      --space-2: 8px;
      --space-3: 12px;
      --space-4: 16px;
      --rail-width: calc(100vw / 3);
    }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    html, body { margin: 0; background: var(--bg); color: var(--text);
      font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans SC", sans-serif; }
    body { min-height: 100vh; display: flex; flex-direction: column; }
    button, input, select, textarea { font: inherit; }
    button:focus-visible, input:focus-visible, select:focus-visible,
    textarea:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    h1, h2, h3 { margin: 0; }
    .hint { color: var(--muted); font-size: 13px; }
    .visually-hidden { position: absolute !important; width: 1px !important; height: 1px !important;
      padding: 0 !important; margin: -1px !important; overflow: hidden !important;
      clip: rect(0 0 0 0) !important; clip-path: inset(50%) !important;
      white-space: nowrap !important; border: 0 !important; }
    .placeholder { color: var(--muted); padding: var(--space-3); text-align: center; }
    .app-header { display: flex; align-items: center; padding: 10px 20px;
      border-bottom: 1px solid var(--line); background: var(--panel);
      box-shadow: 0 1px 2px rgba(15, 23, 42, .04); }
    .brand h1 { font-size: 21px; font-weight: 650; letter-spacing: .2px; line-height: 1.35; }
    main { flex: 1; min-height: 0; display: grid; grid-template-columns: 230px minmax(0, 1fr); }
    .source-nav { border-right: 1px solid var(--line); background: #fbfcfe;
      display: flex; flex-direction: column; min-width: 0; }
    .aside-head { padding: 14px; border-bottom: 1px solid var(--line);
      display: flex; flex-direction: column; gap: 10px; }
    .aside-head input, .aside-head select { width: 100%; padding: 9px 12px; border-radius: 9px;
      border: 1px solid var(--line); background: var(--panel); color: var(--text); font-size: 15px; }
    .search-box { position: relative; }
    .search-box input { padding-right: 44px; }
    .search-box button { position: absolute; right: 5px; top: 50%; transform: translateY(-50%);
      width: 34px; height: 34px; display: flex; align-items: center; justify-content: center;
      padding: 0; border: 1px solid transparent; border-radius: 8px; background: transparent;
      color: var(--muted); cursor: pointer; }
    .search-box button:hover { background: #eef2f7; color: var(--text); }
    #source-list { list-style: none; margin: 0; padding: 10px; display: flex; flex-direction: column;
      gap: 8px; }
    #source-list li { margin: 0; }
    .source-button { width: 100%; text-align: left; display: flex; flex-direction: column; gap: 4px;
      padding: 10px 12px; border-radius: 10px; border: 1px solid transparent; background: transparent;
      color: var(--text); cursor: pointer; }
    .source-button:hover { background: #f1f5fb; border-color: var(--line); }
    .source-button.active { background: var(--accent-soft); border-color: var(--accent-line); }
    .source-button .source-line { display: flex; align-items: center; gap: 8px; min-width: 0; }
    .source-button .source-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis;
      white-space: nowrap; font-size: 16px; font-weight: 550; }
    .source-button .source-status { flex: none; font-size: 12px; color: var(--muted); }
    .source-button .source-sub { display: block; color: var(--muted); font-size: 13px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; background: var(--gray); }
    .dot.succeeded, .dot.ok { background: var(--green); }
    .dot.needs_review, .dot.partial { background: var(--amber); }
    .dot.failed, .dot.blocked, .dot.rejected { background: var(--red); }
    .dot.unknown, .dot.not_executed { background: var(--gray); }
    .workspace { min-width: 0; padding: 4px 18px 2px; display: flex; flex-direction: column;
      gap: 4px; }
    .source-head { display: flex; flex-direction: column; gap: 6px; }
    .source-title-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; }
    .source-title-row h2 { flex: 0 0 auto; font-size: 21px; font-weight: 650; overflow-wrap: anywhere; }
    .source-title-row .sequence-bar { flex: 1 1 auto; min-width: 0; padding-bottom: 0; }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; min-width: 0;
      display: flex; flex-direction: column; overflow: hidden;
      box-shadow: 0 1px 2px rgba(15, 23, 42, .03); }
    .panel-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
      padding: 4px 12px; border-bottom: 1px solid var(--line); background: #fbfdff; }
    .panel-head h3 { flex: 1 1 auto; font-size: 14px; font-weight: 650; color: #475569;
      letter-spacing: .2px; }
    .panel-head button { flex: none; background: var(--panel); color: var(--text); border: 1px solid var(--line);
      border-radius: 8px; padding: 3px 9px; cursor: pointer; font-size: 13px; }
    .panel-head button:hover { border-color: var(--line-strong); background: #f8fafc; }
    .panel-head button:disabled { opacity: .45; cursor: default; }
    .panel .body { padding: 8px 12px; min-height: 0; }
    .review-layout { display: grid; grid-template-columns: minmax(0, 1fr) var(--rail-width);
      gap: 12px; align-items: stretch; }
    .original-column { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
    .video-body { display: flex; align-items: center; justify-content: center; min-height: 0;
      background: transparent; padding: 8px; }
    .original-panel .body.video-body { padding-top: 4px; padding-bottom: 4px; }
    .video-body video { display: block; width: 100%; height: auto; max-height: none;
      max-width: 100%; object-fit: contain; background: #000; border-radius: 6px; }
    .video-body .placeholder { color: var(--muted); }
    .video-facts { display: flex; flex-direction: column; gap: 8px; }
    .video-title { font-size: 14px; font-weight: 400; color: var(--text); line-height: 1.4;
      overflow-wrap: anywhere; }
    .video-tags { display: flex; flex-wrap: wrap; gap: 6px; }
    .video-tag { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px;
      border: 1px solid var(--line); border-radius: 999px; background: #f8fafc;
      font-size: 12px; color: #475569; }
    .video-tag .tag-label { color: var(--muted); }
    .video-tag strong { font-weight: 400; color: var(--text); }
    .sequence-panel > .panel-head { padding: 3px 12px; }
    .sequence-panel .body { padding-top: 2px; padding-bottom: 2px; }
    .sequence-bar { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 2px; scrollbar-width: none; }
    .sequence-bar::-webkit-scrollbar { display: none; }
    #sequence-detail { margin-top: 0; }
    .sequence-row { flex: none; margin: 0; }
    .sequence-button { display: inline-flex; align-items: center; padding: 2px 10px;
      border-radius: 999px; border: 1px solid var(--line); background: #f1f5f9;
      color: #475569; cursor: pointer; font-size: 13px; white-space: nowrap; }
    .sequence-button:hover { border-color: var(--line-strong); color: var(--text); }
    .sequence-button.active { font-weight: 600; box-shadow: 0 0 0 2px rgba(15, 23, 42, .2); }
    .sequence-button.marked-keep { border-color: var(--accent-line); background: var(--accent-soft);
      color: #1d4ed8; }
    .sequence-button.marked-pending { border-color: var(--line); background: #f1f5f9;
      color: #475569; }
    .sequence-button.marked-reject { border-color: #fca5a5; background: #fef2f2; color: #b91c1c; }
    .viewer-grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: 4px; }
    .sequence-rail { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px; min-width: 0; }
    .sequence-rail .panel { min-width: 0; }
    .media-panel .body { padding: 0 12px; }
    .trajectory-panel > .body { padding: 0 12px; }
    .media-title { position: absolute; top: 6px; left: 6px; z-index: 2; padding: 2px 8px;
      border-radius: 6px; background: rgba(255, 255, 255, .88); color: #334155;
      font-size: 12px; font-weight: 650; letter-spacing: .1px; pointer-events: none; }
    .canvas-wrap { position: relative; min-height: 0; background: #0f172a; border-radius: 8px; overflow: hidden;
      display: flex; align-items: center; justify-content: center; aspect-ratio: 16 / 9; }
    .canvas-wrap video { display: block; width: 100%; height: 100%; object-fit: contain; background: #000; }
    .canvas-wrap .placeholder { color: #cbd5e1; }
    .depth-legend { position: absolute; left: 6px; right: 6px; bottom: 4px; z-index: 2;
      display: flex; flex-direction: column; gap: 2px; padding: 3px 6px; border-radius: 6px;
      background: rgba(15, 23, 42, .62); color: #f8fafc; font-size: 10px; }
    .depth-gradient { height: 3px; border-radius: 2px;
      background: linear-gradient(90deg, rgb(0,0,0) 0%, rgb(20,40,120) 18.8%, rgb(0,180,220) 43.1%, rgb(80,210,80) 66.7%, rgb(240,210,40) 84.3%, rgb(230,50,30) 100%); }
    .depth-labels { display: grid; grid-template-columns: repeat(3, 1fr); }
    .depth-labels span:nth-child(1) { text-align: left; }
    .depth-labels span:nth-child(2) { text-align: center; }
    .depth-labels span:nth-child(3) { text-align: right; }
    .trajectory-canvas-wrap { aspect-ratio: auto; height: 500px; background: #e9edf2; }
    #trajectory-canvas { display: block; width: 100%; height: 100%; cursor: grab; }
    #trajectory-canvas:active { cursor: grabbing; }
    .trajectory-canvas-wrap .placeholder.overlay { position: absolute; inset: 0; display: flex; align-items: center;
      justify-content: center; background: rgba(233, 237, 242, .88); color: var(--muted); }
    .trajectory-tools { position: absolute; top: 6px; right: 6px; z-index: 2; display: flex;
      flex-direction: row; align-items: center; gap: 6px; }
    .legend { position: static; display: flex; flex-wrap: nowrap; align-items: center;
      gap: var(--space-1) var(--space-2); padding: 5px 10px; border: 1px solid var(--line);
      border-radius: 8px; background: rgba(255, 255, 255, .9); color: var(--muted);
      font-size: 12px; pointer-events: none; }
    #reset-view { background: var(--panel); color: var(--text); border: 1px solid var(--line);
      border-radius: 8px; padding: 4px 10px; cursor: pointer; font-size: 12px; }
    #reset-view:hover { border-color: var(--line-strong); background: #f8fafc; }
    .trajectory-readout { position: absolute; right: 8px; bottom: 8px; z-index: 2; width: 150px;
      display: flex; flex-direction: column; gap: 6px; font-size: 11px; line-height: 1.3;
      font-variant-numeric: tabular-nums; pointer-events: none; }
    .readout-card { padding: 7px 9px; border-radius: 10px; border: 1px solid rgba(203, 213, 225, .85);
      background: rgba(255, 255, 255, .9); box-shadow: 0 4px 14px rgba(15, 23, 42, .07);
      backdrop-filter: blur(6px); }
    .readout-label { display: flex; justify-content: space-between; align-items: center; gap: 8px;
      font-size: 9px; font-weight: 700; letter-spacing: .7px; color: #64748b; margin-bottom: 3px; }
    .readout-label span { font-weight: 500; letter-spacing: 0; color: #94a3b8; margin-left: auto; }
    .readout-row { display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
      padding: 1px 0; }
    .readout-row span { color: #94a3b8; font-size: 10px; font-weight: 700; width: 11px; }
    .readout-row strong { font-size: 11.5px; font-weight: 600; color: #1e293b; }
    .readout-speed strong { display: block; font-size: 11.5px; line-height: 1.3; font-weight: 600;
      color: #1e293b; text-align: right; margin-top: 0; }
    .legend span { display: inline-flex; align-items: center; gap: 4px; }
    .swatch { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
    .swatch.start { background: var(--green); }
    .swatch.end { background: var(--accent); }
    .swatch.current { background: #d97706; }
    .legend-time { width: 42px; height: 6px; border-radius: 3px;
      background: linear-gradient(90deg, hsl(210, 80%, 45%), hsl(0, 80%, 45%)); }
    .playback-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
      padding: 1px 8px; border: 1px solid var(--line);
      border-radius: 10px; background: var(--panel-soft); }
    .playback-bar button { background: var(--panel); color: var(--text); border: 1px solid var(--line);
      border-radius: 7px; padding: 1px 8px; cursor: pointer; font-size: 13px; }
    .playback-bar button:hover { border-color: var(--line-strong); background: #f8fafc; }
    .playback-bar button:disabled { opacity: .45; cursor: default; }
    .playback-bar button.active { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
    .playback-bar input[type=range] { flex: 1 1 80px; min-width: 80px; accent-color: var(--accent); }
    .counter { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums;
      min-width: 90px; text-align: right; }
    .generated-meta { padding: 4px 12px 2px; }
    .legacy-preview { margin-top: var(--space-3); }
    .frames { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: var(--space-3); }
    figure { margin: 0; }
    figcaption { color: var(--muted); font-size: 12px; margin-bottom: 4px; }
    .frames img { width: 100%; border: 1px solid var(--line); border-radius: 8px; background: #0f172a;
      image-rendering: pixelated; }
    .bottom-grid { display: grid; grid-template-columns: minmax(0, 1.8fr) minmax(300px, 1fr); gap: 16px; }
    .pipeline-steps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); align-items: stretch; gap: 10px; }
    .pipeline-step { min-width: 0; border: 1px solid var(--line); border-radius: 10px;
      background: var(--panel-soft); padding: 10px; display: flex; flex-direction: column; gap: 6px; }
    .pipeline-step .step-head { display: flex; align-items: center; gap: 6px; }
    .pipeline-step .step-title { font-weight: 650; font-size: 14px; white-space: nowrap; }
    .pipeline-step .step-key { color: var(--muted); font-size: 12px; padding-left: 15px; }
    .pipeline-step .step-detail { color: var(--muted); font-size: 13px; overflow-wrap: anywhere; }
    .pipeline-step.failed { border-color: #fca5a5; background: #fff7f7; }
    .pipeline-step.needs_review { border-color: #fcd34d; background: #fffdf5; }
    .technical-details { margin-top: var(--space-3); font-size: 13px; }
    .technical-details summary, .technical-panel summary { cursor: pointer; color: var(--muted); padding: var(--space-2) 0; }
    .technical-details pre, .technical-panel pre, .meta-raw { margin: var(--space-2) 0 0; padding: 10px; max-height: 280px;
      overflow: auto; background: var(--panel-soft); border: 1px solid var(--line); border-radius: 8px; font-size: 13px; }
    .meta-raw { white-space: pre-wrap; word-break: break-word; }
    .technical-panel { margin-top: 0; }
    .technical-panel > .body { padding: 0 var(--space-3) var(--space-3); }
    .technical-panel label { display: block; color: var(--muted); font-size: 13px; margin-bottom: var(--space-2); }
    .technical-panel select { display: block; margin-top: 4px; padding: 7px 10px; border: 1px solid var(--line);
      border-radius: 8px; background: var(--panel); color: var(--text); width: 100%; max-width: 320px; }
    .technical-panel h3 { font-size: 13px; color: var(--muted); margin-top: var(--space-3); }
    .buttons { display: flex; flex-wrap: wrap; gap: 6px; }
    .buttons button, .file-button { width: auto; cursor: pointer; padding: 4px 8px; border: 1px solid var(--line);
      border-radius: 8px; background: var(--panel); color: var(--text); font-size: 13px; }
    .buttons button:hover, .file-button:hover { border-color: var(--line-strong); background: #f8fafc; }
    .buttons button:disabled { opacity: .45; cursor: default; }
    .buttons button.active { border-color: var(--accent); color: var(--accent); font-weight: 600; background: var(--accent-soft); }
    .original-meta { padding: 8px 12px 4px; }
    .generated-panel .media-panel,
    .generated-panel .trajectory-panel { border: 0; border-radius: 0; background: transparent; box-shadow: none; }
    .generated-panel .media-panel .body { padding: 0 13px; }
    .generated-panel .trajectory-panel .body { padding: 0 13px; }
    .generated-panel .playback-bar { margin: 0 13px; }
    #review-panel { flex: 0 0 auto; display: flex; flex-direction: column; }
    #review-panel .review-body { flex: none; display: flex; flex-direction: column;
      justify-content: flex-start; align-items: stretch; gap: 7px; padding: 9px 12px 11px; }
    .review-choices { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; width: 100%; }
    .review-choices button { display: flex; flex-direction: column; align-items: center; justify-content: center;
      gap: 1px; padding: 6px 4px; border-radius: 9px; font-size: 13px; font-weight: 600; }
    .review-choices .choice-sub { font-size: 10px; font-weight: 400; color: var(--muted); }
    .review-choices button.active .choice-sub { color: var(--accent); }
    .review-actions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; width: 100%; }
    .review-actions button { padding: 6px 10px; border-radius: 9px; font-size: 13px; font-weight: 600; }
    .review-actions button.primary:not(:disabled) { background: var(--accent); border-color: var(--accent); color: #fff; }
    .review-actions button.primary:not(:disabled):hover { background: #1d4ed8; border-color: #1d4ed8; }
    .batch-action { width: 100%; padding: 6px 10px; border-radius: 9px; border: 1px solid var(--line);
      background: var(--panel); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; }
    .batch-action:disabled { opacity: .45; cursor: default; }
    .batch-action.primary:not(:disabled) { background: var(--accent); border-color: var(--accent); color: #fff; }
    .batch-action.primary:not(:disabled):hover { background: #1d4ed8; border-color: #1d4ed8; }
    .file-button { display: inline-block; margin: 0; }
    .file-button input { display: none; }
    .lineage-stage { padding: 5px 9px; margin-top: 4px; border: 1px solid var(--line); border-radius: 6px;
      font-size: 12px; color: var(--muted); overflow-wrap: anywhere; background: var(--panel-soft); }
    @media (max-width: 1180px) {
      .review-layout { grid-template-columns: 1fr; }
      .bottom-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 1100px) {
      main { grid-template-columns: 220px minmax(0, 1fr); }
    }
    @media (max-width: 720px) {
      main { grid-template-columns: 1fr; }
      .source-nav { border-right: 0; border-bottom: 1px solid var(--line); }
      #source-list { max-height: 220px; overflow: auto; }
      .workspace { padding: var(--space-2); }
      .sequence-rail { grid-template-columns: 1fr; }
      .pipeline-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .playback-bar .counter { text-align: left; }
      .trajectory-canvas-wrap { height: 320px; }
    }
  </style>
</head>
<body>
  <header class="app-header">
    <div class="brand">
      <h1>ZeroFoundry 数据集复核</h1>
      <span id="dataset-meta" hidden>正在读取内嵌数据…</span>
    </div>
  </header>
  <main>
    <aside class="source-nav">
      <div class="aside-head">
        <div class="search-box">
          <input id="source-search" type="search" placeholder="搜索视频名称" autocomplete="off">
          <button type="button" id="source-search-button" aria-label="搜索" title="搜索">
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" stroke-width="2"/><line x1="16.5" y1="16.5" x2="21" y2="21" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
          </button>
        </div>
        <label class="visually-hidden" for="source-search"></label>
        <select id="status-filter" class="visually-hidden" tabindex="-1" aria-hidden="true"><option value=""></option></select>
      </div>
      <ul id="source-list" class="sources"></ul>
    </aside>
    <section class="workspace">
      <div class="source-head">
        <div class="source-title-row">
          <h2 id="source-title">请选择来源视频</h2>
          <div id="sequence-list" class="sequence-bar"></div>
        </div>
        <div id="sequence-empty" class="placeholder" hidden>该来源没有可展示的片段</div>
      </div>
      <div class="review-layout">
        <section class="panel sequence-panel generated-panel">
          <div class="panel-head">
            <h3>生成数据</h3>
          </div>
          <div id="clip-meta" class="video-tags generated-meta" hidden>
            <span class="video-tag"><span class="tag-label">分辨率</span><strong id="clip-meta-size"></strong></span>
            <span class="video-tag"><span class="tag-label">帧率</span><strong id="clip-meta-fps"></strong></span>
            <span class="video-tag"><span class="tag-label">帧数</span><strong id="clip-meta-frames"></strong></span>
          </div>
          <div class="body">
            <section id="sequence-detail" hidden>
              <div class="viewer-grid">
                <div class="sequence-rail">
                  <section class="panel media-panel">
                    <div class="body">
                      <div class="canvas-wrap">
                        <div class="media-title">RGB Image</div>
                        <video id="rgb-video" muted playsinline preload="metadata" hidden></video>
                        <div id="rgb-placeholder" class="placeholder">未选择片段</div>
                      </div>
                    </div>
                  </section>
                  <section class="panel media-panel">
                    <div class="body">
                      <div class="canvas-wrap">
                        <div class="media-title">Depth Image</div>
                        <video id="depth-video" muted playsinline preload="metadata" hidden></video>
                        <div id="depth-placeholder" class="placeholder">未选择片段</div>
                        <div class="depth-legend">
                          <div class="depth-gradient"></div>
                          <div class="depth-labels">
                            <span id="depth-min-label">—</span>
                            <span id="depth-mid-label">—</span>
                            <span id="depth-max-label">—</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </section>
                </div>
                <section class="panel trajectory-panel">
                  <span id="trajectory-status" hidden></span>
                  <div class="body">
                    <div class="canvas-wrap trajectory-canvas-wrap">
                      <div class="media-title">3D Trajectory</div>
                      <canvas id="trajectory-canvas"></canvas>
                      <div id="trajectory-placeholder" class="placeholder overlay">选择片段后显示当前片段 3D 轨迹</div>
                      <div class="trajectory-tools">
                        <div class="legend" aria-label="3D 图例">
                          <span><i class="swatch start"></i>起点</span>
                          <span><i class="swatch end"></i>终点</span>
                          <span><i class="swatch current"></i>当前帧</span>
                        </div>
                        <button id="reset-view" type="button" title="按当前轨迹重新取景">重置视角</button>
                      </div>
                      <div id="trajectory-readout" class="trajectory-readout" aria-label="当前轨迹信息" hidden>
                        <div class="readout-card">
                          <div class="readout-label">POSITION <span>m</span></div>
                          <div class="readout-row"><span>X</span><strong id="readout-pos-x">—</strong></div>
                          <div class="readout-row"><span>Y</span><strong id="readout-pos-y">—</strong></div>
                          <div class="readout-row"><span>Z</span><strong id="readout-pos-z">—</strong></div>
                        </div>
                        <div class="readout-card readout-speed">
                          <div class="readout-label">SPEED <span>m/s</span></div>
                          <strong id="readout-speed">—</strong>
                        </div>
                      </div>
                    </div>
                  </div>
                </section>
                <div class="playback-bar" role="group" aria-label="片段播放控制">
                  <button id="playback-toggle" type="button" disabled>播放</button>
                  <button id="playback-loop" type="button" class="active" disabled aria-pressed="true">循环播放</button>
                  <button id="frame-previous" type="button" disabled>上一帧</button>
                  <button id="frame-next" type="button" disabled>下一帧</button>
                  <input id="frame-slider" type="range" min="0" max="0" value="0" disabled aria-label="片段帧时间轴">
                  <span id="frame-counter" class="counter">—</span>
                </div>
              </div>
              <div id="legacy-preview-panel" class="legacy-preview" hidden>
                <p id="preview-notice" class="hint"></p>
                <div id="preview-frames" class="frames"></div>
              </div>
            </section>
          </div>
        </section>
        <div class="original-column">
          <section class="panel original-panel">
            <div class="panel-head"><h3>原始视频</h3></div>
            <div class="original-meta"><div id="source-facts" class="video-facts"></div></div>
            <div class="body video-body">
              <video id="original-video" controls playsinline preload="auto" hidden></video>
              <div id="original-placeholder" class="placeholder">选择来源视频后显示原始视频</div>
            </div>
          </section>
          <section id="review-panel" class="panel review-panel">
            <div class="panel-head"><h3>人工复核</h3><span id="review-progress" class="hint"></span><span id="decision-status" hidden></span></div>
            <div class="body review-body">
              <div id="decision-buttons" class="buttons review-choices">
                <button type="button" data-decision="keep"><span class="choice-label">Accept</span><span class="choice-sub">保留片段</span></button>
                <button type="button" data-decision="pending"><span class="choice-label">TBD</span><span class="choice-sub">稍后决定</span></button>
                <button type="button" data-decision="reject"><span class="choice-label">Reject</span><span class="choice-sub">删除片段</span></button>
              </div>
              <div class="buttons review-actions">
                <button type="button" id="decision-confirm-yes" class="primary" disabled>确定</button>
                <button type="button" id="decision-confirm-no" disabled>取消</button>
              </div>
              <button type="button" id="batch-process" class="batch-action" disabled>开始处理</button>
            </div>
          </section>
        </div>
      </div>
      <div class="visually-hidden" aria-hidden="true">
        <section id="lineage-panel" class="panel lineage-panel">
          <div class="panel-head"><h3>处理流程（执行血缘）</h3><span id="lineage-brief" class="hint"></span></div>
          <div class="body">
            <div id="pipeline-steps" class="pipeline-steps"></div>
            <details class="technical-details">
              <summary>技术详情</summary>
              <p id="lineage-meta" class="hint"></p>
              <div id="lineage-stages"></div>
              <pre id="lineage-json">{}</pre>
            </details>
          </div>
        </section>
        <details class="panel technical-panel">
          <summary>技术详情：阶段报告 / 原始字段 / 轨迹摘要</summary>
          <div class="body">
            <label>阶段报告<select id="report-select"></select></label>
            <pre id="report-json">{}</pre>
            <h3>序列原始字段</h3>
            <p id="sequence-meta" class="meta-raw"></p>
            <h3>二维轨迹</h3>
            <div id="trajectory-svg" hidden></div>
            <pre id="trajectory-json">{}</pre>
            <h3>数据集报告</h3>
            <pre id="root-report-json">{}</pre>
          </div>
        </details>
      </div>
    </section>
  </main>
  <script id="review-data" type="application/json">__REVIEW_DATA__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("review-data").textContent);
    const STORAGE_KEY = "zero-foundry/review:" + DATA.dataset_id;
    const PROCESSED_KEY = "zero-foundry/review-processed:" + DATA.dataset_id;
    const state = {
      filter: "",
      status: "",
      sourceIndex: 0,
      sequenceIndex: 0,
      decisions: loadDecisions(),
      processed: loadProcessed(),
    };
    const REASON_LABELS = {
      quality_needs_review: "需人工复核",
      blur: "模糊",
      dark: "偏暗",
      flicker: "闪烁",
      freeze: "静止",
    };
    const QUALITY_REASONS = new Set([
      "quality_needs_review", "blur", "dark", "flicker", "freeze",
    ]);

    function isQualityReason(reason) {
      return QUALITY_REASONS.has(reason) || String(reason).startsWith("quality_");
    }
    const DECISION_LABELS = {keep: "Accept", pending: "TBD", reject: "Reject"};
    const STAGE_META = {
      register: {title: "接入与校验", fallback: "源视频已读取并通过校验"},
      quality: {title: "质量检查", fallback: "检查清晰度、曝光与闪烁等问题"},
      analysis: {title: "镜头切分", fallback: "按镜头和时长切分为片段"},
      vipe: {title: "3D 估计", fallback: "ViPE 估计相机轨迹、深度和内参"},
      export: {title: "导出数据集", fallback: "写出 sequence 数据与复核页面"},
    };
    const playback = {
      media: null,
      frames: 0,
      fps: 10,
      frame: 0,
      playing: false,
      raf: null,
      autoplay: false,
      loop: true,
      token: 0,
    };
    const trajectoryView = {
      canvas: null,
      ctx: null,
      positions: [],
      velocities: [],
      quaternions: null,
      fraction: 0,
      yaw: 0.75,
      pitch: 0.42,
      distance: 1,
      radius: 1,
      target: [0, 0, 0],
      bounds: null,
      pixelRatio: 1,
      dragging: false,
      lastX: 0,
      lastY: 0,
      fitted: false,
    };

    function loadDecisions() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return {};
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
        const clean = {};
        for (const record of Object.values(parsed)) {
          try {
            const valid = validateDecision(record);
            clean[decisionKey(valid.video_id, valid.sequence_id)] = valid;
          } catch (error) {
            // Drop malformed local records instead of breaking the page.
          }
        }
        return clean;
      } catch (error) {
        return {};
      }
    }

    function saveDecisions() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state.decisions));
        return true;
      } catch (error) {
        return false;
      }
    }

    function loadProcessed() {
      try {
        const raw = localStorage.getItem(PROCESSED_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed)
          ? parsed.filter((item) => typeof item === "string") : [];
      } catch (error) {
        return [];
      }
    }

    function saveProcessed() {
      try {
        localStorage.setItem(PROCESSED_KEY, JSON.stringify(state.processed));
        return true;
      } catch (error) {
        return false;
      }
    }

    function decisionKey(videoId, sequenceId) {
      return videoId + "::" + sequenceId;
    }

    function shortId(value, length = 10) {
      if (!value) return "—";
      const text = String(value);
      return text.length > length ? text.slice(0, length) + "…" : text;
    }

    function formatElapsed(seconds) {
      if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "";
      if (seconds < 60) return seconds.toFixed(1) + " 秒";
      if (seconds < 3600) return Math.round(seconds / 60) + " 分钟";
      const hours = Math.floor(seconds / 3600);
      const minutes = Math.round((seconds - hours * 3600) / 60);
      return hours + " 小时 " + minutes + " 分钟";
    }

    function formatBytes(bytes) {
      if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "";
      if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + " GB";
      if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
      return Math.round(bytes) + " B";
    }

    function statusClass(status) {
      return ["succeeded", "needs_review", "failed", "blocked", "rejected", "ok", "partial"]
        .includes(status) ? status : "unknown";
    }

    function renderMeta() {
      const counts = DATA.counts || {};
      document.getElementById("dataset-meta").textContent =
        DATA.dataset_id + " · videos " + (counts.videos ?? "?") +
        " · sequences " + (counts.sequences ?? "?") +
        " · frames " + (counts.frames ?? "?") +
        " · processing_complete=" + DATA.processing_complete +
        " · training_eligible=" + DATA.training_eligible;
      document.getElementById("root-report-json").textContent =
        JSON.stringify(DATA.root_reports || {}, null, 2);
    }

    function renderLineage() {
      const lineage = DATA.lineage || {};
      const stages = Array.isArray(lineage.stages) ? lineage.stages : [];
      const stageMap = Object.fromEntries(stages.map((row) => [row.stage, row]));
      const counts = DATA.counts || {};
      const summary = (DATA.root_reports || {}).summary || {};
      const sources = DATA.sources || [];
      const qualitySources = sources.filter((source) =>
        (source.reasons || []).some(isQualityReason));
      const reasonLabels = [...new Set(qualitySources.flatMap((source) =>
        (source.reasons || []).filter(isQualityReason)
          .map((reason) => REASON_LABELS[reason] || reason)))];
      const specificLabels = reasonLabels.filter((label) => label !== "需人工复核");
      const qualityText = qualitySources.length
        ? qualitySources.length + " 个视频有质量提示：" +
          (specificLabels.length ? specificLabels : reasonLabels).join("、")
        : "没有发现需要人工关注的质量问题";
      const qualityExecution = qualitySources.length
        ? "needs_review"
        : ((stageMap.quality || {}).execution || "succeeded");
      const exportExecution = DATA.processing_complete && DATA.sequence_available
        ? "succeeded" : "needs_review";
      const steps = [
        {key: "register", execution: (stageMap.register || {}).execution || "succeeded",
          detail: (counts.videos ?? sources.length) + " 个视频已接入并完成文件校验"},
        {key: "quality", execution: qualityExecution,
          detail: qualityText},
        {key: "analysis", execution: (stageMap.analysis || {}).execution || "succeeded",
          detail: "切分出 " + (counts.sequences ?? 0) + " 个连续片段"},
        {key: "vipe", execution: (stageMap.vipe || {}).execution || "succeeded",
          detail: "ViPE 为 " + (counts.sequences ?? 0) + " 个片段生成 3D 轨迹与深度"},
        {key: "export", execution: exportExecution,
          detail: "导出 " + DATA.dataset_id + "（" + (counts.frames ?? 0) + " 帧）"},
      ];
      const container = document.getElementById("pipeline-steps");
      container.replaceChildren();
      for (const step of steps) {
        const meta = STAGE_META[step.key] || {title: step.key, fallback: ""};
        const card = document.createElement("div");
        card.className = "pipeline-step " + statusClass(step.execution);
        const head = document.createElement("div");
        head.className = "step-head";
        const dot = document.createElement("span");
        dot.className = "dot " + statusClass(step.execution);
        const title = document.createElement("span");
        title.className = "step-title";
        title.textContent = meta.title;
        const key = document.createElement("span");
        key.className = "step-key";
        key.textContent = step.key;
        head.append(dot, title);
        const detail = document.createElement("div");
        detail.className = "step-detail";
        detail.textContent = step.detail || meta.fallback;
        card.append(head, key, detail);
        if (step.execution && !["succeeded", "ok"].includes(step.execution)) {
          const stage = stageMap[step.key] || {};
          const reason = stage.reason || stage.error_code;
          if (reason) detail.textContent += "（" + reason + "）";
        }
        container.append(card);
      }
      const elapsed = formatElapsed(summary.elapsed_seconds);
      const parts = [];
      if (elapsed) parts.push("耗时 " + elapsed);
      if (summary.data_bytes) parts.push("数据量 " + formatBytes(summary.data_bytes));
      if (lineage.run_id) parts.push("运行 " + shortId(lineage.run_id, 8));
      document.getElementById("lineage-brief").textContent = parts.join(" · ");
      const dataset = lineage.dataset || {};
      document.getElementById("lineage-meta").textContent =
        "Run " + (lineage.run_id || "未记录") +
        " · namespace " + (lineage.namespace || "未记录") +
        " · wire_namespace " + (lineage.wire_namespace || "未记录") +
        " · code " + (lineage.code_sha256 || "未记录") +
        " · execution " + (lineage.execution || "未记录") +
        " · dataset " + (dataset.dataset_id || "未记录");
      const stagesBox = document.getElementById("lineage-stages");
      stagesBox.replaceChildren();
      for (const stage of stages) {
        const row = document.createElement("div");
        row.className = "lineage-stage";
        const stageParts = [
          "阶段：" + stage.stage,
          "状态：" + (stage.execution || "not_executed"),
          "Run：" + (stage.run_id || "无记录"),
          "输入：" + (stage.input_dataset || "无记录"),
          "输出：" + (stage.output_dataset || "无记录"),
        ];
        if (stage.reason) stageParts.push("原因：" + stage.reason);
        if (stage.error_code) stageParts.push("错误码：" + stage.error_code);
        row.textContent = stageParts.join(" · ");
        stagesBox.append(row);
      }
      document.getElementById("lineage-json").textContent =
        JSON.stringify(lineage, null, 2);
    }

    function filteredSources() {
      const needle = state.filter.trim().toLowerCase();
      return (DATA.sources || []).filter((source) => {
        if (state.status && source.status !== state.status) return false;
        if (!needle) return true;
        return [source.name, source.video_id, source.status, ...(source.reasons || []), ...(source.aliases || [])]
          .join(" ").toLowerCase().includes(needle);
      });
    }

    function renderStatusFilter() {
      const select = document.getElementById("status-filter");
      while (select.options.length > 1) select.remove(1);
      const statuses = [...new Set((DATA.sources || []).map((source) => source.status))].sort();
      for (const status of statuses) select.append(new Option("", status));
    }

    function renderSources() {
      const list = document.getElementById("source-list");
      list.replaceChildren();
      const rows = filteredSources();
      for (const source of rows) {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "source-button" + (DATA.sources[state.sourceIndex] === source ? " active" : "");
        const line = document.createElement("span");
        line.className = "source-line";
        const name = document.createElement("span");
        name.className = "source-name";
        name.textContent = source.name;
        line.append(name);
        const showFailureStatus = !["succeeded", "needs_review", "ok", "partial"]
          .includes(source.status);
        if (showFailureStatus) {
          const status = document.createElement("span");
          status.className = "source-status";
          status.textContent = source.status || "unknown";
          line.append(status);
        }
        button.append(line);
        if ((source.aliases || []).length) {
          const aliases = document.createElement("span");
          aliases.hidden = true;
          aliases.textContent = "别名：" + source.aliases.join(", ");
          button.append(aliases);
        }
        const failureReasons = (source.reasons || []).filter((reason) =>
          !isQualityReason(reason));
        if (failureReasons.length) {
          const reasons = document.createElement("span");
          reasons.className = "source-sub";
          reasons.textContent = "原因：" + failureReasons.map((reason) =>
            REASON_LABELS[reason] || reason).join(", ");
          button.append(reasons);
        }
        button.addEventListener("click", () => {
          state.sourceIndex = DATA.sources.indexOf(source);
          state.sequenceIndex = 0;
          renderSources();
          renderSource();
        });
        item.append(button);
        list.append(item);
      }
    }

    function selectedSource() {
      return (DATA.sources || [])[state.sourceIndex] || null;
    }

    function sourceProcessed(source) {
      return Boolean(source && state.processed.includes(source.video_id));
    }

    function visibleSequences(source) {
      if (!source) return [];
      const sequences = source.sequences || [];
      if (!sourceProcessed(source)) return sequences;
      return sequences.filter((sequence) => {
        const decision = state.decisions[decisionKey(source.video_id, sequence.sequence_id)];
        return !decision || decision.decision !== "reject";
      });
    }

    function selectedSequence() {
      const source = selectedSource();
      if (!source) return null;
      const sequences = visibleSequences(source);
      return sequences[state.sequenceIndex] || null;
    }

    function currentDecision() {
      const source = selectedSource();
      const sequence = selectedSequence();
      if (!source || !sequence) return null;
      return state.decisions[decisionKey(source.video_id, sequence.sequence_id)] || null;
    }

    function renderReportOptions() {
      const source = selectedSource();
      const select = document.getElementById("report-select");
      select.replaceChildren();
      if (!source) return;
      select.append(new Option("summary", "summary"));
      for (const stage of Object.keys(source.stage_reports || {})) {
        select.append(new Option(stage, stage));
      }
      renderReport();
    }

    function renderReport() {
      const source = selectedSource();
      if (!source) return;
      const selected = document.getElementById("report-select").value || "summary";
      const payload = selected === "summary"
        ? source.report_summary
        : (source.stage_reports || {})[selected];
      document.getElementById("report-json").textContent =
        JSON.stringify(payload, null, 2);
    }

    function setVideoSource(video, src) {
      if (!src) {
        video.hidden = true;
        video.removeAttribute("src");
        delete video.dataset.loadedSrc;
        return false;
      }
      if (video.dataset.loadedSrc !== src) {
        video.dataset.loadedSrc = src;
        video.src = src;
        video.load();
      }
      video.hidden = false;
      return true;
    }

    function renderClipMeta(media) {
      const container = document.getElementById("clip-meta");
      if (!media) {
        container.hidden = true;
        document.getElementById("clip-meta-frames").textContent = "";
        document.getElementById("clip-meta-size").textContent = "";
        document.getElementById("clip-meta-fps").textContent = "";
        return;
      }
      document.getElementById("clip-meta-frames").textContent = media.frames + " frames";
      document.getElementById("clip-meta-size").textContent = media.width + "×" + media.height;
      document.getElementById("clip-meta-fps").textContent = media.fps + " fps";
      container.hidden = false;
    }

    function clearSequenceMedia() {
      stopPlayback();
      playback.media = null;
      playback.frames = 0;
      playback.frame = 0;
      playback.token += 1;
      for (const id of ["rgb-video", "depth-video"]) {
        const video = document.getElementById(id);
        video.pause();
        video.removeAttribute("src");
        delete video.dataset.loadedSrc;
        video.hidden = true;
        try { video.load(); } catch (error) {}
      }
      const slider = document.getElementById("frame-slider");
      slider.max = "0";
      slider.value = "0";
      slider.disabled = true;
      document.getElementById("playback-toggle").disabled = true;
      document.getElementById("playback-toggle").textContent = "播放";
      document.getElementById("frame-previous").disabled = true;
      document.getElementById("frame-next").disabled = true;
      document.getElementById("playback-loop").disabled = true;
      document.getElementById("frame-counter").textContent = "—";
      document.getElementById("trajectory-readout").hidden = true;
      renderClipMeta(null);
      document.getElementById("rgb-placeholder").hidden = false;
      document.getElementById("depth-placeholder").hidden = false;
      document.getElementById("depth-min-label").textContent = "—";
      document.getElementById("depth-mid-label").textContent = "—";
      document.getElementById("depth-max-label").textContent = "—";
    }

    function renderOriginalVideo(source) {
      const video = document.getElementById("original-video");
      const placeholder = document.getElementById("original-placeholder");
      const original = source && source.original_video;
      if (original && original.src) {
        if (video.dataset.loadedSrc !== original.src) {
          video.pause();
          video.dataset.loadedSrc = original.src;
          video.src = original.src;
          video.load();
        }
        video.hidden = false;
        placeholder.hidden = true;
      } else {
        video.pause();
        video.hidden = true;
        video.removeAttribute("src");
        delete video.dataset.loadedSrc;
        placeholder.hidden = false;
        placeholder.textContent = "当前来源没有可用的原始视频预览";
      }
    }

    function sourceMetadata(source) {
      if (!source) return {};
      if (source.source && source.source.source_metadata) return source.source.source_metadata;
      return source.source_metadata || {};
    }

    function renderSourceFacts(source) {
      const facts = document.getElementById("source-facts");
      facts.replaceChildren();
      if (!source) return;
      const meta = sourceMetadata(source);
      const title = document.createElement("div");
      title.className = "video-title";
      title.textContent = meta.title || source.name || "—";
      const tags = document.createElement("div");
      tags.className = "video-tags";
      const entries = [
        ["分辨率", meta.width && meta.height ? meta.width + "×" + meta.height : "—"],
        ["帧率", meta.fps ? meta.fps + " fps" : "—"],
        ["片段", visibleSequences(source).length + " clips"],
        ["帧数", (source.counts.frames ?? 0) + " frames"],
      ];
      for (const [label, value] of entries) {
        const tag = document.createElement("span");
        tag.className = "video-tag";
        const labelNode = document.createElement("span");
        labelNode.className = "tag-label";
        labelNode.textContent = label;
        const valueNode = document.createElement("strong");
        valueNode.textContent = value;
        tag.append(labelNode, valueNode);
        tags.append(tag);
      }
      facts.append(title, tags);
    }

    function renderSource() {
      const source = selectedSource();
      const detail = document.getElementById("sequence-detail");
      if (!source) {
        document.getElementById("source-title").textContent = "请选择来源视频";
        document.getElementById("sequence-list").replaceChildren();
        document.getElementById("sequence-empty").hidden = false;
        document.getElementById("sequence-empty").textContent = "请选择左侧来源视频";
        detail.hidden = true;
        clearSequenceMedia();
        renderSourceFacts(null);
        renderOriginalVideo(null);
        updateReviewProgress();
        return;
      }
      document.getElementById("source-title").textContent = source.name;
      renderOriginalVideo(source);
      renderSourceFacts(source);
      renderReportOptions();
      renderSequences();
    }

    function renderSequences() {
      const source = selectedSource();
      const list = document.getElementById("sequence-list");
      list.replaceChildren();
      const sequences = visibleSequences(source);
      if (state.sequenceIndex >= sequences.length) {
        state.sequenceIndex = Math.max(0, sequences.length - 1);
      }
      const empty = document.getElementById("sequence-empty");
      if (!source || !sequences.length) {
        empty.hidden = false;
        empty.textContent = source ? "该来源没有可展示的片段" : "请选择左侧来源视频";
        renderSequence();
        return;
      }
      empty.hidden = true;
      sequences.forEach((sequence, index) => {
        const row = document.createElement("div");
        row.className = "sequence-row";
        const button = document.createElement("button");
        button.type = "button";
        const marked = state.decisions[decisionKey(source.video_id, sequence.sequence_id)];
        button.className = "sequence-button" + (index === state.sequenceIndex ? " active" : "") +
          (marked ? " marked marked-" + marked.decision : "");
        button.textContent = "片段 " + (index + 1);
        button.title = sequence.sequence_id + " · " +
          (marked ? (DECISION_LABELS[marked.decision] || marked.decision) : "未标记");
        button.addEventListener("click", () => {
          state.sequenceIndex = index;
          renderSequences();
        });
        row.append(button);
        list.append(row);
      });
      renderSequence();
    }

    function renderLegacyPreviews(sequence) {
      const container = document.getElementById("preview-frames");
      container.replaceChildren();
      for (const preview of sequence.previews || []) {
        for (const kind of ["rgb", "depth"]) {
          if (!preview[kind]) continue;
          const figure = document.createElement("figure");
          const caption = document.createElement("figcaption");
          caption.textContent = "帧 " + preview.frame_index + " · " + (kind === "depth" ? "深度" : "RGB");
          const image = document.createElement("img");
          image.alt = caption.textContent;
          image.src = preview[kind];
          figure.append(caption, image);
          container.append(figure);
        }
      }
    }

    function renderSequence() {
      const source = selectedSource();
      const sequence = selectedSequence();
      const detail = document.getElementById("sequence-detail");
      if (!source || !sequence) {
        detail.hidden = true;
        clearSequenceMedia();
        pendingDecision = null;
        document.getElementById("decision-status").textContent = "当前意见：未记录";
        updateDecisionActions();
        return;
      }
      detail.hidden = false;
      document.getElementById("sequence-meta").textContent =
        "来源 " + source.name + " · " + sequence.frames + " 帧 · split=" + sequence.split +
        " · " + sequence.analysis_window_id + " · " + sequence.coordinate_domain +
        " · scale=" + sequence.scale_status + " · geometry=" + (sequence.geometry_status ?? "null") +
        " · record_color=" + sequence.record_color +
        " · start_reason=" + (sequence.start_reason ?? "null") +
        " · end_reason=" + (sequence.end_reason ?? "null");
      renderLegacyPreviews(sequence);
      renderSequenceMedia(sequence);
      renderSequenceTrajectory(sequence);
      renderDecisionFields();
    }

    function renderSequenceMedia(sequence) {
      clearSequenceMedia();
      const media = sequence.media;
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      const legacyPanel = document.getElementById("legacy-preview-panel");
      const legacyNotice = document.getElementById("preview-notice");
      const hasPreviews = Boolean(sequence.previews && sequence.previews.length);
      if (media && media.rgb && media.depth) {
        setVideoSource(rgbVideo, media.rgb);
        setVideoSource(depthVideo, media.depth);
        document.getElementById("rgb-placeholder").hidden = true;
        document.getElementById("depth-placeholder").hidden = true;
        renderClipMeta(media);
        const low = typeof media.depth_min === "number" ? media.depth_min : 0;
        const high = typeof media.depth_max === "number" ? media.depth_max : 1;
        const mid = (low + high) / 2;
        document.getElementById("depth-min-label").textContent = low.toFixed(1) + " m";
        document.getElementById("depth-mid-label").textContent = mid.toFixed(1) + " m";
        document.getElementById("depth-max-label").textContent = high.toFixed(1) + " m";
        legacyPanel.hidden = true;
        playback.media = media;
        playback.frames = media.frames;
        playback.fps = media.fps || 10;
        playback.frame = 0;
        playback.autoplay = true;
        playback.token += 1;
        const slider = document.getElementById("frame-slider");
        slider.max = String(Math.max(0, media.frames - 1));
        slider.value = "0";
        slider.disabled = media.frames < 2;
        document.getElementById("playback-toggle").disabled = media.frames < 2;
        document.getElementById("frame-previous").disabled = true;
        document.getElementById("frame-next").disabled = media.frames < 2;
        document.getElementById("playback-loop").disabled = media.frames < 2;
        updateLoopButton();
        document.getElementById("frame-counter").textContent = "1/" + media.frames + " frames";
        updateTrajectoryMarker(0);
      } else {
        rgbVideo.hidden = true;
        depthVideo.hidden = true;
        const message = hasPreviews
          ? "当前片段没有视频预览，使用抽样帧展示"
          : "当前片段没有可用的 RGB / 深度预览";
        document.getElementById("rgb-placeholder").textContent = message;
        document.getElementById("depth-placeholder").textContent = message;
        document.getElementById("rgb-placeholder").hidden = false;
        document.getElementById("depth-placeholder").hidden = false;
        renderClipMeta(null);
        document.getElementById("playback-loop").disabled = true;
        legacyPanel.hidden = !hasPreviews;
        legacyNotice.textContent = sequence.preview_omitted
          ? "预览已省略（页面体积预算）"
          : (hasPreviews ? "当前片段无视频预览，以下为首、中、尾抽样帧。" : "");
      }
    }

    function renderSequenceTrajectory(sequence) {
      const trajectory = sequence.trajectory || {};
      const positions = Array.isArray(trajectory.positions) ? trajectory.positions : [];
      trajectoryView.positions = positions;
      trajectoryView.velocities = Array.isArray(trajectory.velocities) ? trajectory.velocities : [];
      trajectoryView.quaternions = Array.isArray(trajectory.quaternions) ? trajectory.quaternions : null;
      trajectoryView.fraction = 0;
      trajectoryView.fitted = false;
      document.getElementById("trajectory-status").textContent =
        "当前片段 · " + (trajectory.frames ?? positions.length) +
        " 帧 · 位移 " +
        (typeof trajectory.displacement === "number" ? trajectory.displacement.toFixed(1) : "—") +
        (trajectory.intrinsics_available ? " · 内参可用" : " · 内参不可用");
      document.getElementById("trajectory-svg").innerHTML = trajectory.svg || "";
      const summary = Object.assign({}, trajectory);
      delete summary.svg;
      delete summary.positions;
      delete summary.quaternions;
      document.getElementById("trajectory-json").textContent = JSON.stringify(summary, null, 2);
      const placeholder = document.getElementById("trajectory-placeholder");
      if (!positions.length) {
        placeholder.hidden = false;
        placeholder.textContent = "该片段没有可展示的 3D 轨迹";
        document.getElementById("trajectory-readout").hidden = true;
        drawTrajectory();
        return;
      }
      placeholder.hidden = true;
      fitTrajectory();
      updateTrajectoryMarker(0);
    }

    let pendingDecision = null;

    function updateDecisionActions() {
      const decision = currentDecision();
      document.getElementById("decision-status").textContent =
        decision ? "当前意见：" + (DECISION_LABELS[decision.decision] || decision.decision) : "当前意见：未记录";
      for (const button of document.querySelectorAll("[data-decision]")) {
        button.classList.toggle("active", Boolean(pendingDecision && pendingDecision === button.dataset.decision));
      }
      document.getElementById("decision-confirm-yes").disabled = !pendingDecision;
      document.getElementById("decision-confirm-no").disabled = !pendingDecision;
      updateReviewProgress();
    }

    function updateReviewProgress() {
      const source = selectedSource();
      const progress = document.getElementById("review-progress");
      const batch = document.getElementById("batch-process");
      if (!source) {
        progress.textContent = "";
        batch.disabled = true;
        batch.textContent = "开始处理";
        batch.classList.remove("primary");
        return;
      }
      const allSequences = source.sequences || [];
      const markedCount = allSequences.filter((sequence) =>
        state.decisions[decisionKey(source.video_id, sequence.sequence_id)]).length;
      const allResolved = allSequences.length > 0 && allSequences.every((sequence) => {
        const decision = state.decisions[decisionKey(source.video_id, sequence.sequence_id)];
        return decision && (decision.decision === "keep" || decision.decision === "reject");
      });
      const processed = sourceProcessed(source);
      progress.textContent = "已标记 " + markedCount + " / " + allSequences.length;
      batch.disabled = !allResolved || processed;
      batch.textContent = processed ? "已处理" : "开始处理";
      batch.classList.toggle("primary", allResolved && !processed);
    }

    function renderDecisionFields() {
      const decision = currentDecision();
      pendingDecision = decision ? decision.decision : null;
      updateDecisionActions();
    }

    function selectDecision(decision) {
      pendingDecision = decision;
      updateDecisionActions();
    }

    function cancelDecisionSelection() {
      const decision = currentDecision();
      pendingDecision = decision ? decision.decision : null;
      updateDecisionActions();
    }

    function confirmDecisionSelection() {
      if (!pendingDecision) return;
      recordDecision(pendingDecision);
    }

    function recordDecision(decision) {
      const source = selectedSource();
      const sequence = selectedSequence();
      if (!source || !sequence) return;
      pendingDecision = decision;
      state.decisions[decisionKey(source.video_id, sequence.sequence_id)] = {
        video_id: source.video_id,
        sequence_id: sequence.sequence_id,
        decision,
        reviewer: "",
        comment: "",
      };
      saveDecisions();
      const sequences = visibleSequences(source);
      const currentIndex = sequences.findIndex((row) => row.sequence_id === sequence.sequence_id);
      const willDisappear = decision === "reject" && sourceProcessed(source);
      if (!willDisappear && currentIndex >= 0 && currentIndex + 1 < sequences.length) {
        state.sequenceIndex = currentIndex + 1;
      } else if (!willDisappear && currentIndex >= 0) {
        state.sequenceIndex = Math.max(0, Math.min(state.sequenceIndex, sequences.length - 1));
      }
      pendingDecision = null;
      renderSourceFacts(selectedSource());
      renderSequences();
    }

    function processDecisions() {
      const source = selectedSource();
      if (!source) return;
      const allSequences = source.sequences || [];
      const allResolved = allSequences.length > 0 && allSequences.every((sequence) => {
        const decision = state.decisions[decisionKey(source.video_id, sequence.sequence_id)];
        return decision && (decision.decision === "keep" || decision.decision === "reject");
      });
      if (!allResolved || sourceProcessed(source)) return;
      state.processed = [...state.processed, source.video_id];
      saveProcessed();
      pendingDecision = null;
      renderSourceFacts(selectedSource());
      renderSequences();
    }

    function validateDecision(record) {
      if (!record || typeof record !== "object") throw new Error("invalid_decision_record");
      const source = (DATA.sources || []).find((row) => row.video_id === record.video_id);
      if (!source) throw new Error("unknown_video_id");
      const sequence = (source.sequences || []).find((row) => row.sequence_id === record.sequence_id);
      if (!sequence) throw new Error("unknown_sequence_id");
      if (!["keep", "reject", "pending"].includes(record.decision)) throw new Error("invalid_decision");
      if (typeof record.reviewer !== "string" || typeof record.comment !== "string") {
        throw new Error("invalid_decision_text");
      }
      return {
        video_id: record.video_id,
        sequence_id: record.sequence_id,
        decision: record.decision,
        reviewer: record.reviewer,
        comment: record.comment,
      };
    }

    function stopPlayback() {
      if (playback.raf !== null) {
        cancelAnimationFrame(playback.raf);
        playback.raf = null;
      }
      playback.playing = false;
      const toggle = document.getElementById("playback-toggle");
      if (toggle) toggle.textContent = "播放";
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      if (rgbVideo) rgbVideo.pause();
      if (depthVideo) depthVideo.pause();
    }

    function updatePlaybackControls(frame) {
      const slider = document.getElementById("frame-slider");
      const counter = document.getElementById("frame-counter");
      if (!playback.frames) {
        slider.disabled = true;
        document.getElementById("playback-toggle").disabled = true;
        document.getElementById("frame-previous").disabled = true;
        document.getElementById("frame-next").disabled = true;
        counter.textContent = "—";
        return;
      }
      const clamped = Math.max(0, Math.min(playback.frames - 1, frame));
      playback.frame = clamped;
      slider.max = String(Math.max(0, playback.frames - 1));
      slider.value = String(clamped);
      slider.disabled = playback.frames < 2;
      document.getElementById("playback-toggle").disabled = playback.frames < 2;
      document.getElementById("frame-previous").disabled = clamped <= 0;
      document.getElementById("frame-next").disabled = clamped >= playback.frames - 1;
      counter.textContent = (clamped + 1) + "/" + playback.frames + " frames";
      updateTrajectoryMarker(playback.frames > 1 ? clamped / (playback.frames - 1) : 0);
    }

    function setMediaFrame(frame) {
      if (!playback.media) return;
      const clamped = Math.max(0, Math.min(playback.frames - 1, Math.round(frame)));
      const target = clamped / playback.fps;
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      try { rgbVideo.currentTime = target; } catch (error) {}
      try { depthVideo.currentTime = target; } catch (error) {}
      updatePlaybackControls(clamped);
    }

    function playbackTick() {
      if (!playback.media || !playback.playing) return;
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      const time = rgbVideo.currentTime;
      const frame = Math.min(playback.frames - 1, Math.round(time * playback.fps));
      if (Math.abs(depthVideo.currentTime - time) > 0.06) {
        try { depthVideo.currentTime = time; } catch (error) {}
      }
      updatePlaybackControls(frame);
      if (rgbVideo.ended || frame >= playback.frames - 1) {
        if (playback.loop) {
          setMediaFrame(0);
          try { rgbVideo.currentTime = 0; } catch (error) {}
          try { depthVideo.currentTime = 0; } catch (error) {}
          const p1 = rgbVideo.play();
          const p2 = depthVideo.play();
          if (p1 && p1.catch) p1.catch(() => {});
          if (p2 && p2.catch) p2.catch(() => {});
          playback.raf = requestAnimationFrame(playbackTick);
          return;
        }
        stopPlayback();
        return;
      }
      playback.raf = requestAnimationFrame(playbackTick);
    }

    function startPlayback() {
      if (!playback.media || playback.playing || playback.frames < 2) return;
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      if (playback.frame >= playback.frames - 1) setMediaFrame(0);
      playback.playing = true;
      document.getElementById("playback-toggle").textContent = "暂停";
      const start = () => {
        const p1 = rgbVideo.play();
        const p2 = depthVideo.play();
        if (p1 && p1.catch) p1.catch(() => {});
        if (p2 && p2.catch) p2.catch(() => {});
        playbackTick();
      };
      start();
    }

    function togglePlayback() {
      if (playback.playing) stopPlayback();
      else startPlayback();
    }

    function updateLoopButton() {
      const button = document.getElementById("playback-loop");
      button.classList.toggle("active", playback.loop);
      button.setAttribute("aria-pressed", String(playback.loop));
    }

    function togglePlaybackLoop() {
      playback.loop = !playback.loop;
      updateLoopButton();
    }

    function stepFrame(delta) {
      if (!playback.media) return;
      stopPlayback();
      setMediaFrame(playback.frame + delta);
    }

    function initTrajectoryCanvas() {
      const canvas = document.getElementById("trajectory-canvas");
      trajectoryView.canvas = canvas;
      trajectoryView.ctx = canvas.getContext("2d");
      const resize = () => {
        const rect = canvas.getBoundingClientRect();
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        trajectoryView.pixelRatio = ratio;
        const width = Math.max(1, Math.round(rect.width * ratio));
        const height = Math.max(1, Math.round(rect.height * ratio));
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        drawTrajectory();
      };
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(resize).observe(canvas);
      } else {
        window.addEventListener("resize", resize);
      }
      canvas.addEventListener("pointerdown", (event) => {
        trajectoryView.dragging = true;
        trajectoryView.lastX = event.clientX;
        trajectoryView.lastY = event.clientY;
        if (canvas.setPointerCapture) canvas.setPointerCapture(event.pointerId);
      });
      canvas.addEventListener("pointermove", (event) => {
        if (!trajectoryView.dragging) return;
        const dx = event.clientX - trajectoryView.lastX;
        const dy = event.clientY - trajectoryView.lastY;
        trajectoryView.lastX = event.clientX;
        trajectoryView.lastY = event.clientY;
        trajectoryView.yaw -= dx * 0.008;
        trajectoryView.pitch = Math.max(-1.35, Math.min(1.35, trajectoryView.pitch + dy * 0.008));
        drawTrajectory();
      });
      const endDrag = () => { trajectoryView.dragging = false; };
      canvas.addEventListener("pointerup", endDrag);
      canvas.addEventListener("pointercancel", endDrag);
      canvas.addEventListener("wheel", (event) => {
        event.preventDefault();
        const factor = Math.exp(event.deltaY * 0.001);
        trajectoryView.distance = Math.max(trajectoryView.radius * 0.2,
          Math.min(trajectoryView.radius * 20, trajectoryView.distance * factor));
        drawTrajectory();
      }, {passive: false});
      canvas.addEventListener("dblclick", () => {
        fitTrajectory();
        drawTrajectory();
      });
      document.getElementById("reset-view").addEventListener("click", () => {
        fitTrajectory();
        drawTrajectory();
      });
      resize();
    }

    function fitTrajectory() {
      const positions = trajectoryView.positions;
      if (!positions.length) {
        trajectoryView.fitted = true;
        return;
      }
      let minX = Infinity, maxX = -Infinity;
      let minY = Infinity, maxY = -Infinity;
      let minZ = Infinity, maxZ = -Infinity;
      for (const point of positions) {
        minX = Math.min(minX, point[0]); maxX = Math.max(maxX, point[0]);
        minY = Math.min(minY, point[1]); maxY = Math.max(maxY, point[1]);
        minZ = Math.min(minZ, point[2]); maxZ = Math.max(maxZ, point[2]);
      }
      const center = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
      const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
      const radius = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) / 2, 1e-3);
      trajectoryView.target = center;
      trajectoryView.radius = radius;
      trajectoryView.bounds = {
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
      };
      trajectoryView.yaw = 0.75;
      trajectoryView.pitch = 0.42;
      trajectoryView.distance = radius * 2.6;
      trajectoryView.fitted = true;
    }

    function trajectoryBounds(positions) {
      let minX = Infinity, maxX = -Infinity;
      let minY = Infinity, maxY = -Infinity;
      let minZ = Infinity, maxZ = -Infinity;
      for (const point of positions) {
        minX = Math.min(minX, point[0]); maxX = Math.max(maxX, point[0]);
        minY = Math.min(minY, point[1]); maxY = Math.max(maxY, point[1]);
        minZ = Math.min(minZ, point[2]); maxZ = Math.max(maxZ, point[2]);
      }
      return {
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
      };
    }

    function niceAxisStep(span) {
      if (!Number.isFinite(span) || span <= 0) return 1;
      const raw = span / 4;
      const power = Math.pow(10, Math.floor(Math.log10(raw)));
      const fraction = raw / power;
      const nice = fraction <= 1 ? 1 : (fraction <= 2 ? 2 : (fraction <= 5 ? 5 : 10));
      return nice * power;
    }

    function axisTickValues(minimum, maximum) {
      const span = maximum - minimum;
      if (!Number.isFinite(span) || span <= 1e-9) return [minimum];
      const step = niceAxisStep(span);
      const first = Math.ceil(minimum / step - 1e-9) * step;
      const values = [];
      for (let value = first;
           value <= maximum + step * 1e-9 && values.length < 12;
           value += step) {
        values.push(Number(value.toFixed(9)));
      }
      return values.length ? values : [minimum];
    }

    function formatAxisTick(value) {
      if (!Number.isFinite(value)) return "";
      const normalized = Math.abs(value) < 1e-9 ? 0 : value;
      const magnitude = Math.abs(normalized);
      const digits = magnitude >= 10 ? 0 : (magnitude >= 1 ? 1 : 2);
      return normalized.toFixed(digits)
        .replace(/\.0+$/, "")
        .replace(/(\.\d*?)0+$/, "$1");
    }

    function formatReadoutNumber(value, digits = 2) {
      if (typeof value !== "number" || !Number.isFinite(value)) return "—";
      const threshold = 0.5 * Math.pow(10, -digits);
      const normalized = Math.abs(value) < threshold ? 0 : value;
      return normalized.toFixed(digits);
    }

    function interpolateVector(vectors, sample) {
      const count = vectors.length;
      if (!count) return [0, 0, 0];
      const index = Math.max(0, Math.min(count - 1, Math.floor(sample)));
      const next = Math.min(count - 1, index + 1);
      const ratio = Math.max(0, Math.min(1, sample - index));
      const a = vectors[index] || [0, 0, 0];
      const b = vectors[next] || a;
      return [0, 1, 2].map((axis) => {
        const first = Number(a[axis]);
        const second = Number(b[axis]);
        const start = Number.isFinite(first) ? first : 0;
        const end = Number.isFinite(second) ? second : start;
        return start + (end - start) * ratio;
      });
    }

    function updateTrajectoryReadout() {
      const readout = document.getElementById("trajectory-readout");
      if (!readout) return;
      const positions = trajectoryView.positions;
      if (!positions.length) {
        readout.hidden = true;
        return;
      }
      readout.hidden = false;
      const sample = trajectoryView.fraction * (positions.length - 1);
      const position = interpolateVector(positions, sample);
      const velocities = trajectoryView.velocities.length === positions.length
        ? trajectoryView.velocities
        : positions.map(() => [0, 0, 0]);
      const velocity = interpolateVector(velocities, sample);
      const speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
      document.getElementById("readout-pos-x").textContent = formatReadoutNumber(position[0]);
      document.getElementById("readout-pos-y").textContent = formatReadoutNumber(-position[1]);
      document.getElementById("readout-pos-z").textContent = formatReadoutNumber(position[2]);
      document.getElementById("readout-speed").textContent = formatReadoutNumber(speed);
    }

    function updateTrajectoryMarker(fraction) {
      trajectoryView.fraction = Math.max(0, Math.min(1, Number(fraction) || 0));
      updateTrajectoryReadout();
      drawTrajectory();
    }

    function rotateByQuaternion(vector, quat) {
      const [w, x, y, z] = quat;
      const vx = vector[0], vy = vector[1], vz = vector[2];
      const tx = 2 * (y * vz - z * vy);
      const ty = 2 * (z * vx - x * vz);
      const tz = 2 * (x * vy - y * vx);
      return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
      ];
    }

    function drawTrajectory() {
      const canvas = trajectoryView.canvas;
      const ctx = trajectoryView.ctx;
      if (!canvas || !ctx) return;
      const width = canvas.width;
      const height = canvas.height;
      ctx.clearRect(0, 0, width, height);
      const positions = trajectoryView.positions;
      if (!positions.length) return;
      const target = trajectoryView.target;
      const distance = trajectoryView.distance;
      const cosPitch = Math.cos(trajectoryView.pitch);
      const sinPitch = Math.sin(trajectoryView.pitch);
      const cosYaw = Math.cos(trajectoryView.yaw);
      const sinYaw = Math.sin(trajectoryView.yaw);
      const camera = [
        target[0] + distance * cosPitch * cosYaw,
        target[1] - distance * sinPitch,
        target[2] + distance * cosPitch * sinYaw,
      ];
      const normalize = (v) => {
        const length = Math.hypot(v[0], v[1], v[2]) || 1;
        return [v[0] / length, v[1] / length, v[2] / length];
      };
      const cross = (a, b) => [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
      ];
      const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const upWorld = [0, -1, 0];
      const zAxis = normalize([camera[0] - target[0], camera[1] - target[1], camera[2] - target[2]]);
      let xAxis = cross(upWorld, zAxis);
      if (Math.hypot(xAxis[0], xAxis[1], xAxis[2]) < 1e-5) {
        xAxis = [1, 0, 0];
      }
      xAxis = normalize(xAxis);
      const yAxis = cross(zAxis, xAxis);
      const focal = (height / 2) / Math.tan(50 * Math.PI / 360);
      const centerX = width / 2;
      const centerY = height / 2;
      const project = (point) => {
        const d = [point[0] - camera[0], point[1] - camera[1], point[2] - camera[2]];
        const vx = dot(d, xAxis);
        const vy = dot(d, yAxis);
        const vz = dot(d, zAxis);
        const forward = -vz;
        if (forward <= 1e-4) return null;
        return [centerX + vx / forward * focal, centerY - vy / forward * focal, forward];
      };
      const drawSegment = (a, b, color, lineWidth = 1) => {
        const pa = project(a);
        const pb = project(b);
        if (!pa || !pb) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      };
      const radius = trajectoryView.radius;
      const ratio = trajectoryView.pixelRatio || 1;
      const bounds = trajectoryView.bounds || trajectoryBounds(positions);
      const boundsMin = bounds.min;
      const boundsMax = bounds.max;
      const gridY = 0;
      const gridHalf = Math.max(radius * 1.4, 1e-3);
      const gridCenter = [target[0], gridY, target[2]];
      ctx.globalAlpha = 0.45;
      for (let index = -5; index <= 5; index += 1) {
        const offset = gridHalf * index / 5;
        const lineColor = index === 0 ? "#aebccf" : "#d5dde8";
        drawSegment([gridCenter[0] + offset, gridY, gridCenter[2] - gridHalf],
          [gridCenter[0] + offset, gridY, gridCenter[2] + gridHalf], lineColor, 1);
        drawSegment([gridCenter[0] - gridHalf, gridY, gridCenter[2] + offset],
          [gridCenter[0] + gridHalf, gridY, gridCenter[2] + offset], lineColor, 1);
      }
      ctx.globalAlpha = 1;
      const axisLineWidth = 1.6 * ratio;
      const tickLineWidth = 1.1 * ratio;
      const tickLength = Math.max(radius * 0.05, 1e-3);
      const axisExtension = Math.max(radius * 0.2, 1e-3);
      const fontPx = Math.round(12 * ratio);
      const axisColors = {x: "#dc2626", y: "#16a34a", z: "#2563eb"};
      const axisLabels = [];
      const tickCandidates = {x: [], y: [], z: []};
      const queueAxisLabel = (point, text, color, offsetX, offsetY, bold = false) => {
        const projectedPoint = project(point);
        if (!projectedPoint) return;
        axisLabels.push({
          x: projectedPoint[0] + offsetX,
          y: projectedPoint[1] + offsetY,
          text,
          color,
          bold,
        });
      };
      const addTickCandidate = (axis, point, text, color, offsetX, offsetY) => {
        tickCandidates[axis].push({point, text, color, offsetX, offsetY});
      };
      const xMin = Math.min(boundsMin[0], 0);
      const xMax = Math.max(boundsMax[0], 0);
      const rawYMin = Math.min(boundsMin[1], 0);
      const rawYMax = Math.max(boundsMax[1], 0);
      const yMin = -rawYMax;
      const yMax = -rawYMin;
      const zMin = Math.min(boundsMin[2], 0);
      const zMax = Math.max(boundsMax[2], 0);
      drawSegment([xMin - axisExtension, 0, 0], [xMax + axisExtension, 0, 0],
        axisColors.x, axisLineWidth);
      for (const value of axisTickValues(xMin, xMax)) {
        const point = [value, 0, 0];
        drawSegment(point, [value, -tickLength, 0], axisColors.x, tickLineWidth);
        if (Math.abs(value) > 1e-9) {
          addTickCandidate("x", point, formatAxisTick(value), axisColors.x,
            0, fontPx + 4 * ratio);
        }
      }
      queueAxisLabel([xMax + axisExtension, 0, 0], "X (m)",
        axisColors.x, 0, -fontPx * 1.1, true);
      drawSegment([0, 0, zMin - axisExtension], [0, 0, zMax + axisExtension],
        axisColors.z, axisLineWidth);
      for (const value of axisTickValues(zMin, zMax)) {
        const point = [0, 0, value];
        drawSegment(point, [0, -tickLength, value], axisColors.z, tickLineWidth);
        if (Math.abs(value) > 1e-9) {
          addTickCandidate("z", point, formatAxisTick(value), axisColors.z,
            6 * ratio, -fontPx * 0.5);
        }
      }
      queueAxisLabel([0, 0, zMax + axisExtension], "Z (m)",
        axisColors.z, 4 * ratio, -4 * ratio, true);
      drawSegment([0, rawYMin - axisExtension, 0], [0, rawYMax + axisExtension, 0],
        axisColors.y, axisLineWidth);
      for (const value of axisTickValues(yMin, yMax)) {
        const rawY = -value;
        const point = [0, rawY, 0];
        drawSegment(point, [tickLength, rawY, 0], axisColors.y, tickLineWidth);
        if (Math.abs(value) > 1e-9) {
          addTickCandidate("y", point, formatAxisTick(value), axisColors.y,
            6 * ratio, 0);
        }
      }
      queueAxisLabel([0, rawYMin - axisExtension, 0],
        "Y (m)", axisColors.y, 4 * ratio, -fontPx, true);
      queueAxisLabel([0, 0, 0], "0", "#475569", -fontPx * 0.8, fontPx * 0.9);
      for (const axis of ["x", "y", "z"]) {
        const candidates = tickCandidates[axis];
        const chosen = [];
        for (const candidate of candidates) {
          const projectedPoint = project(candidate.point);
          if (!projectedPoint) continue;
          const previous = chosen[chosen.length - 1];
          if (!previous || Math.hypot(
              projectedPoint[0] - previous.projectedPoint[0],
              projectedPoint[1] - previous.projectedPoint[1]) >= fontPx * 1.35) {
            chosen.push({candidate, projectedPoint});
          }
        }
        if (candidates.length > 1) {
          const last = candidates[candidates.length - 1];
          const lastProjected = project(last.point);
          if (lastProjected && !chosen.some((item) => item.candidate === last)) {
            const previous = chosen[chosen.length - 1];
            if (!previous || Math.hypot(
                lastProjected[0] - previous.projectedPoint[0],
                lastProjected[1] - previous.projectedPoint[1]) >= fontPx * 0.95) {
              chosen.push({candidate: last, projectedPoint: lastProjected});
            }
          }
        }
        for (const item of chosen) {
          axisLabels.push({
            x: item.projectedPoint[0] + item.candidate.offsetX,
            y: item.projectedPoint[1] + item.candidate.offsetY,
            text: item.candidate.text,
            color: item.candidate.color,
            bold: false,
          });
        }
      }
      const projected = positions.map(project);
      for (let index = 1; index < positions.length; index += 1) {
        if (!projected[index - 1] || !projected[index]) continue;
        const progress = index / Math.max(1, positions.length - 1);
        const hue = 210 - 210 * progress;
        ctx.strokeStyle = "hsl(" + hue + ", 80%, 45%)";
        ctx.lineWidth = Math.max(1.5, width / 600);
        ctx.beginPath();
        ctx.moveTo(projected[index - 1][0], projected[index - 1][1]);
        ctx.lineTo(projected[index][0], projected[index][1]);
        ctx.stroke();
      }
      const drawDot = (point, color, radiusPx) => {
        if (!point) return;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(point[0], point[1], radiusPx, 0, Math.PI * 2);
        ctx.fill();
      };
      drawDot(projected[0], "#16a34a", 5);
      drawDot(projected[projected.length - 1], "#2563eb", 5);
      const fractionIndex = Math.round(trajectoryView.fraction * (positions.length - 1));
      const currentPoint = positions[Math.max(0, Math.min(positions.length - 1, fractionIndex))];
      const currentProjected = project(currentPoint);
      if (trajectoryView.quaternions && trajectoryView.quaternions.length === positions.length) {
        const quat = trajectoryView.quaternions[Math.max(0, Math.min(positions.length - 1, fractionIndex))];
        const frustumDepth = Math.max(radius * 0.18, 1e-3);
        const halfHeight = frustumDepth * Math.tan(50 * Math.PI / 360);
        const halfWidth = halfHeight * 1.6;
        const cornersLocal = [
          [-halfWidth, -halfHeight, frustumDepth],
          [halfWidth, -halfHeight, frustumDepth],
          [halfWidth, halfHeight, frustumDepth],
          [-halfWidth, halfHeight, frustumDepth],
        ];
        const corners = cornersLocal.map((corner) => {
          const rotated = rotateByQuaternion(corner, quat);
          return [currentPoint[0] + rotated[0], currentPoint[1] + rotated[1], currentPoint[2] + rotated[2]];
        });
        ctx.strokeStyle = "rgba(180, 83, 9, 0.85)";
        ctx.lineWidth = 1.4;
        const projectedCorners = corners.map(project);
        for (const corner of projectedCorners) {
          if (!corner || !currentProjected) continue;
          ctx.beginPath();
          ctx.moveTo(currentProjected[0], currentProjected[1]);
          ctx.lineTo(corner[0], corner[1]);
          ctx.stroke();
        }
        for (let index = 0; index < projectedCorners.length; index += 1) {
          const a = projectedCorners[index];
          const b = projectedCorners[(index + 1) % projectedCorners.length];
          if (!a || !b) continue;
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
        }
      }
      drawDot(currentProjected, "#d97706", 5.5);
      ctx.lineJoin = "round";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const label of axisLabels) {
        ctx.font = (label.bold ? "700 " : "500 ") + (fontPx + (label.bold ? 1 : 0)) +
          "px -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif";
        ctx.lineWidth = 3 * ratio;
        ctx.strokeStyle = "rgba(233, 237, 242, 0.92)";
        ctx.strokeText(label.text, label.x, label.y);
        ctx.fillStyle = label.color;
        ctx.fillText(label.text, label.x, label.y);
      }
    }

    function wireEvents() {
      document.getElementById("source-search").addEventListener("input", (event) => {
        state.filter = event.target.value;
        renderSources();
      });
      document.getElementById("source-search").addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          state.filter = event.target.value;
          renderSources();
        }
      });
      document.getElementById("source-search-button").addEventListener("click", () => {
        state.filter = document.getElementById("source-search").value;
        renderSources();
      });
      document.getElementById("status-filter").addEventListener("change", (event) => {
        state.status = event.target.value;
        renderSources();
      });
      document.getElementById("report-select").addEventListener("change", renderReport);
      for (const button of document.querySelectorAll("[data-decision]")) {
        button.addEventListener("click", () => selectDecision(button.dataset.decision));
      }
      document.getElementById("decision-confirm-yes").addEventListener("click", confirmDecisionSelection);
      document.getElementById("decision-confirm-no").addEventListener("click", cancelDecisionSelection);
      document.getElementById("batch-process").addEventListener("click", processDecisions);
      document.getElementById("playback-toggle").addEventListener("click", togglePlayback);
      document.getElementById("frame-previous").addEventListener("click", () => stepFrame(-1));
      document.getElementById("frame-next").addEventListener("click", () => stepFrame(1));
      document.getElementById("playback-loop").addEventListener("click", togglePlaybackLoop);
      document.getElementById("frame-slider").addEventListener("input", (event) => {
        if (!playback.media) return;
        stopPlayback();
        setMediaFrame(Number(event.target.value));
      });
      const rgbVideo = document.getElementById("rgb-video");
      const depthVideo = document.getElementById("depth-video");
      rgbVideo.addEventListener("loadedmetadata", () => {
        if (playback.media && playback.autoplay
            && rgbVideo.dataset.loadedSrc === playback.media.rgb) {
          playback.autoplay = false;
          startPlayback();
        }
      });
      depthVideo.addEventListener("loadedmetadata", () => {
        if (playback.media
            && depthVideo.dataset.loadedSrc === playback.media.depth) {
          try { depthVideo.currentTime = rgbVideo.currentTime || 0; } catch (error) {}
        }
      });
      rgbVideo.addEventListener("ended", () => stopPlayback());
    }

    renderMeta();
    renderLineage();
    renderStatusFilter();
    renderSources();
    renderSource();
    initTrajectoryCanvas();
    wireEvents();
  </script>
</body>
</html>
"""


def write_review_page(staging_root, index, snapshot):
    staging_root = Path(staging_root)
    data = build_review_data(staging_root, index, snapshot)
    html = PAGE_TEMPLATE.replace("__REVIEW_DATA__", json_for_script(data))
    output_path = staging_root / "index.html"
    atomic_bytes(output_path, html.encode("utf-8"))
    return output_path

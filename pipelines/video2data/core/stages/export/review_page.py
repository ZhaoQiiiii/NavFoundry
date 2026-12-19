"""Generate the single self-contained review page for a sequence dataset."""

import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from video2data.core.shared.storage.local import atomic_bytes, read_json, safe_child
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_FILE_NAMES,
    SEQUENCE_INDEX_PATH,
    SEQUENCE_OPTIONAL_FILE_NAMES,
)
from video2data.core.shared.utils.json_script import json_for_script
from shared.sequence_caption import load_caption
from shared.sequence_export import (
    REVIEW_PAGE_FILENAME,
    REVIEW_TEMPLATE_PATH,
    build_trajectory_payload,
    render_review_page,
    sampled_indices as shared_sampled_indices,
    trajectory_velocities as shared_trajectory_velocities,
)

REVIEW_DATA_PATTERN = re.compile(
    r'(<script id="review-data" type="application/json">)(.*?)(</script>)',
    re.S)

TRAJECTORY_DISPLAY_POINTS = 512
VIDEO_BUDGET_BYTES = 32 * 1024 * 1024
SEQUENCE_VIDEO_FPS = 12
SEQUENCE_VIDEO_MAX_WIDTH = 384
SOURCE_VIDEO_FPS = 8
SOURCE_VIDEO_WIDTH = 480
VIDEO_CRF = 30
REVIEW_DECISIONS_SCHEMA = "nav-foundry/sequence-review-decisions"
REVIEW_PAGE_SCHEMA = "nav-foundry/sequence-review-page"
REVIEW_PAGE_TEXT = {
    "search_placeholder": "搜索视频名称",
    "source_default_title": "请选择来源视频",
    "source_empty": "请选择左侧来源视频",
    "generated_panel_title": "生成数据",
    "rgb_placeholder": "未选择片段",
    "depth_placeholder": "未选择片段",
    "trajectory_placeholder": "选择片段后显示当前片段 3D 轨迹",
    "caption_placeholder": "未生成 caption 标注",
    "original_panel_title": "原始视频",
    "original_placeholder": "选择来源视频后显示原始视频",
    "original_unavailable": "当前来源没有可用的原始视频预览",
    "review_panel_title": "人工复核",
    "decision_keep_sub": "保留片段",
    "decision_pending_sub": "稍后决定",
    "decision_reject_sub": "删除片段",
    "no_media": "当前片段没有可用的 RGB / 深度预览",
    "no_trajectory": "该片段没有可展示的 3D 轨迹",
    "sequence_empty": "该来源没有可展示的片段",
    "sequence_prefix": "片段 ",
    "batch_start": "开始处理",
    "batch_done": "已处理",
    "review_progress_prefix": "已标记 ",
    "unpublished_sequence": "当前片段未发布",
    "loading": "加载中…",
    "load_failed": "加载失败",
    "no_rgb": "未采集彩色图",
    "rgb_unavailable": "彩色图不可用",
    "loader_unavailable": "预览加载器不可用",
}


def portable_source_text(value):
    if isinstance(value, str) and value.strip() and Path(value).is_absolute():
        return Path(value).name or value
    return value


def source_display_name(source):
    origin_name = portable_source_text(source.get("origin_name"))
    if isinstance(origin_name, str) and origin_name.strip():
        return origin_name
    return "video_" + str(source.get("video_id", ""))[:12]


def validate_sequence_files(staging_root, sequence):
    frames = int(sequence["frames"])
    relative = sequence["relative_path"]
    expected = {"depth": SEQUENCE_FILE_NAMES["depth"],
                "trajectory": SEQUENCE_FILE_NAMES["trajectory"],
                "timestamps": SEQUENCE_FILE_NAMES["timestamps"],
                "meta": SEQUENCE_FILE_NAMES["meta"],
                "record": SEQUENCE_FILE_NAMES["record"]}
    if sequence.get("record_color"):
        expected["rgb"] = SEQUENCE_OPTIONAL_FILE_NAMES["rgb"]
    paths = {}
    for kind, name in expected.items():
        path = safe_child(staging_root, relative + "/" + name)
        if not path.is_file():
            raise FileNotFoundError("preview_file_missing: "
                                    + relative + "/" + name)
        paths[kind] = path
    depth = np.load(paths["depth"], mmap_mode="r")
    if depth.ndim != 3 or depth.shape[0] != frames:
        raise ValueError("preview_depth_shape_mismatch")
    if sequence.get("record_color"):
        rgb = np.load(paths["rgb"], mmap_mode="r")
        if rgb.ndim != 4 or rgb.shape[0] != frames:
            raise ValueError("preview_rgb_shape_mismatch")
    read_json(paths["meta"])
    read_json(paths["record"])


def sampled_indices(count, limit):
    return shared_sampled_indices(count, limit)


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
        depth_path = safe_child(staging_root, sequence["relative_path"] + "/" + SEQUENCE_FILE_NAMES["depth"])
        timestamps_path = safe_child(
            staging_root, sequence["relative_path"] + "/" + SEQUENCE_FILE_NAMES["timestamps"])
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
    return shared_trajectory_velocities(positions, timestamps)


def sequence_trajectory_summary(staging_root, sequence):
    relative = sequence["relative_path"]
    meta_path = safe_child(
        staging_root, relative + "/" + SEQUENCE_FILE_NAMES["meta"])
    trajectory_path = safe_child(
        staging_root, relative + "/" + SEQUENCE_FILE_NAMES["trajectory"])
    timestamps_path = safe_child(
        staging_root, relative + "/" + SEQUENCE_FILE_NAMES["timestamps"])
    meta = read_json(meta_path)
    if not isinstance(meta, dict):
        raise ValueError("preview_trajectory_invalid")
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        positions = np.asarray(trajectory["p"], dtype=np.float64)
        try:
            quaternions = (np.asarray(trajectory["q"], dtype=np.float64)
                           if "q" in trajectory.files else None)
        except (TypeError, ValueError):
            raise ValueError("preview_trajectory_invalid") from None
    timestamps = np.asarray(np.load(timestamps_path), dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 \
            or not np.isfinite(positions).all() \
            or not np.isfinite(timestamps).all():
        raise ValueError("preview_trajectory_invalid")
    try:
        return build_trajectory_payload(
            meta, positions, quaternions, timestamps,
            TRAJECTORY_DISPLAY_POINTS)
    except ValueError as exc:
        raise ValueError("preview_trajectory_invalid") from exc


def sequence_caption(staging_root, relative_path):
    try:
        return load_caption(Path(staging_root) / relative_path)
    except (OSError, ValueError):
        return None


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
    remaining_video_budget = VIDEO_BUDGET_BYTES
    ffmpeg = ffmpeg_executable()
    video_paths = source_video_paths(snapshot)
    index_sources = index.get("sources") or []
    resolved_source_videos = {}
    original_videos = {}
    for source in index_sources:
        video_id = source["video_id"]
        resolved = video_paths.get(video_id)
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
        metadata = source.get("metadata")
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        sequence_payloads = []
        for sequence in (row for row in index.get("sequences") or []
                         if row["video_id"] == video_id):
            validate_sequence_files(staging_root, sequence)
            trajectory = sequence_trajectory_summary(staging_root, sequence)
            payload = {
                "sequence_id": sequence["sequence_id"],
                "source_frame_range": list(sequence["source_frame_range"]),
                "split": sequence["split"],
                "frames": sequence["frames"],
                "record_color": bool(sequence.get("record_color")),
                "media": None,
                "trajectory": trajectory,
                "caption": sequence_caption(
                    staging_root, sequence["relative_path"]),
            }
            payload_by_sequence[id(sequence)] = payload
            sequence_payloads.append(payload)
        source_payloads.append({
            "video_id": video_id,
            "name": source_display_name(source),
            "split": source.get("split"),
            "metadata": metadata,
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
    return {
        "schema": REVIEW_PAGE_SCHEMA,
        "producer": "video2data",
        "dataset_id": index["dataset_id"],
        "decisions_schema": REVIEW_DECISIONS_SCHEMA,
        "sources": source_payloads,
    }





def write_review_page(staging_root, index, snapshot):
    staging_root = Path(staging_root)
    data = build_review_data(staging_root, index, snapshot)
    template = REVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    html = render_review_page(
        template, data,
        title="NavFoundry 数据集复核",
        text=REVIEW_PAGE_TEXT,
    )
    output_path = staging_root / REVIEW_PAGE_FILENAME
    atomic_bytes(output_path, html.encode("utf-8"))
    return output_path


def refresh_review_page_captions(dataset_dir):
    """Update embedded sequence captions from caption.json without rebuilding media."""
    root = Path(dataset_dir)
    page_path = root / REVIEW_PAGE_FILENAME
    index_path = root / SEQUENCE_INDEX_PATH
    if not page_path.is_file() or not index_path.is_file():
        return False
    try:
        index = read_json(index_path)
        text = page_path.read_text(encoding="utf-8")
        match = REVIEW_DATA_PATTERN.search(text)
        if not isinstance(index, dict) or match is None:
            return False
        payload = json.loads(match.group(2))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    captions = {}
    for row in index.get("sequences") or []:
        if not isinstance(row, dict):
            continue
        sequence_id = row.get("sequence_id")
        relative_path = row.get("relative_path")
        if isinstance(sequence_id, str) and isinstance(relative_path, str):
            captions[sequence_id] = sequence_caption(root, relative_path)
    changed = False
    for source in payload.get("sources") or []:
        if not isinstance(source, dict):
            continue
        for sequence in source.get("sequences") or []:
            if not isinstance(sequence, dict):
                continue
            sequence_id = sequence.get("sequence_id")
            if (sequence_id in captions
                    and sequence.get("caption") != captions[sequence_id]):
                sequence["caption"] = captions[sequence_id]
                changed = True
    if not changed:
        return False
    replacement = match.group(1) + json_for_script(payload) + match.group(3)
    updated = text[:match.start()] + replacement + text[match.end():]
    try:
        atomic_bytes(page_path, updated.encode("utf-8"))
    except OSError:
        return False
    return True

"""仅视频输入准备：校验本地 MP4，生成现有格式的 runtime 配置。

登记源文件、来源类型、同级 ``<stem>.source.json`` sidecar 与可选参考文本；
不复制或改名视频，不填写训练资格。处理输出目录内的输入会被拒绝，避免复制件与原件互相覆盖。
"""
import json
import subprocess
from pathlib import Path

from video2data.core.shared.storage.local import atomic_json, read_json, sha256

SOURCE_KINDS = {"real", "generated", "unknown"}


def discover_source_sidecar(video, digest):
    """Attach a same-stem .source.json sidecar after validating its metadata."""
    sidecar = video.with_suffix(".source.json")
    if sidecar.is_symlink():
        raise ValueError("source_sidecar_invalid")
    if not sidecar.exists():
        return None, None
    if not sidecar.is_file():
        raise ValueError("source_sidecar_invalid")
    try:
        metadata = read_json(sidecar)
    except (OSError, ValueError, json.JSONDecodeError):
        raise ValueError("source_sidecar_invalid") from None
    if not isinstance(metadata, dict):
        raise ValueError("source_sidecar_invalid")
    declared = metadata.get("sha256")
    if declared is not None and declared != digest:
        raise ValueError("source_sidecar_hash_mismatch")
    entry = {"path": str(sidecar.resolve()), "sha256": sha256(sidecar),
             "role": "source_metadata"}
    return entry, metadata


def probe_mp4(video):
    """检查容器确实是当前工具链可读的 MP4，避免只改后缀就进入处理。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=format_name:stream=codec_type",
             "-of", "json", str(video)],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError("video_container_probe_unavailable") from None
    if result.returncode:
        raise ValueError("unsupported_container")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise ValueError("unsupported_container") from None
    formats = (payload.get("format") or {}).get("format_name", "")
    if "mp4" not in formats.split(","):
        raise ValueError("unsupported_container")
    if not any(stream.get("codec_type") == "video" for stream in payload.get("streams", [])):
        raise ValueError("video_stream_missing")
    return payload


def prepare_video_input(video, template, work_root, source_kind="unknown", reference=None):
    video, work_root = Path(video), Path(work_root)
    if source_kind not in SOURCE_KINDS:
        raise ValueError("unknown_source_kind")
    if not video.is_absolute():
        raise ValueError("video_path_must_be_absolute")
    if video.is_symlink():
        raise ValueError("video_symlink_not_allowed")
    if not video.is_file():
        raise ValueError("video_not_found")
    if video.suffix.lower() != ".mp4":
        raise ValueError("unsupported_container")
    if video.resolve().is_relative_to(work_root.resolve()):
        raise ValueError("video_inside_processing_root")
    probe_mp4(video)
    if reference is not None and (not isinstance(reference, str) or not reference.strip()):
        raise ValueError("invalid_reference_text")
    digest = sha256(video)
    sidecar, metadata = discover_source_sidecar(video, digest)
    row = dict(sample_id="video_" + digest[:16], kind="video", path=str(video.resolve()),
               sha256=digest, source_kind=source_kind, source_type="local_video_file",
               origin_name=video.name, readonly=True,
               sidecars=[sidecar] if sidecar else [])
    if metadata is not None:
        row["source_metadata"] = metadata
    if reference is not None:
        row["instruction"] = reference
    config = json.loads(json.dumps(template))
    config["root"] = str(work_root.resolve())
    config["inputs"] = [row]
    from video2data.core.orch.workflow import validate_config
    validate_config(config)
    return config


def write_input_config(config, work_root):
    """写入稳定的输入配置；同内容重跑复用，不同内容拒绝覆盖。"""
    output = Path(work_root) / "input_config.json"
    if output.exists():
        if read_json(output) != config:
            raise ValueError("input_config_conflict")
        return output
    atomic_json(output, config)
    return output


def input_videos(input_dir):
    """Scan only the first level of a directory for MP4 inputs."""
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError("input_dir_not_found")
    return sorted(path for path in root.iterdir()
                  if path.suffix.lower() == ".mp4" and path.is_file())


def collect_video_inputs(videos, template, work_root, source_kind="unknown"):
    """Build one runtime config for a hash-deduplicated video batch."""
    videos, work_root = [Path(video) for video in videos], Path(work_root)
    if source_kind not in SOURCE_KINDS:
        raise ValueError("unknown_source_kind")
    if not videos:
        raise ValueError("no_video_inputs")
    limit = template.get("batch_limit", 16)
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid_batch_limit")
    rows, by_sha = [], {}
    for video in videos:
        if not video.is_absolute():
            raise ValueError("video_path_must_be_absolute")
        if video.is_symlink():
            raise ValueError("video_symlink_not_allowed")
        if not video.is_file():
            raise ValueError("video_not_found")
        if video.suffix.lower() != ".mp4":
            raise ValueError("unsupported_container")
        if video.resolve().is_relative_to(work_root.resolve()):
            raise ValueError("video_inside_processing_root")
        probe_mp4(video)
        content = sha256(video)
        row = by_sha.get(content)
        if row is None:
            sidecar, metadata = discover_source_sidecar(video, content)
            row = dict(sample_id="video_" + content[:16], kind="video",
                       path=str(video.resolve()), sha256=content,
                       source_kind=source_kind, source_type="local_video_file",
                       origin_name=video.name, readonly=True,
                       sidecars=[sidecar] if sidecar else [],
                       aliases=[str(video.resolve())])
            if metadata is not None:
                row["source_metadata"] = metadata
            by_sha[content] = row
            rows.append(row)
        elif str(video.resolve()) not in row["aliases"]:
            row["aliases"].append(str(video.resolve()))
    if len(rows) > limit:
        raise ValueError("batch_limit_exceeded")
    config = json.loads(json.dumps(template))
    config["root"] = str(work_root.resolve())
    config["inputs"] = rows
    from video2data.core.orch.workflow import validate_config
    validate_config(config)
    return config

"""Output directory layout — the single source of truth for where workflow
artifacts live under a run's ``output_dir``.

Both the writers (:class:`common.data_io.data_saver.DataSaver`,
:class:`core.base_task.BaseTask`) and the reader
(:class:`common.data_io.data_loader.DataLoader`) resolve their paths through the
helpers here, so the skip-gate always reads from exactly where the savers wrote.
Changing the layout means editing this module alone.

Layout (relative to ``output_dir``)::

    output_dir/
    ├── output/            # per-item delivery JSON          (OUTPUT_SUBDIR)
    ├── config/            # config snapshots, per run_ts     (CONFIG_SUBDIR)
    ├── log/               # logging root                     (LOG_SUBDIR)
    │   ├── info/          # per-item bookkeeping             (INFO_SUBDIR)
    │   └── summary/       # per-task run summaries           (SUMMARY_SUBDIR)
    ├── camera_pose/       # final outputs (task-owned, unmanaged here)
    ├── frames/            # sampled frames (task-owned, unmanaged here)
    └── temp/              # transient files, deleted on completion (TEMP_SUBDIR)
"""

from pathlib import Path

# Subdirectory names, relative to a run's output_dir.
OUTPUT_SUBDIR = "output"
CONFIG_SUBDIR = "config"
LOG_SUBDIR = "log"
INFO_SUBDIR = "info"
SUMMARY_SUBDIR = "summary"
TEMP_SUBDIR = "temp"


def output_data_dir(output_dir: Path) -> Path:
    """Directory holding per-item delivery JSON (``output_dir/output``)."""
    return Path(output_dir) / OUTPUT_SUBDIR


def config_dir(output_dir: Path) -> Path:
    """Directory holding config snapshots (``output_dir/config``)."""
    return Path(output_dir) / CONFIG_SUBDIR


def log_dir(output_dir: Path) -> Path:
    """Logging root (``output_dir/log``)."""
    return Path(output_dir) / LOG_SUBDIR


def info_dir(output_dir: Path) -> Path:
    """Directory holding per-item bookkeeping (``output_dir/log/info``)."""
    return log_dir(output_dir) / INFO_SUBDIR


def summary_dir(output_dir: Path) -> Path:
    """Directory holding per-task run summaries (``output_dir/log/summary``)."""
    return log_dir(output_dir) / SUMMARY_SUBDIR


def temp_dir(output_dir: Path) -> Path:
    """Directory holding transient files (``output_dir/temp``)."""
    return Path(output_dir) / TEMP_SUBDIR


def video_key(item: dict) -> str:
    """Stable per-video identity used for all per-item file/dir names.

    The single source of truth for readers and writers: the upstream
    ``item["video_id"]`` md5, unique across datasets even when two videos share
    a basename. Required — a missing/empty ``video_id`` is a malformed item and
    raises rather than silently colliding under a non-unique name.
    """
    # Generic sensor samples do not have a video. Keep the legacy key and all
    # existing video-only callers unchanged when sample_id is absent.
    if item.get("sample_id"):
        sample_id = str(item["sample_id"])
        if sample_id in {".", ".."} or any(c in sample_id for c in "/\\\x00"):
            raise ValueError("sample_id must be a safe single path component")
        return sample_id
    video_id = item.get("video_id")
    if not video_id:
        raise ValueError("item missing required 'video_id'")
    return str(video_id)

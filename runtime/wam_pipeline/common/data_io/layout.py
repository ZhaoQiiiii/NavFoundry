"""Output directory layout for wam_pipeline — single source of truth for where
workflow artifacts live under a run's ``output_dir``.

Differs from wm layout in two ways:
- identity key is ``episode_id`` (see :func:`episode_key`);
- delivery mirrors the source collection tree: the delivery dir is
  ``<task_name>/<session_id>/episode_<n>/`` (the last three segments of the
  episode's ``episode_link``) placed directly under ``output_dir`` — no
  intermediate ``output/`` layer — holding both ``episode.json`` (written by
  DataSaver) and ``episode.hdf5`` (written by the conversion task). Delivery
  file names are fixed (``episode.{json,hdf5}``); uniqueness comes from the
  mirrored source path.

Bookkeeping under ``log/info`` stays a flat namespace keyed by ``episode_id``
(a globally-unique id), since it is not a mirror of the source tree.

Layout (relative to ``output_dir``)::

    output_dir/
    ├── <task_name>/<session_id>/episode_<n>/   # per-episode delivery dir
    │   ├── episode.json                        # delivery JSON
    │   └── episode.hdf5                        # delivery HDF5 (task-owned)
    ├── config/                    # config snapshots (CONFIG_SUBDIR)
    ├── log/                       # logging root (LOG_SUBDIR)
    │   ├── info/                  # per-item bookkeeping (INFO_SUBDIR)
    │   └── summary/               # per-task run summaries (SUMMARY_SUBDIR)
    └── temp/                      # transient files (TEMP_SUBDIR)
"""

from pathlib import Path

# Fixed delivery file names — uniqueness comes from the mirrored source dir.
DELIVERY_JSON_NAME = "episode.json"
DELIVERY_HDF5_NAME = "episode.hdf5"

CONFIG_SUBDIR = "config"
LOG_SUBDIR = "log"
INFO_SUBDIR = "info"
SUMMARY_SUBDIR = "summary"
TEMP_SUBDIR = "temp"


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


def delivery_rel_dir(item: dict) -> Path:
    """Source-mirroring relative delivery dir for *item*.

    The last three segments of the episode's ``episode_link`` —
    ``<task_name>/<session_id>/episode_<n>`` — so the delivery tree mirrors the
    source collection tree. Requires a well-formed ``episode_link``; raises
    otherwise (a delivery with no source location is malformed).
    """
    link = item.get("episode_link") or ""
    rel = link[len("tos://"):] if link.startswith("tos://") else link
    parts = [p for p in rel.strip("/").split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"episode_link {link!r} lacks <task_name>/<session_id>/<episode> "
            "needed to build the delivery path")
    return Path(*parts[-3:])


def episode_data_dir(output_dir: Path, item: dict) -> Path:
    """Per-episode delivery directory mirroring the source tree.

    ``output_dir/<task_name>/<session_id>/episode_<n>`` (see
    :func:`delivery_rel_dir`).
    """
    return Path(output_dir) / delivery_rel_dir(item)


def delivery_json_path(output_dir: Path, item: dict) -> Path:
    """Delivery JSON path (``<episode_data_dir>/episode.json``)."""
    return episode_data_dir(output_dir, item) / DELIVERY_JSON_NAME


def delivery_hdf5_path(output_dir: Path, item: dict) -> Path:
    """Delivery HDF5 path (``<episode_data_dir>/episode.hdf5``)."""
    return episode_data_dir(output_dir, item) / DELIVERY_HDF5_NAME


def episode_key(item: dict) -> str:
    """Stable per-episode identity used for flat bookkeeping file names.

    The single source of truth for the ``log/info/<episode_id>.json`` namespace:
    the upstream ``item["episode_id"]``. (Delivery files instead mirror the
    source tree via :func:`delivery_rel_dir`.) Required — a missing/empty
    ``episode_id`` is a malformed item and raises rather than silently
    colliding.
    """
    episode_id = item.get("episode_id")
    if not episode_id:
        raise ValueError("item missing required 'episode_id'")
    return str(episode_id)

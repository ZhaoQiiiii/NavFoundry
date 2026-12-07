"""
DataSaver module - writes per-item JSON for two distinct purposes.

Each item maps to a :func:`common.data_io.layout.video_key` (the upstream
``video_id`` md5 when present, else the ``video_path`` stem) and produces up to
two files:

* **Delivery data** — ``output_dir/output/<key>.json`` — the clean, final
  result for the item (input fields + ``is_valid`` + ``segments`` +
  ``caption_*`` ...).  Written via :meth:`DataSaver.save_result`.
* **Bookkeeping** — ``output_dir/log/info/<key>.json`` — per-task validity /
  run state nested under ``info_section -> task_name`` (e.g.
  ``acquisition_info``, ``annotation_info``).  Written via
  :meth:`DataSaver.save_info`.

Both writers merge into any existing file (so independent tasks accumulate
concurrently) and use atomic temp-file + ``os.replace`` writes.  Paths are
resolved through :mod:`common.data_io.layout` so reads and writes stay aligned.

Usage:
    from video2data.common.data_io import DataSaver

    saver = DataSaver(Path("output_dir/"), info_section="acquisition_info")

    item = {"video_path": "/data/videos/clip_001.mp4", "id": 42}
    saver.save_result(item, {"segments": [...]}, is_valid=True)
    # → output_dir/output/clip_001.json (delivery data)
    saver.save_info(item, "format_convert", {"format_convert": True}, is_valid=True)
    # → output_dir/log/info/clip_001.json = {"acquisition_info": {"format_convert": {...}}}
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

from video2data.common.logger import get_logger
from video2data.common.io import layout


class DataSaver:
    """Persist per-item delivery data and bookkeeping to separate locations.

    Delivery data lands in ``output_dir/output/<stem>.json``; bookkeeping lands
    in ``output_dir/log/info/<stem>.json`` nested under ``info_section``.  The
    stem is derived from ``item["video_path"]``.  Atomicity is guaranteed via
    temp-file + ``os.replace()``.
    """

    def __init__(self, output_dir: Path, info_section: Optional[str] = None) -> None:
        """
        Args:
            output_dir:   Run output directory. Delivery JSON is written under
                          its ``output/`` subdirectory; bookkeeping under
                          ``log/info/``.
            info_section: Optional section key under which task bookkeeping is
                          nested in the log file. When set, ``save_info`` stores
                          results under ``data[info_section][task_name]``;
                          otherwise under ``data[task_name]``.
        """
        self.output_dir = Path(output_dir)
        self.info_section = info_section
        self.logger: logging.Logger = get_logger("video2data.common.data_saver")

    # ---- public writers ----

    def save_result(
        self,
        item: dict,
        result_data: Optional[dict] = None,
        *,
        is_valid: Optional[bool] = None,
    ) -> None:
        """Write delivery data for *item* to ``output_dir/output/<stem>.json``.

        Input fields from *item* are merged in (existing accumulated fields take
        precedence).  *result_data* is merged at the top level (e.g.
        ``{"segments": [...]}``, ``{"caption_locomotion": {...}}``).  When
        *is_valid* is not ``None`` the top-level ``is_valid`` flag is updated —
        used by tasks that judge the whole video.

        Args:
            item:        Item dict. Must contain ``video_path``, ``id``, or ``_idx``.
            result_data: Optional dict merged into the top level of the file.
            is_valid:    Optional top-level validity flag. Left untouched when ``None``.
        """
        filepath = self._get_filepath(item, layout.output_data_dir(self.output_dir))
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = self._read_existing(filepath)
        data = {**item, **data}
        if result_data:
            data.update(result_data)
        if is_valid is not None:
            data["is_valid"] = is_valid

        self._atomic_write(filepath, data)
        self.logger.debug("Saved result to %s", filepath.name)

    def save_info(
        self,
        item: dict,
        task_name: str,
        info_data: Optional[dict] = None,
        *,
        is_valid: bool,
        invalid_reason: str = "",
    ) -> None:
        """Write task bookkeeping for *item* to ``output_dir/log/info/<stem>.json``.

        Stores ``{is_valid, invalid_reason, **info_data}`` under
        ``info_section -> task_name`` (or just ``task_name`` when
        ``info_section`` is ``None``).  Calling again with the same
        ``task_name`` overwrites that section while preserving other sections.

        Args:
            item:           Item dict used to resolve the file stem.
            task_name:      Key under which this task's state is stored.
            info_data:      Optional extra fields merged into the task section.
            is_valid:       Validity flag stored in the task section.
            invalid_reason: Optional human-readable reason for invalidity.
        """
        info_dir = layout.info_dir(self.output_dir)
        filepath = self._get_filepath(item, info_dir)
        info_dir.mkdir(parents=True, exist_ok=True)

        data = self._read_existing(filepath)
        section = {"is_valid": is_valid, "invalid_reason": invalid_reason, **(info_data or {})}
        if self.info_section is not None:
            data.setdefault(self.info_section, {})[task_name] = section
        else:
            data[task_name] = section

        self._atomic_write(filepath, data)
        self.logger.debug("Saved info task=%s to log/info/%s", task_name, filepath.name)

    # ---- internal helpers ----

    def _read_existing(self, filepath: Path) -> dict:
        """Read existing JSON at *filepath*, returning ``{}`` if absent/corrupt."""
        if not filepath.exists():
            return {}
        try:
            with filepath.open("r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            self.logger.warning("Corrupt JSON, overwriting: %s", filepath)
            return {}

    def _atomic_write(self, filepath: Path, data: dict) -> None:
        """Atomically write *data* as JSON to *filepath* (temp file + replace)."""
        tmp_path = Path(str(filepath) + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)

    def _get_filepath(self, item: dict, base_dir: Path) -> Path:
        """Resolve the JSON file path for *item* under *base_dir* from its key."""
        return base_dir / f"{layout.video_key(item)}.json"

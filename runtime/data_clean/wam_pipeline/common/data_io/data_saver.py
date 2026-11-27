"""DataSaver for wam_pipeline — writes per-item JSON for two distinct purposes.

Each item maps to a :func:`wam_pipeline.common.data_io.layout.episode_key`
(the upstream ``episode_id``) and produces up to two files:

* **Delivery data** — ``output_dir/<task_name>/<session_id>/episode_<n>/episode.json``
  (a dir mirroring the source collection tree) — the clean, final result for
  the item. Written via :meth:`save_result`.
* **Bookkeeping** — ``output_dir/log/info/<episode_id>.json`` — per-task
  validity / run state nested under ``info_section -> task_name``. Written via
  :meth:`save_info`.

The delivery HDF5 (``episode.hdf5``) living beside the JSON is written by the
conversion task, not here. Both writers merge into any existing file and use
atomic temp-file + ``os.replace`` writes.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from common.logger import get_logger
from wam_pipeline.common.data_io import layout


def _dumps_compact(data: Any, indent: int = 2) -> str:
    """JSON dump that indents dicts/nested lists but keeps scalar-only lists inline.

    Behaves like ``json.dumps(indent=2)`` except a list whose elements are all
    scalars (str/int/float/bool/None) renders on one line — so ``names`` and
    ``shape`` arrays stay compact instead of one element per line, while
    lists of dicts (e.g. ``segments``) keep their expanded, readable form.
    """
    nl = "\n"

    def is_scalar(x: Any) -> bool:
        return x is None or isinstance(x, (str, int, float, bool))

    def enc(obj: Any, depth: int) -> str:
        pad = " " * (indent * depth)
        cpad = " " * (indent * (depth + 1))
        if isinstance(obj, dict):
            if not obj:
                return "{}"
            items = [f"{cpad}{json.dumps(str(k), ensure_ascii=False)}: "
                     f"{enc(v, depth + 1)}" for k, v in obj.items()]
            return "{" + nl + ("," + nl).join(items) + nl + pad + "}"
        if isinstance(obj, (list, tuple)):
            if not obj:
                return "[]"
            if all(is_scalar(e) for e in obj):
                return json.dumps(list(obj), ensure_ascii=False)
            items = [f"{cpad}{enc(e, depth + 1)}" for e in obj]
            return "[" + nl + ("," + nl).join(items) + nl + pad + "]"
        return json.dumps(obj, ensure_ascii=False)

    return enc(data, 0)


class DataSaver:
    """Persist per-item delivery data and bookkeeping to separate locations.

    Delivery JSON lands in a source-mirroring dir
    ``output_dir/<task_name>/<session_id>/episode_<n>/episode.json``;
    bookkeeping lands in ``output_dir/log/info/<episode_id>.json`` nested under
    ``info_section``. Atomicity is guaranteed via temp-file + ``os.replace()``.
    """

    def __init__(self, output_dir: Path, info_section: Optional[str] = None,
                 keep_fields: Optional[set] = None) -> None:
        self.output_dir = Path(output_dir)
        self.info_section = info_section
        # Allowlist of item keys carried into the delivery JSON. Everything else
        # from the input item (QC metadata, ingest bookkeeping like id /
        # timestamps / collector, ...) is dropped — the delivery carries only
        # the operator's own result plus these keys. Defaults to episode_id (the
        # sole identity we keep from the source record).
        self.keep_fields = set(keep_fields) if keep_fields is not None else {"episode_id"}
        self.logger: logging.Logger = get_logger("wam.common.data_saver")

    def save_result(
        self,
        item: dict,
        result_data: Optional[dict] = None,
        *,
        is_valid: Optional[bool] = None,
    ) -> None:
        """Write delivery data for *item* to its per-episode delivery JSON.

        Only the ``keep_fields`` subset of *item* is carried into the delivery
        (existing accumulated fields take precedence); all other input metadata
        is dropped. *result_data* is merged at the top level. When *is_valid* is
        not ``None`` the top-level ``is_valid`` flag is updated.
        """
        filepath = layout.delivery_json_path(self.output_dir, item)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        item_kept = {k: v for k, v in item.items() if k in self.keep_fields}
        data = self._read_existing(filepath)
        data = {**item_kept, **data}
        if result_data:
            data.update(result_data)
        if is_valid is not None:
            data["is_valid"] = is_valid

        self._atomic_write(filepath, data)
        self.logger.debug("Saved result to %s", filepath)

    def save_info(
        self,
        item: dict,
        task_name: str,
        info_data: Optional[dict] = None,
        *,
        is_valid: bool,
        invalid_reason: str = "",
    ) -> None:
        """Write task bookkeeping for *item* to ``log/info/<episode_id>.json``.

        Stores ``{is_valid, invalid_reason, **info_data}`` under
        ``info_section -> task_name`` (or just ``task_name`` when
        ``info_section`` is ``None``).
        """
        info_dir = layout.info_dir(self.output_dir)
        filepath = info_dir / f"{layout.episode_key(item)}.json"
        info_dir.mkdir(parents=True, exist_ok=True)

        data = self._read_existing(filepath)
        section = {"is_valid": is_valid, "invalid_reason": invalid_reason, **(info_data or {})}
        if self.info_section is not None:
            data.setdefault(self.info_section, {})[task_name] = section
        else:
            data[task_name] = section

        self._atomic_write(filepath, data)
        self.logger.debug("Saved info task=%s to log/info/%s", task_name, filepath.name)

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
        """Atomically write *data* as JSON to *filepath* (temp file + replace).

        Uses a compact encoder that keeps scalar-only lists (``names``,
        ``shape``, ...) inline rather than one element per line.
        """
        tmp_path = Path(str(filepath) + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(_dumps_compact(data, indent=2))
        os.replace(tmp_path, filepath)

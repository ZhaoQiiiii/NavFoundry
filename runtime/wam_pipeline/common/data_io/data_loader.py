"""DataLoader for wam_pipeline — loads JSON/JSONL input and decides which items
to feed to the current task.

Keyed on ``episode_id``. The loader never deletes data. It:

1. Loads every item from one *or more* source files, concatenating them in
   order and de-duplicating by ``episode_id`` (first occurrence wins), so a
   workflow can point at several jsonl/json inputs and have them merged into a
   single processing stream (``total_count`` counts the merged, deduped items).
2. When ``output_path`` is given, enriches each item with prior delivery data
   from its source-mirroring delivery dir
   ``output_path/<task_name>/<session_id>/episode_<n>/episode.json`` (derived
   from ``episode_link``) and applies the skip gate (delivery fields take
   precedence).

Skip gate (in order):
  * Rule QC (fixed): item's ``tags`` lacks a ``{category: 采检, tag: 通过}``
    entry → skip. Always first.
  * Rule 0: current task marked this item invalid last run → re-queue.
  * Rule 1: delivery has top-level ``is_valid == False`` (upstream judged the
    whole episode invalid) → skip.
  * Rule 2: ``overwrite=False`` and this task already ran → skip.

Skipped items are counted in ``skipped_count`` and excluded from ``fetch`` /
``fetch_all``; their on-disk JSON is left untouched.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from common.logger import get_logger
from wam_pipeline.common.data_io import layout

logger = get_logger("wam.common.data_loader")

QC_CATEGORY = "采检"
QC_PASS_TAG = "通过"


class DataLoader:
    """Load data and gate which items the current task should process."""

    def __init__(
        self,
        source: Union[str, Path, Sequence[Union[str, Path]]],
        output_path: Optional[Path] = None,
        *,
        task_name: Optional[str] = None,
        info_section: Optional[str] = None,
        overwrite: bool = False,
    ) -> None:
        # Accept a single path or a list/tuple of paths (merged in order).
        if isinstance(source, (str, Path)):
            self.sources: list[Path] = [Path(source)]
        else:
            self.sources = [Path(s) for s in source]
        if not self.sources:
            raise ValueError("DataLoader requires at least one source path")
        self._data: list[dict[str, Any]] = []
        self._cursor: int = 0
        self._total: int = 0
        self.skipped_count: int = 0
        self._task_name = task_name
        self._info_section = info_section
        self._overwrite = overwrite
        stem = self.sources[0].stem if len(self.sources) == 1 else "merged"
        self._logger: logging.Logger = get_logger(f"wam.data_loader.{stem}")

        self._load()
        self._total = len(self._data)
        if output_path is not None:
            self._apply_gate(Path(output_path))
        self._logger.info(
            "Loaded %d items from %d source(s) [%s] (%d skipped)",
            self._total, len(self.sources),
            ", ".join(str(s) for s in self.sources), self.skipped_count,
        )

    @property
    def total_count(self) -> int:
        return self._total

    @property
    def remaining_count(self) -> int:
        return max(0, len(self._data) - self._cursor)

    @property
    def has_data(self) -> bool:
        return self.remaining_count > 0

    def fetch(self, n: int = 1) -> list[dict[str, Any]]:
        if n <= 0:
            raise ValueError(f"fetch count must be positive, got {n}")
        batch = self._data[self._cursor : self._cursor + n]
        self._cursor += len(batch)
        return batch

    def fetch_all(self) -> list[dict[str, Any]]:
        if self.remaining_count == 0:
            return []
        return self.fetch(n=self.remaining_count)

    def reset(self) -> None:
        self._cursor = 0

    # ---- QC + skip gate ----

    def _qc_passed(self, item: dict[str, Any]) -> bool:
        """True if item's ``tags`` has a {category: 采检, tag: 通过} entry."""
        tags = item.get("tags")
        if not isinstance(tags, list):
            return False
        for t in tags:
            if isinstance(t, dict) and t.get("category") == QC_CATEGORY \
                    and t.get("tag") == QC_PASS_TAG:
                return True
        return False

    def _apply_gate(self, output_path: Path) -> None:
        """Apply the QC gate, enrich with prior delivery data, and skip-gate."""
        kept: list[dict[str, Any]] = []

        for item in self._data:
            # Rule QC (fixed, first): only 采检通过 episodes proceed.
            if not self._qc_passed(item):
                self.skipped_count += 1
                continue

            if not item.get("episode_id"):
                # No stable key → can't look up prior results; feed it through
                # (the saver raises on the missing episode_id when processed).
                kept.append(item)
                continue

            key = layout.episode_key(item)
            # Delivery lives in a source-mirroring dir keyed off episode_link; a
            # malformed link means we can't locate a prior delivery, so treat it
            # as not-yet-delivered (empty) rather than failing the whole load.
            try:
                delivery = self._read_json(layout.delivery_json_path(output_path, item))
            except ValueError:
                delivery = {}
            section = self._task_section(output_path, key)

            # Rule 0: current task marked this item invalid last run → re-run.
            # Must precede Rule 1 (the failing task also wrote delivery
            # is_valid=False, which would otherwise skip it here).
            if section is not None and section.get("is_valid") is False:
                kept.append({**item, **delivery})
                continue

            # Rule 1: upstream judged the whole episode invalid.
            if delivery.get("is_valid") is False:
                self.skipped_count += 1
                continue

            # Rule 2: this task already ran successfully (unless overwrite).
            if not self._overwrite and section is not None:
                self.skipped_count += 1
                continue

            kept.append({**item, **delivery})

        self._data = kept

    def _task_section(self, output_path: Path, key: str) -> Optional[dict[str, Any]]:
        """Current task's own info section, or ``None`` if it never ran."""
        if not self._task_name:
            return None
        log_data = self._read_json(layout.info_dir(output_path) / f"{key}.json")
        if self._info_section is not None:
            section = log_data.get(self._info_section, {})
            if not isinstance(section, dict):
                return None
            rec = section.get(self._task_name)
        else:
            rec = log_data.get(self._task_name)
        return rec if isinstance(rec, dict) else None

    def _read_json(self, path: Path) -> dict[str, Any]:
        """Read a JSON object at *path*; return ``{}`` if absent or corrupt."""
        if not path.exists():
            return {}
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            self._logger.warning("Failed to read %s, treating as empty", path)
            return {}
        return data if isinstance(data, dict) else {}

    def _load(self) -> None:
        """Read every source, concatenate in order, dedup by ``episode_id``.

        Items without an ``episode_id`` can't collide on the identity key, so
        they are always kept. Among items that share an ``episode_id`` the
        first occurrence (earliest source, earliest line) wins; later dupes are
        dropped with a warning.
        """
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        dupes = 0
        for src in self.sources:
            for item in self._read_source(src):
                ep = item.get("episode_id")
                if ep:
                    if ep in seen:
                        dupes += 1
                        continue
                    seen.add(ep)
                merged.append(item)
        if dupes:
            self._logger.warning(
                "Dropped %d duplicate item(s) by episode_id while merging %d source(s)",
                dupes, len(self.sources),
            )
        self._data = merged

    def _read_source(self, source: Path) -> list[dict[str, Any]]:
        if not source.is_file():
            raise FileNotFoundError(f"Source not found or not a file: {source}")
        suffix = source.suffix.lower()
        if suffix == ".jsonl":
            return self._read_jsonl(source)
        if suffix == ".json":
            return self._read_json_array(source)
        raise ValueError(
            f"Unsupported file format '{source.suffix}' for {source}. "
            "Expected .json (JSON array) or .jsonl"
        )

    @staticmethod
    def _read_json_array(file_path: Path) -> list[dict[str, Any]]:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(
                f"Expected a JSON array in {file_path}, got {type(data).__name__}"
            )
        return data

    @staticmethod
    def _read_jsonl(file_path: Path) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"Entry #{idx} in {file_path.name} is not a JSON object "
                        f"(got {type(obj).__name__})"
                    )
                items.append(obj)
        return items

    def __repr__(self) -> str:
        srcs = [str(s) for s in self.sources]
        src_repr = repr(srcs[0]) if len(srcs) == 1 else repr(srcs)
        return (
            f"DataLoader(source={src_repr}, "
            f"total={self.total_count}, skipped={self.skipped_count}, "
            f"remaining={self.remaining_count})"
        )

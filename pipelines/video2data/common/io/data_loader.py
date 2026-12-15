"""
DataLoader module - loads JSON/JSONL input and decides which items to feed to
the current task.

The loader never deletes data. It:

1. Loads every item from the source file (``total_count``).
2. Optionally enriches each item with prior **delivery** data from
   ``output_path/output/<stem>.json`` (delivery fields take precedence).
3. Applies a **skip gate** (when ``output_path`` is given) that decides which
   items the current task should process — without removing anything on disk:

   * Rule 1: the item's delivery file has top-level ``is_valid == False``
     (an upstream task judged the whole video invalid) → skip.
   * Rule 2: ``overwrite=False`` and the item's bookkeeping
     (``output_path/log/info/<stem>.json``) already contains
     ``info_section -> task_name`` → skip (this task already ran for it).
   * ``overwrite=True`` disables Rule 2 (re-run from scratch) but Rule 1 still
     applies.

   Skipped items are counted in ``skipped_count`` and excluded from
   ``fetch()`` / ``fetch_all()``; their on-disk JSON is left untouched.

Usage:
    from video2data.common.io import DataLoader

    loader = DataLoader(
        "data/items.json",
        output_path=Path("output/"),
        task_name="format_convert",
        info_section="acquisition_info",
        overwrite=False,
    )
    print(loader.total_count, loader.skipped_count)
    items = loader.fetch_all()   # only the items to process this run
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional, Union

from video2data.common.utils.logger import get_logger
from video2data.common.io import layout

logger = get_logger("video2data.common.data_loader")


class DataLoader:
    """Load data and gate which items the current task should process.

    Attributes:
        source: The original path passed to the constructor.
        total_count: Total number of items loaded from the source file
            (counted before gating).
        skipped_count: Number of items the skip gate excluded from processing.
        remaining_count: Number of processable items not yet fetched.
    """

    def __init__(
        self,
        source: Union[str, Path],
        output_path: Optional[Path] = None,
        *,
        task_name: Optional[str] = None,
        info_section: Optional[str] = None,
        overwrite: bool = False,
    ) -> None:
        """
        Args:
            source: Path to a .json file (JSON array) or a .jsonl file.
            output_path: Optional output directory. When provided, items are
                enriched with prior delivery data and run through the skip gate.
            task_name: Current task's name; required for Rule 2 of the skip gate.
            info_section: Section under which this task's bookkeeping is stored
                in ``log/<stem>.json`` (e.g. ``"acquisition_info"``).
            overwrite: When ``True``, do not skip already-processed items
                (Rule 2 disabled). Rule 1 (upstream-invalid) still applies.
        """
        self.source: Path = Path(source)
        self._data: list[dict[str, Any]] = []
        self._cursor: int = 0
        self._total: int = 0
        self.skipped_count: int = 0
        self._task_name = task_name
        self._info_section = info_section
        self._overwrite = overwrite
        self._logger: logging.Logger = get_logger(f"data_loader.{self.source.stem}")

        self._load()
        self._total = len(self._data)
        if output_path is not None:
            self._apply_gate(Path(output_path))
        self._logger.info(
            "Loaded %d items from %s (%d skipped)",
            self._total, str(self.source), self.skipped_count,
        )

    # ---- public properties ----

    @property
    def total_count(self) -> int:
        """Total number of items loaded from the source (before gating)."""
        return self._total

    @property
    def remaining_count(self) -> int:
        """Number of processable items that have not yet been fetched."""
        return max(0, len(self._data) - self._cursor)

    @property
    def has_data(self) -> bool:
        """True if there are still unfetched processable items remaining."""
        return self.remaining_count > 0

    # ---- public methods ----

    def fetch(self, n: int = 1) -> list[dict[str, Any]]:
        """Fetch the next *n* processable items.

        Args:
            n: Number of items to fetch. Defaults to 1.

        Returns:
            A list of up to *n* items. Fewer items are returned when the
            processable set is exhausted (including an empty list).
        """
        if n <= 0:
            raise ValueError(f"fetch count must be positive, got {n}")

        batch = self._data[self._cursor : self._cursor + n]
        self._cursor += len(batch)
        self._logger.debug(
            "Fetched %d items, %d remaining", len(batch), self.remaining_count
        )
        return batch

    def fetch_all(self) -> list[dict[str, Any]]:
        """Fetch all remaining processable items at once."""
        if self.remaining_count == 0:
            return []
        return self.fetch(n=self.remaining_count)

    def reset(self) -> None:
        """Reset the internal cursor so ``fetch()`` starts from the beginning."""
        self._cursor = 0
        self._logger.debug("Cursor reset; %d items available", self.remaining_count)

    # ---- internal loading logic ----

    def _load(self) -> None:
        """Load data from the source file."""
        if not self.source.is_file():
            raise FileNotFoundError(f"Source not found or not a file: {self.source}")
        self._load_from_file(self.source)

    def _load_from_file(self, file_path: Path) -> None:
        """Load data from a single .json (array) or .jsonl file.

        Raises:
            ValueError: If the file suffix is not ``.json`` or ``.jsonl``.
        """
        suffix = file_path.suffix.lower()
        if suffix == ".jsonl":
            self._data = self._read_jsonl(file_path)
        elif suffix == ".json":
            self._data = self._read_json_array(file_path)
        else:
            raise ValueError(
                f"Unsupported file format '{file_path.suffix}'. "
                "Expected .json (JSON array) or .jsonl"
            )

    # ---- enrichment + skip gate ----

    def _apply_gate(self, output_path: Path) -> None:
        """Enrich items with prior delivery data and apply the skip gate.

        Builds the processable set in ``self._data``; skipped items are counted
        in ``self.skipped_count`` and dropped from the set (but never from disk).
        """
        kept: list[dict[str, Any]] = []
        delivery_dir = layout.output_data_dir(output_path)

        for item in self._data:
            if not item.get("video_id"):
                # No stable key → can't look up prior results; feed it through
                # (the saver raises on the missing video_id when it's processed).
                kept.append(item)
                continue

            key = layout.video_key(item)
            delivery = self._read_json(delivery_dir / f"{key}.json")
            section = self._task_section(output_path, key)

            # Rule 0: the current task itself marked this item invalid last run
            # → re-run it. Must precede Rule 1: the failing task also wrote
            # delivery is_valid=False, which would otherwise skip it here.
            if section is not None and section.get("is_valid") is False:
                kept.append({**item, **delivery})
                continue

            # Rule 1: upstream judged the whole video invalid.
            if delivery.get("is_valid") is False:
                self.skipped_count += 1
                continue

            # Rule 2: this task already ran successfully (unless overwrite).
            if not self._overwrite and section is not None:
                self.skipped_count += 1
                continue

            # Enrich: input fills in, delivery fields take precedence.
            kept.append({**item, **delivery})

        self._data = kept

    def _task_section(self, output_path: Path, key: str) -> Optional[dict[str, Any]]:
        """Current task's own info section, or ``None`` if it never ran.

        ``None`` distinguishes "task key absent" from "present but empty", which
        Rule 2 relies on to decide whether the task already processed the item.
        """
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

    # ---- static parsing helpers ----

    @staticmethod
    def _read_json_array(file_path: Path) -> list[dict[str, Any]]:
        """Read a JSON file containing a top-level array of objects.

        Raises:
            ValueError: If the top-level element is not a list.
        """
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(
                f"Expected a JSON array in {file_path}, got {type(data).__name__}"
            )

        return data

    @staticmethod
    def _read_jsonl(file_path: Path) -> list[dict[str, Any]]:
        """Read a JSONL file where each line is a standalone JSON object.

        Raises:
            ValueError: If any non-empty line is not a JSON object.
        """
        items: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue  # skip blank lines
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"Entry #{idx} in {file_path.name} is not a JSON object "
                        f"(got {type(obj).__name__})"
                    )
                items.append(obj)
        return items

    def __repr__(self) -> str:
        return (
            f"DataLoader(source={str(self.source)!r}, "
            f"total={self.total_count}, skipped={self.skipped_count}, "
            f"remaining={self.remaining_count})"
        )

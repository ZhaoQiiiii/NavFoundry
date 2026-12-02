"""Path scanning and formatting helpers."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from wm_pipeline.tasks.acquisition.data_convert.format_utils import SKIP_DIR_NAMES
from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


class PathMixin:
    def walk_files(self, root: Path) -> Iterable[Path]:
        if root.is_file():
            yield root.resolve()
            return
        for dirpath, dirnames, filenames in os.walk(root):
            walk_root = root.resolve()
            dirnames[:] = [
                d
                for d in dirnames
                if not self.should_skip_dir((Path(dirpath) / d).resolve(), walk_root)
            ]
            for name in filenames:
                yield (Path(dirpath) / name).resolve()

    def should_skip_dir(self, path: Path, walk_root: Path) -> bool:
        if path.name in SKIP_DIR_NAMES:
            return True
        if self.is_relative_to(path, self.output_root) and not self.is_relative_to(
            walk_root, self.output_root
        ):
            return True
        return False

    def dedupe_rows(self, rows: Sequence[ManifestRow]) -> List[ManifestRow]:
        unique: Dict[Tuple[str, str], ManifestRow] = {}
        for row in rows:
            unique[(row.file_path, row.video_path)] = row
        return list(unique.values())

    def unique_existing_paths(self, paths: Sequence[Path]) -> List[Path]:
        unique = []
        seen = set()
        for path in paths:
            resolved = path.resolve()
            if resolved in seen:
                continue
            if not resolved.exists():
                self.warnings.append(f"input path does not exist: {path}")
                continue
            unique.append(resolved)
            seen.add(resolved)
        return unique

    def slug_for(self, path: Path) -> str:
        digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
        return f"{self.clean_name(path.stem)}_{digest}"

    def clean_name(self, value: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)[:120]

    def natural_sort_key(self, value: object) -> Tuple[object, ...]:
        text = str(value)
        return tuple(
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)
        )

    def normalize_match_key(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", value.lower())

    def format_path(self, path: Path) -> str:
        resolved = path.resolve()
        if self.path_style == "relative":
            try:
                return resolved.relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                return resolved.as_posix()
        return resolved.as_posix()

    def is_relative_to(self, path: Path, parent: Path) -> bool:
        try:
            path.relative_to(parent.resolve())
            return True
        except ValueError:
            return False

"""Archive discovery and extraction for dataset conversion."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from wm_pipeline.tasks.acquisition.data_convert.extract_utils import (
    extract_archive,
    is_archive as is_archive_file,
)


class ArchiveDiscoveryMixin:
    def register_extracted_source(self, extracted_root: Path, archive: Path) -> None:
        self.extracted_sources[extracted_root.resolve()] = archive.resolve()

    def source_file_path(self, path: Path) -> str:
        resolved = path.resolve()
        matches = [
            (extracted_root, source)
            for extracted_root, source in self.extracted_sources.items()
            if self.is_relative_to(resolved, extracted_root)
        ]
        if not matches:
            return self.format_path(resolved)
        _, source = max(matches, key=lambda item: len(item[0].parts))
        return self.format_path(source)

    def discover_scan_roots(self, extract_archives: Optional[bool] = None) -> List[Path]:
        roots = self.unique_existing_paths(self.input_roots)
        should_extract = self.extract_archives if extract_archives is None else extract_archives
        if not should_extract:
            return roots

        queue = list(roots)
        seen_archives = set()
        while queue:
            root = queue.pop(0)
            for archive in self.walk_files(root):
                archive = archive.resolve()
                if archive in seen_archives or not self.is_archive(archive):
                    continue
                seen_archives.add(archive)
                for extracted_root in self.extract_one_archive(archive):
                    if extracted_root not in roots:
                        roots.append(extracted_root)
                        queue.append(extracted_root)
        return roots

    def extract_one_archive(self, path: Path) -> List[Path]:
        extracted_roots: List[Path] = []
        dest = self.unpacked_root / self.slug_for(path)
        marker = dest / ".extract_done"
        if marker.exists():
            self.register_extracted_source(dest, path)
            return [dest.resolve()]
        dest.mkdir(parents=True, exist_ok=True)
        try:
            if not extract_archive(path, dest):
                return []
            marker.touch()
            self.register_extracted_source(dest, path)
            extracted_roots.append(dest.resolve())
        except Exception as exc:
            self.warnings.append(f"failed to extract archive {path}: {exc}")
        return extracted_roots

    def is_archive(self, path: Path) -> bool:
        return is_archive_file(path)

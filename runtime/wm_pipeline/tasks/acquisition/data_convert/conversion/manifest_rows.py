"""Manifest row builders for converted media."""

from __future__ import annotations

import hashlib
from pathlib import Path

from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


class ManifestRowMixin:
    def build_manifest_row(
        self, file_path: str, video_path: Path, camera_pose_path: str = ""
    ) -> ManifestRow:
        return ManifestRow(
            video_id=self.file_md5(video_path),
            file_path=file_path,
            video_path=self.format_path(video_path),
            camera_pose_path=camera_pose_path,
            type="video",
            data_source=self.data_source,
            data_type=self.data_type,
            gt_version=self.gt_version,
        )

    def file_md5(self, path: Path) -> str:
        digest = hashlib.md5()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

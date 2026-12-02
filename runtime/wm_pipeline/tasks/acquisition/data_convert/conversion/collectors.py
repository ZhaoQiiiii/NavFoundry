"""Media row collectors for dataset conversion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

from wm_pipeline.tasks.acquisition.data_convert.format_utils import IMAGE_EXTS, VIDEO_EXTS
from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


class MediaCollectorMixin:
    def collect_video_rows(self, roots: Sequence[Path]) -> List[ManifestRow]:
        rows: List[ManifestRow] = []
        for root in roots:
            for video in self.walk_files(root):
                if video.suffix.lower() not in VIDEO_EXTS:
                    continue
                out_video = self.materialize_video(video)
                pose = self.find_pose_for_video(video)
                rows.append(
                    self.build_manifest_row(
                        file_path=self.source_file_path(video),
                        video_path=out_video,
                        camera_pose_path=self.format_path(pose) if pose else "",
                    )
                )
        return rows

    def collect_image_sequence_rows(self, roots: Sequence[Path]) -> List[ManifestRow]:
        rows: List[ManifestRow] = []
        seen_dirs = set()
        for root in roots:
            for dirpath, dirnames, filenames in os.walk(root):
                walk_root = root.resolve()
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not self.should_skip_dir((Path(dirpath) / d).resolve(), walk_root)
                ]
                image_files = [
                    Path(dirpath) / name
                    for name in filenames
                    if Path(name).suffix.lower() in IMAGE_EXTS
                ]
                if len(image_files) < self.min_sequence_images:
                    continue
                frame_dir = Path(dirpath).resolve()
                if frame_dir in seen_dirs:
                    continue
                seen_dirs.add(frame_dir)
                video = self.frames_to_video(
                    sorted(image_files, key=self.natural_sort_key),
                    frame_dir,
                )
                if video is None:
                    continue
                pose = self.find_pose_for_image_dir(frame_dir)
                rows.append(
                    self.build_manifest_row(
                        file_path=self.source_file_path(frame_dir),
                        video_path=video,
                        camera_pose_path=self.format_path(pose) if pose else "",
                    )
                )
        return rows

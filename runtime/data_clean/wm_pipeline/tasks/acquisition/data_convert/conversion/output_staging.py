"""Stage image-sequence conversion on vePFS, then move artifacts to final output."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Sequence

from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


def staged_work_root(tmp_root: Path, dataset_name: str) -> Path:
    return (tmp_root / dataset_name).resolve()


def remap_path(path: str, work_root: Path, final_root: Path) -> str:
    resolved = Path(path).resolve()
    if not str(resolved).startswith(str(work_root)):
        return path
    return (final_root / resolved.relative_to(work_root)).as_posix()


def publish_staged_output(
    work_root: Path,
    final_root: Path,
    rows: Sequence[ManifestRow],
) -> List[ManifestRow]:
    work_root = work_root.resolve()
    final_root = final_root.resolve()
    final_root.mkdir(parents=True, exist_ok=True)

    for subdir in ("videos", "camera_poses"):
        src_dir = work_root / subdir
        if not src_dir.is_dir():
            continue
        dest_dir = final_root / subdir
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.iterdir()):
            if src.is_file():
                shutil.move(src, dest_dir / src.name)

    return [
        ManifestRow(
            video_id=row.video_id,
            file_path=row.file_path,
            video_path=remap_path(row.video_path, work_root, final_root),
            camera_pose_path=(
                remap_path(row.camera_pose_path, work_root, final_root)
                if row.camera_pose_path
                else ""
            ),
            type=row.type,
            data_source=row.data_source,
            data_type=row.data_type,
            gt_version=row.gt_version,
        )
        for row in rows
    ]

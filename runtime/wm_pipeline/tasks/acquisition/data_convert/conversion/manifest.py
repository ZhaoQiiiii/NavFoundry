"""Manifest row model for acquisition conversion output."""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ManifestRow:
    video_id: str
    file_path: str
    video_path: str
    camera_pose_path: str
    type: str
    data_source: str
    data_type: str
    gt_version: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "video_id": self.video_id,
                "file_path": self.file_path,
                "video_path": self.video_path,
                "camera_pose_path": self.camera_pose_path,
                "type": self.type,
                "data_source": self.data_source,
                "data_type": self.data_type,
                "gt_version": self.gt_version,
            },
            ensure_ascii=False,
        )

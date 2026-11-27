"""Main converter orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from wm_pipeline.tasks.acquisition.data_convert.format_utils import (
    Hdf5FormatMixin,
    McapFormatMixin,
    PoseFormatMixin,
    VideoFormatMixin,
)
from wm_pipeline.tasks.acquisition.data_convert.conversion import (
    ArchiveDiscoveryMixin,
    ManifestRow,
    ManifestRowMixin,
    MediaCollectorMixin,
    PathMixin,
)


class Converter(
    ArchiveDiscoveryMixin,
    MediaCollectorMixin,
    ManifestRowMixin,
    PathMixin,
    VideoFormatMixin,
    Hdf5FormatMixin,
    McapFormatMixin,
    PoseFormatMixin,
):
    COLLECTOR_METHODS = {
        "collect_video": "collect_video_rows",
        "collect_image_sequence": "collect_image_sequence_rows",
        "collect_hdf5": "collect_hdf5_rows",
        "collect_mcap": "collect_mcap_rows",
    }
    METHOD_WORKFLOWS = {
        "auto": (
            "extract_archives",
            "collect_video",
            "collect_image_sequence",
            "collect_hdf5",
            "collect_mcap",
        ),
        "image_sequence_to_video": ("collect_image_sequence",),
        "archive_image_sequence_to_video_with_transforms": (
            "extract_archives",
            "collect_image_sequence",
        ),
        "video_with_csv_npz_pose": ("collect_video",),
        "mcap_stream_to_video_with_pose": ("collect_mcap",),
        "video_with_hdf5_sidecar": ("collect_video",),
    }

    def __init__(
        self,
        input_roots: Sequence[Path],
        output_root: Path,
        fps: float,
        min_sequence_images: int,
        extract_archives: bool,
        copy_videos: bool,
        path_style: str,
        data_source: str,
        data_type: str,
        gt_version: str,
        method: str,
    ) -> None:
        self.input_roots = [p.resolve() for p in input_roots]
        self.output_root = output_root.resolve()
        self.unpacked_root = self.output_root / "unpacked"
        self.video_root = self.output_root / "videos"
        self.pose_root = self.output_root / "camera_poses"
        self.fps = fps
        self.min_sequence_images = min_sequence_images
        self.extract_archives = extract_archives
        self.copy_videos = copy_videos
        self.path_style = path_style
        self.data_source = data_source
        self.data_type = data_type
        self.gt_version = gt_version
        self.method = method
        self.warnings: List[str] = []
        self.pose_cache = {}
        self.pose_files: List[Path] = []
        self.pose_stem_index: Dict[str, List[Path]] = {}
        self.csv_camera_index: Dict[str, List[Path]] = {}
        self.scan_roots: List[Path] = []
        self.scan_root_set = set()
        self.extracted_sources: Dict[Path, Path] = {}

    def run(self, method: Optional[str] = None) -> List[ManifestRow]:
        workflow = self.workflow_steps(method if method is not None else self.method)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.video_root.mkdir(parents=True, exist_ok=True)
        self.pose_root.mkdir(parents=True, exist_ok=True)
        scan_roots = self.discover_scan_roots(extract_archives="extract_archives" in workflow)
        self.scan_roots = scan_roots
        self.scan_root_set = {p.resolve() for p in scan_roots}

        self.csv_camera_index = self.build_csv_camera_index(scan_roots)
        self.build_pose_indexes(scan_roots)
        rows: List[ManifestRow] = []
        for step in workflow:
            collector_method = self.COLLECTOR_METHODS.get(step)
            if collector_method is None:
                continue
            rows.extend(getattr(self, collector_method)(scan_roots))

        rows = self.dedupe_rows(rows)
        rows.sort(key=lambda r: (r.type, r.file_path, r.video_path))
        return rows

    def workflow_steps(self, method: str) -> Sequence[str]:
        method = str(method or "auto")
        if method not in self.METHOD_WORKFLOWS:
            available = ", ".join(sorted(self.METHOD_WORKFLOWS))
            raise ValueError(f"unknown conversion method '{method}'. Available: {available}")
        return self.METHOD_WORKFLOWS[method]

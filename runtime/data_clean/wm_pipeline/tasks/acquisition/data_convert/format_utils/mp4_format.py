"""Video and image-sequence utilities."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from wm_pipeline.tasks.acquisition.data_convert.format_utils import IMAGE_EXTS, VIDEO_EXTS


class VideoFormatMixin:
    def materialize_video(self, video: Path) -> Path:
        if not self.copy_videos:
            return video.resolve()
        dest = self.video_root / f"{self.slug_for(video)}{video.suffix.lower()}"
        if not dest.exists():
            shutil.copy2(video, dest)
        return dest

    def frames_to_video(self, frames: Sequence[Path], frame_dir: Path) -> Optional[Path]:
        out = self.video_root / f"{self.slug_for(frame_dir)}.mp4"
        if out.exists():
            return out
        first = self.imread(frames[0])
        if first is None:
            self.warnings.append(f"failed to read first frame in {frame_dir}")
            return None
        height, width = first.shape[:2]
        temp_out = self.temp_video_path(out)
        writer = cv2.VideoWriter(
            str(temp_out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            self.warnings.append(f"failed to create video writer for {out}")
            return None
        try:
            for frame in frames:
                image = self.imread(frame)
                if image is None:
                    self.warnings.append(f"skipped unreadable frame {frame}")
                    continue
                if image.shape[:2] != (height, width):
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(image)
        finally:
            writer.release()
        shutil.move(str(temp_out), out)
        return out

    def array_sequence_to_video(self, ds, out: Path) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        first = np.asarray(ds[0])
        height, width = first.shape[:2]
        temp_out = self.temp_video_path(out)
        writer = cv2.VideoWriter(
            str(temp_out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        try:
            for i in range(ds.shape[0]):
                frame = np.asarray(ds[i])
                frame = self.normalize_image_array(frame)
                writer.write(frame)
        finally:
            writer.release()
        shutil.move(str(temp_out), out)

    def transcode_video_file(self, input_video: Path, output_mp4: Path) -> bool:
        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return False
        height, width = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-6 or fps > 240:
            fps = self.fps
        temp_out = self.temp_video_path(output_mp4)
        writer = cv2.VideoWriter(
            str(temp_out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            return False
        try:
            writer.write(frame)
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(frame)
        finally:
            writer.release()
            cap.release()
        shutil.move(str(temp_out), output_mp4)
        return True

    def normalize_image_array(self, frame: np.ndarray) -> np.ndarray:
        if frame.dtype != np.uint8:
            max_value = float(np.nanmax(frame)) if frame.size else 1.0
            if max_value <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def media_size(self, media_hint: Optional[Path]) -> Tuple[Optional[int], Optional[int]]:
        if media_hint is None:
            return None, None
        media_hint = media_hint.resolve()
        if media_hint.is_dir():
            for image in sorted(
                [p for p in media_hint.iterdir() if p.suffix.lower() in IMAGE_EXTS],
                key=self.natural_sort_key,
            ):
                frame = self.imread(image)
                if frame is not None:
                    height, width = frame.shape[:2]
                    return width, height
            return None, None
        if media_hint.suffix.lower() in IMAGE_EXTS:
            frame = self.imread(media_hint)
            if frame is not None:
                height, width = frame.shape[:2]
                return width, height
            return None, None
        if media_hint.suffix.lower() in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(media_hint))
            if cap.isOpened():
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                if width > 0 and height > 0:
                    return width, height
            cap.release()
        return None, None

    def imread(self, path: Path) -> Optional[np.ndarray]:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def temp_video_path(self, target: Path) -> Path:
        temp_dir = Path(tempfile.gettempdir()) / "acquisition_data_convert_video_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir / f"{target.stem}_{os.getpid()}.mp4"


def read_image(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def video_size(path: Path) -> Tuple[Optional[int], Optional[int]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (width or None), (height or None)

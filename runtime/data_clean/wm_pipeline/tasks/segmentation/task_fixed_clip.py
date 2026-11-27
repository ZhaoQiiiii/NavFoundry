"""Fixed-length video segmentation operator.

Slices each video into fixed-length clips (logical index ranges written to the
top-level ``segments`` field) and extracts a few representative frames per clip
for downstream operators.
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.base_task import BaseTask
from common import DataSaver
from common import layout


class FixedClipTask(BaseTask):
    def __init__(self, input_path: Path, output_path: Path, **kwargs: Any) -> None:
        self._input_path = input_path
        self._output_path = output_path
        super().__init__(name="clip", config=kwargs)
        self.clip_len = int(self.config.get("clip_len", 81))
        self.num_sample_frames = int(self.config.get("num_sample_frames", 8))
        # Persist task params so they survive worker re-init in BaseTask.run(),
        # which rebuilds the task from {input_path, output_path, **self.params}.
        self.params.update(
            clip_len=self.clip_len,
            num_sample_frames=self.num_sample_frames,
        )
        self.saver = DataSaver(self.output_path, info_section="segmentation_info")

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path

    # ---- main entry ----

    def process_once(self, item: dict) -> Any:
        video_path_str = item.get("video_path", None)
        if video_path_str is None:
            return self._fail(item, "missing video_path")

        total_frames = self._frame_count(Path(video_path_str))
        if total_frames <= 0:
            return self._fail(item, "unreadable video")

        n_full = total_frames // self.clip_len
        remainder = total_frames % self.clip_len

        segments = [
            {"segment_id": self._clip_name(i),
             "start_idx": i * self.clip_len,
             "end_idx": i * self.clip_len + self.clip_len - 1,
             "is_valid": True}
            for i in range(n_full)
        ]
        # Trailing frames that don't fill a whole clip are still recorded as a
        # segment, but marked invalid so downstream operators skip it.
        if remainder > 0:
            segments.append(
                {"segment_id": self._clip_name(n_full),
                 "start_idx": n_full * self.clip_len,
                 "end_idx": total_frames - 1,
                 "is_valid": False}
            )

        # Only the full (valid) clips get frames extracted; the invalid tail
        # clip is skipped (n_full == 0 extracts nothing).
        stem = layout.video_key(item)
        n_extracted = self._extract_frames(Path(video_path_str), stem, n_full)

        is_valid = n_full > 0
        result_data: dict = {"segments": segments}
        self.saver.save_result(item, result_data, is_valid=is_valid)
        self.saver.save_info(
            item, self.name,
            {"n_clips": n_full, "n_frames_extracted": n_extracted},
            is_valid=is_valid,
            invalid_reason="" if is_valid else "video too short",
        )
        return {**item, **result_data, "is_valid": is_valid}

    # ---- helpers ----

    def _fail(self, item: dict, reason: str) -> None:
        self.saver.save_info(
            item, self.name, {"n_clips": 0, "n_frames_extracted": 0},
            is_valid=False, invalid_reason=reason,
        )
        self.saver.save_result(item, is_valid=False)
        return None

    def _frame_count(self, video_path: Path) -> int:
        if not video_path.is_file():
            return 0
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n

    def _clip_name(self, clip_id: int) -> str:
        """Folder/segment name for a clip, e.g. ``clip_0000``."""
        return f"clip_{clip_id:04d}"

    def _clip_local_indices(self) -> np.ndarray:
        """Local frame indices kept per clip: first, last, evenly-spaced middle."""
        return np.unique(
            np.linspace(0, self.clip_len - 1, self.num_sample_frames)
            .round().astype(int)
        )

    def _extract_frames(self, video_path: Path, stem: str, n_clips: int) -> int:
        """Decode once and save sampled frames as lossless PNG to ``frames/<stem>/clip_XXXX/``."""
        local = self._clip_local_indices()
        # Map every needed global frame index to its clip id.
        wanted: dict[int, int] = {}
        for clip_id in range(n_clips):
            base = clip_id * self.clip_len
            for loc in local:
                wanted[base + int(loc)] = clip_id
        if not wanted:
            return 0
        last_needed = max(wanted)

        frames_root = self.output_path / "frames" / stem
        cap = cv2.VideoCapture(str(video_path))
        saved = 0
        idx = 0
        try:
            while idx <= last_needed:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                clip_id = wanted.get(idx)
                if clip_id is not None:
                    clip_dir = frames_root / self._clip_name(clip_id)
                    clip_dir.mkdir(parents=True, exist_ok=True)
                    out_file = clip_dir / f"{idx:08d}.png"
                    cv2.imwrite(str(out_file), frame)  # lossless PNG, default compression
                    saved += 1
                idx += 1
        finally:
            cap.release()
        return saved

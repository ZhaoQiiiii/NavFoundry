import cv2
from pathlib import Path
from typing import Any

from core.base_task import BaseTask
from common import DataSaver


class FormatConvertTask(BaseTask):
    def __init__(self, input_path: Path, output_path: Path, **kwargs: Any) -> None:
        self._input_path = input_path
        self._output_path = output_path
        # Pass kwargs as config so BaseTask can read num_workers, device, etc.
        super().__init__(name="format_convert", config=kwargs)
        # Override saver with section-aware DataSaver
        self.saver = DataSaver(self.output_path, info_section="acquisition_info")

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path

    def process_once(self, item: dict) -> Any:
        video_path_str = item.get("video_path", None)
        if video_path_str is None:
            self.saver.save_info(
                item, self.name, {"format_convert": False},
                is_valid=False, invalid_reason="missing video_path",
            )
            self.saver.save_result(item, is_valid=False)
            return None

        can_read = self.can_read_video(Path(video_path_str))
        self.saver.save_info(
            item, self.name, {"format_convert": True},
            is_valid=can_read,
            invalid_reason="" if can_read else "unreadable video",
        )
        self.saver.save_result(item, is_valid=can_read)
        return item

    def can_read_video(self, video_path: Path) -> bool:
        if not video_path.exists() or not video_path.is_file():
            return False

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return False

        ok = False
        for _ in range(3):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                ok = True
                break

        cap.release()
        return ok

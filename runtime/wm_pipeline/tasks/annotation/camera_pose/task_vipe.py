"""Vipe camera-trajectory estimation operator (whole-video).

One implementation of the ``camera_pose`` category — camera-trajectory
estimation via vipe. Other estimators may join this category later; this
operator owns the vipe-specific path, hence the vipe-specific name, while the
delivery contract (``camera_pose`` info section, ``camera_pose_path`` field,
``camera_pose/<id>.txt`` output) stays category-generic.

Runs vipe on each video to estimate per-frame camera poses, writes a 19-dim
CameraCtrl txt to ``output_dir/camera_pose/<video_id>.txt``, and backfills the
``camera_pose_path`` delivery field for downstream locomotion captioning.

vipe runs in-process via ``utils/vipe_runner`` (which imports the
``submodules/vipe`` source lazily). Pose math lives in ``utils/pose_to_txt``.

Failure (missing video, vipe error, empty poses) marks the whole video
``is_valid=False`` so later tasks skip it, and records the reason under
``annotation_info.camera_pose``.

Config keys (under ``tasks.<name>`` in the workflow config):
- ``runtime`` (required): ``dict(num_workers, device, workers_per_gpu, overwrite)``.
- ``vipe_root`` (optional, default ``"submodules/vipe"``): vipe source location.
- ``pipeline`` (optional, default ``"default"``): vipe pipeline config name.
- ``frame_start`` / ``frame_end`` / ``frame_skip`` / ``cached``: stream params.
- ``vipe_overrides`` (optional dict): Hydra dot-path overrides into vipe's
  ``pipeline.*`` config (e.g. ``{"init.intrinsics": "geocalib"}``).
"""

from pathlib import Path
from typing import Any

from core.base_task import BaseTask
from common import DataSaver
from common import layout

from wm_pipeline.tasks.annotation.camera_pose.utils import pose_to_txt
from wm_pipeline.tasks.annotation.camera_pose.utils import vipe_runner

SECTION = "annotation_info"


class VipeTask(BaseTask):
    def __init__(self, input_path: Path, output_path: Path, **kwargs: Any) -> None:
        self._input_path = Path(input_path)
        self._output_path = Path(output_path)
        super().__init__(name="camera_pose", config=kwargs)
        self.saver = DataSaver(self.output_path, info_section=SECTION)

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path
        cfg = self.config
        # Persist everything process_once reads so spawn workers (which rebuild
        # from {input_path, output_path, **self.params}) see the same values.
        self.params["vipe_root"] = cfg.get("vipe_root", "submodules/vipe")
        self.params["pipeline"] = cfg.get("pipeline", "default")
        self.params["frame_start"] = int(cfg.get("frame_start", 0))
        self.params["frame_end"] = int(cfg.get("frame_end", -1))
        self.params["frame_skip"] = int(cfg.get("frame_skip", 1))
        self.params["cached"] = bool(cfg.get("cached", False))
        self.params["vipe_overrides"] = cfg.get("vipe_overrides", {}) or {}
        self.params["chunk_size"] = int(cfg.get("chunk_size", 0))
        self.params["overlap"] = int(cfg.get("overlap", 81))
        self.params["clip_align"] = int(cfg.get("clip_align", 81))

    def process_once(self, item: dict) -> Any:
        video_path_str = item.get("video_path")
        if not video_path_str:
            return self._fail(item, "missing video_path")

        key = layout.video_key(item)
        work_dir = layout.temp_dir(self.output_path) / key
        txt_path = self.output_path / "camera_pose" / f"{key}.txt"

        try:
            extrinsic, intrinsic, width, height = vipe_runner.run_single(
                Path(video_path_str),
                work_dir,
                vipe_root=self.params["vipe_root"],
                pipeline=self.params["pipeline"],
                frame_start=self.params["frame_start"],
                frame_end=self.params["frame_end"],
                frame_skip=self.params["frame_skip"],
                cached=self.params["cached"],
                vipe_overrides=self.params["vipe_overrides"],
                chunk_size=self.params["chunk_size"],
                overlap=self.params["overlap"],
                clip_align=self.params["clip_align"],
            )
        except Exception as e:  # noqa: BLE001 - degrade this video, keep worker alive
            self.logger.warning("vipe failed for %s: %s", key, e)
            return self._fail(item, f"vipe failed: {e}")

        if extrinsic.shape[0] == 0 or intrinsic.shape[0] == 0:
            return self._fail(item, "empty pose output")

        try:
            n = pose_to_txt.write_19d_txt(extrinsic, intrinsic, width, height, txt_path)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("txt write failed for %s: %s", key, e)
            return self._fail(item, f"txt write failed: {e}")

        abs_txt = str(txt_path.resolve())
        result_data = {"camera_pose_path": abs_txt}
        self.saver.save_result(item, result_data, is_valid=True)
        self.saver.save_info(
            item, self.name, {"n_frames": n}, is_valid=True,
        )
        return {**item, **result_data}

    def _fail(self, item: dict, reason: str) -> None:
        self.saver.save_info(item, self.name, is_valid=False, invalid_reason=reason)
        self.saver.save_result(item, is_valid=False)
        return None

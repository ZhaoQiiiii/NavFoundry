"""Locomotion captioning operator (segment-level).

Identical machinery to BaseCaptionTask; locomotion's only addition is a
per-segment camera-trajectory hint, injected via `_segment_extra_user` for the
subtask fields named in `camera_pose.fields`. The hint is computed from the
control pose file's rows for that segment's inclusive frame range. The
whole-video task pass is available but unused by default (config sets task=[]).

Adds the ``camera_pose`` config block (optional):
- ``use_trajectory_hint`` (optional, default False): inject a per-segment
  camera-motion summary computed from the item's ``camera_pose_path``.
- ``fields`` (required when use_trajectory_hint=True): subtask field names the
  hint is injected into.
- ``original_pose_width`` / ``original_pose_height`` (optional, default 832 /
  480): pose intrinsics calibration size.
- ``trans_threshold_m`` / ``rot_threshold_deg`` (optional, default 0.1 / 5.0):
  minimum motion to mention.
"""

from pathlib import Path

from wm_pipeline.tasks.annotation.caption.prompt import locomotion_prompt
from wm_pipeline.tasks.annotation.caption.utils import camera_pose as cp
from wm_pipeline.tasks.annotation.caption.base import BaseCaptionTask


class LocomotionCaptionTask(BaseCaptionTask):
    """Caption locomotion clips; adds a per-segment camera-trajectory hint."""

    _EXTRA_BLOCKS = ("camera_pose",)

    def _task_name(self) -> str: return "caption_locomotion"
    def _section_key(self) -> str: return "caption_locomotion"
    def _caption_type(self) -> str: return "locomotion"
    def _prompts(self) -> dict: return locomotion_prompt

    def _validate_blocks(self) -> None:
        cam = self.params.get("camera_pose", {})
        if cam.get("use_trajectory_hint", False) and not cam.get("fields"):
            raise ValueError(
                f"{self.name}: camera_pose.use_trajectory_hint=True requires camera_pose.fields=[...]")

    def _segment_extra_user(self, item: dict, seg: dict, field_name: str) -> str:
        cam = self.params.get("camera_pose", {})
        if not cam.get("use_trajectory_hint", False):
            return ""
        if field_name not in (cam.get("fields") or []):
            return ""
        ctrl_path = item.get("camera_pose_path") or item.get("control_file_path") or ""
        hint = self._camera_hint(Path(item["video_path"]), ctrl_path, seg, cam)
        if not hint:
            return ""
        return (
            "Camera trajectory (from control pose file; rig axes: +X right, "
            "+Y down, +Z forward):\n"
            f"{hint}\n"
            "Describe on-screen camera motion in natural terms consistent with "
            "the above; use the frames for subjects, appearance, and actions.")

    def _camera_hint(self, video_path: Path, ctrl_path: str, seg: dict, cam: dict) -> str:
        if not ctrl_path.strip():
            return ""
        p = Path(ctrl_path.strip())
        if not p.is_file():
            return ""
        try:
            with open(p, "r", encoding="utf-8") as f:
                lines = [ln for ln in f.readlines() if ln.strip()]
            start = int(seg.get("start_idx", 0))
            end = int(seg.get("end_idx", len(lines) - 1))
            seg_lines = lines[start:end + 1]
            if len(seg_lines) < 2:
                return ""
            pose_rows = cp.camera_lines_to_pose_array(seg_lines)
            vw, vh = cp.video_frame_size(video_path)
            c2ws = cp.relative_c2ws_cameractrl(
                pose_rows, width=max(int(vw), 1), height=max(int(vh), 1),
                original_pose_width=int(cam.get("original_pose_width", 832)),
                original_pose_height=int(cam.get("original_pose_height", 480)))
            return cp.motion_description_from_relative_c2ws(
                c2ws, is_angle_degree=True,
                trans_threshold_m=float(cam.get("trans_threshold_m", 0.1)),
                rot_threshold_deg=float(cam.get("rot_threshold_deg", 5.0)))
        except Exception:
            return ""

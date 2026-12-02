"""Bridge to the vipe SLAM pipeline using the ``submodules/vipe`` source.

This is the ONLY module that imports vipe. All vipe/torch imports live inside
``run_single`` so importing this module under the pipeline venv (py3.12, no
torch) never triggers them — test collection stays clean. (``pose_align`` is
pure numpy, so importing it at module top is safe.)

``run_single`` runs vipe on one video and returns per-frame camera poses and
intrinsics IN MEMORY via ``return_payload=True`` — the SLAM output BEFORE depth
post-processing (same dense per-frame poses, but skips the depth-alignment pass
the old ``return_output_streams`` path ran). For long videos, ``chunk_size>0``
processes the video in overlapping independent-SLAM windows (bounding host RAM,
keyframe count, and VRAM) and stitches them into one globally-consistent
trajectory via overlap-frame Umeyama alignment (see ``utils/pose_align``).
"""

import sys
from pathlib import Path

import numpy as np

from wm_pipeline.tasks.annotation.camera_pose.utils import pose_align


def _ensure_vipe_on_path(vipe_root: str) -> None:
    """Put the submodule source at the front of sys.path (source, not package)."""
    root = str(Path(vipe_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _chunk_seek_range(cs: int, ce: int, frame_start: int, frame_skip: int, real_end: int) -> range:
    """Map sampled-frame window [cs, ce) to an absolute-frame seek range."""
    real_s = frame_start + cs * frame_skip
    real_e = min(frame_start + ce * frame_skip, real_end)
    return range(real_s, real_e, frame_skip)


def _assemble_from_chunks(chunks, eff_overlap, run_chunk):
    """Run each planned chunk via ``run_chunk(cs, ce, k) -> (extr, intr)`` and
    stitch the per-chunk outputs into one global (extrinsic, intrinsic).

    ``run_chunk`` isolates the vipe boundary so this wiring is GPU-free testable.
    """
    chunk_extr: list[np.ndarray] = []
    chunk_intr: list[np.ndarray] = []
    for k, (cs, ce) in enumerate(chunks):
        extr, intr = run_chunk(cs, ce, k)
        if extr.shape[0] == 0:
            raise RuntimeError(f"chunk {k} produced no poses")
        chunk_extr.append(extr)
        chunk_intr.append(intr)
    return pose_align.assemble_chunks(chunk_extr, chunk_intr, eff_overlap)


def run_single(
    video_path: Path,
    work_dir: Path,
    *,
    vipe_root: str,
    pipeline: str = "default",
    frame_start: int = 0,
    frame_end: int = -1,
    frame_skip: int = 1,
    cached: bool = False,
    vipe_overrides: dict | None = None,
    chunk_size: int = 0,
    overlap: int = 81,
    clip_align: int = 81,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Run vipe on one video; return (extrinsic c2w (N,4,4), intrinsic (N,4), W, H).

    Raises:
        RuntimeError: if vipe produces no usable poses.
    """
    _ensure_vipe_on_path(vipe_root)

    import hydra
    import torch

    from vipe import get_config_path, make_pipeline
    from vipe.streams.raw_mp4_stream import RawMp4Stream

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    frame_start = int(frame_start)
    frame_skip = int(frame_skip)

    # Full stream first: resolves frame_end=-1 to the real count, gives true (H,W).
    full_stream = RawMp4Stream(Path(video_path), seek_range=range(frame_start, int(frame_end), frame_skip))
    height, width = full_stream.frame_size()  # NOTE: (H, W) order
    total = len(full_stream)                   # sampled frame count
    real_end = full_stream.end                 # resolved absolute end frame
    del full_stream
    if total <= 0:
        raise RuntimeError("stream resolved to zero frames")

    # Compose vipe config once. We own these output flags (in-memory only).
    overrides = [
        f"pipeline={pipeline}",
        "pipeline.output.save_artifacts=false",
        "pipeline.output.save_viz=false",
        "pipeline.output.save_slam_map=false",
        f"pipeline.output.path={work_dir}",
    ]
    for key, value in (vipe_overrides or {}).items():
        overrides.append(f"pipeline.{key}={value}")
    with hydra.initialize_config_dir(config_dir=str(get_config_path()), version_base=None):
        cfg = hydra.compose("default", overrides=overrides)

    chunks = pose_align.plan_chunks(total, chunk_size, overlap, clip_align)
    eff_overlap = (chunks[0][1] - chunks[1][0]) if len(chunks) > 1 else 0
    stem = Path(video_path).stem

    def run_chunk(cs, ce, k):
        sub = RawMp4Stream(
            Path(video_path),
            seek_range=_chunk_seek_range(cs, ce, frame_start, frame_skip, real_end),
            name=f"{stem}_chunk{k:03d}",
        )
        vipe_pipeline = make_pipeline(cfg.pipeline)
        vipe_pipeline.return_payload = True
        try:
            payload = vipe_pipeline.run(sub).payload
            if payload is None:
                raise RuntimeError("vipe returned no payload")
            extr = payload.get_view_trajectory(0).matrix().detach().cpu().numpy().astype(np.float64)
            intr = payload.intrinsics[0].detach().cpu().numpy().astype(np.float64)  # (4,) shared
            return extr, intr
        finally:
            del vipe_pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    extrinsic, intrinsic = _assemble_from_chunks(chunks, eff_overlap, run_chunk)
    if extrinsic.shape[0] == 0:
        raise RuntimeError("vipe produced no valid poses")
    return extrinsic, intrinsic, int(width), int(height)

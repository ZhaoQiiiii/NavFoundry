"""Frame source for the captioning operators.

Frames are pre-extracted by the upstream segmentation operator (FixedClipTask),
which writes them to ``output_dir/frames/<video_key>/<segment_id>/<global_idx>.png``
where ``<video_key>`` is :func:`common.data_io.layout.video_key` of the item (the
upstream md5 when present). The delivery JSON carries the soft segments at the
top level (``segments=[{segment_id, start_idx, end_idx, is_valid}]``); this module
resolves each segment's frame paths from disk by its ``segment_id``. No video
decoding happens here — the operators consume what segmentation produced.
"""

from pathlib import Path
from typing import List

from common.data_io import layout


def segment_frames(output_path: Path, item: dict, segment: dict) -> List[Path]:
    """Frame paths for one segment, sorted by filename (= global frame order).

    Resolves the per-video directory through :func:`layout.video_key` so it
    matches exactly where segmentation wrote the frames. Returns an empty list
    when the segment has no id, the segment directory is absent, or it holds no
    PNGs.
    """
    segment_id = segment.get("segment_id")
    if not segment_id:
        return []
    key = layout.video_key(item)
    seg_dir = Path(output_path) / "frames" / key / segment_id
    if not seg_dir.is_dir():
        return []
    return sorted(seg_dir.glob("*.png"))


def uniform_subset(items: List[Path], k: int) -> List[Path]:
    """Evenly pick up to ``k`` items, order preserved (k<=0 or n<=k -> all)."""
    n = len(items)
    if k <= 0 or n <= k:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    return [items[int(round(j * (n - 1) / (k - 1)))] for j in range(k)]

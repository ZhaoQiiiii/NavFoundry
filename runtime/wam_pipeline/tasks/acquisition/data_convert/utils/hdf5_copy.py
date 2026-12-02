"""Generic v1.0 convert: copy the low-dim tree verbatim + add camera images.

Ontology-agnostic. The source episode.hdf5 is UBT v1.0 (nested
/observations/<field>/<comp>, /actions/<field>/<comp>, root attrs incl.
valid_sample_count, and /metadata with camera + dim-name info). This engine:
  1. copies every low-dim dataset (all groups except /metadata and any camera
     output path) into the delivery hdf5 verbatim (path + dtype), truncated to N;
  2. encodes each mp4 declared in /metadata/cameras into observations/camera/<cam>.

No episode_info is produced: every meta field (fps, duration, resolution,
per-dim names, ...) already lives in the source hdf5 root attrs + /metadata, so
duplicating it into the delivery json would be redundant. convert() returns only
the frame count N (used for bookkeeping).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from wam_pipeline.tasks.acquisition.data_convert.utils import video as V

_CAMERA_PREFIX = "observations/camera"


def _probe_n(fin) -> int:
    """N from root attr valid_sample_count, else the first low-dim leaf's shape[0]."""
    if "valid_sample_count" in fin.attrs:
        return int(fin.attrs["valid_sample_count"])
    import h5py

    found: List[int] = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and not name.startswith("metadata") and obj.ndim >= 1:
            found.append(int(obj.shape[0]))

    fin.visititems(visit)
    if not found:
        raise RuntimeError("cannot determine N: no valid_sample_count attr and no datasets")
    return found[0]


def _copy_lowdim(fin, fout, n: int) -> None:
    """Copy every dataset except /metadata and camera outputs, truncated to N frames."""
    import h5py

    to_copy: List[str] = []

    def visit(name, obj):
        if not isinstance(obj, h5py.Dataset):
            return
        if name.startswith("metadata"):
            return
        if name.startswith(_CAMERA_PREFIX + "/"):
            return
        to_copy.append(name)

    fin.visititems(visit)
    for name in to_copy:
        data = fin[name]
        arr = data[:n] if (data.ndim >= 1 and data.shape[0] > n) else data[()]
        fout.create_dataset(name, data=arr)


def convert(src_h5_path: str, episode_dir: str, out_h5_path: str, *,
            trim: str = "tail", max_extra_frames: int = 1,
            jpeg_quality: int = 95) -> int:
    """Copy low-dim tree + encode cameras; return the frame count N.

    Raises on camera frame-count out of tolerance or a declared mp4 missing.
    Meta stays in the source hdf5 (/metadata + root attrs); nothing is assembled
    for the delivery json here.
    """
    import h5py

    out_path = Path(out_h5_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(str(out_path) + ".tmp")

    str_dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(src_h5_path, "r", locking=False) as fin:
        n = _probe_n(fin)

        # camera specs from /metadata/cameras (variable count; may be absent)
        cam_specs: Dict[str, Dict[str, Any]] = {}
        if "metadata/cameras" in fin:
            for cam, grp in fin["metadata/cameras"].items():
                file_ = grp.attrs.get("file")
                file_ = file_.item() if hasattr(file_, "item") else file_
                cam_specs[cam] = {"file": file_ or f"{cam}.mp4"}

        with h5py.File(str(tmp_path), "w", locking=False) as fout:
            _copy_lowdim(fin, fout, n)

            # cameras
            for cam, spec in cam_specs.items():
                vpath = os.path.join(episode_dir, spec["file"])
                # raises RuntimeError if missing/unreadable; only the frame count
                # is needed now (resolution lives in the source /metadata).
                fc, _w, _h = V.probe_video(vpath)
                if fc == n or (n < fc <= n + max_extra_frames):
                    encoded = V.encode_frames_base64(
                        vpath, n_keep=n, trim=trim, quality=jpeg_quality)
                else:
                    raise RuntimeError(
                        f"camera {cam}: {fc} frames vs N={n} "
                        f"(max_extra_frames={max_extra_frames})")
                ds = fout.create_dataset(f"{_CAMERA_PREFIX}/{cam}", (n,), dtype=str_dt)
                ds[:] = encoded

    os.replace(tmp_path, out_path)
    return n

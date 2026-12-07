import io
import os
from pathlib import Path
import resource
import time
import numpy as np
from PIL import Image
from video2data.common.storage.local import atomic_bytes, atomic_json, check_files, digest, inventory, read_json
from video2data.tasks.processing import save_npz


def raster(xyz, center, span, grid):
    lower = np.asarray(center) - span / 2
    coord = np.floor((xyz[:, :2] - lower) / (span / grid)).astype(np.int64)
    valid = ((coord >= 0) & (coord < grid)).all(axis=1)
    coord, points = coord[valid], xyz[valid]
    index = coord[:, 1] * grid + coord[:, 0]
    count = np.bincount(index, minlength=grid * grid).astype(np.uint32)
    low = np.full(grid * grid, np.inf, np.float32)
    high = np.full(grid * grid, -np.inf, np.float32)
    np.minimum.at(low, index, points[:, 2])
    np.maximum.at(high, index, points[:, 2])
    mask = count > 0
    low[~mask], high[~mask] = np.nan, np.nan
    return [v.reshape(grid, grid) for v in (count, low, high, mask)], int(valid.sum())


def render_chunk(spec):
    start = time.monotonic()
    root = Path(spec["root"])
    marker = root / "checkpoint.json"
    key = digest({k: v for k, v in spec.items() if k != "root"})
    if marker.exists():
        old = read_json(marker)
        if old["key"] == key:
            try:
                check_files(root, old["files"])
                return {"chunk": spec["chunk"], "path": str(root), "reused": True, "seconds": 0}
            except (ValueError, OSError):
                pass
    root.mkdir(parents=True, exist_ok=True)
    arrays, rows = [], []
    for row in spec["rows"]:
        with np.load(Path(spec["prepare_root"]) / row["cloud_file"], allow_pickle=False) as data:
            values, kept = raster(data["xyz"], spec["center_xy"], spec["span"], spec["grid"])
        arrays.append(values)
        pixels = np.log1p(values[0].astype(float))
        pixels = (pixels / max(1, pixels.max()) * 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(np.flipud(pixels)).save(buffer, format="PNG")
        atomic_bytes(root / f"frame_{row['output_frame']:04d}.png", buffer.getvalue())
        rows.append({k: v for k, v in row.items() if k != "cloud_file"} | {"points_in_view": kept})
    save_npz(root / "chunk.npz", **{name: np.stack([a[j] for a in arrays]) for j, name in
             enumerate(("count", "min_height", "max_height", "valid_mask"))})
    atomic_json(root / "mapping.json", rows)
    atomic_json(root / "resource.json", {"pid": os.getpid(), "elapsed_seconds": time.monotonic() - start,
                "maxrss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "maxrss_unit": "bytes" if os.sys.platform == "darwin" else "KiB",
                "requested_cpus": 1, "requested_gpus": 0})
    files = [r for r in inventory(root) if r["path"] != "checkpoint.json"]
    atomic_json(marker, {"key": key, "files": files})
    return {"chunk": spec["chunk"], "path": str(root), "reused": False,
            "seconds": time.monotonic() - start}

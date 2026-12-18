"""Load a point-cloud PCD or PLY scene as an (N, 4) xyz/intensity array."""

from pathlib import Path

import numpy as np

from pcd_reader import load_pcd_xyz_i
from ply_to_pcd import load_ply_xyz_i


def detect_scene_format(path):
    """Return 'pcd' or 'ply' by file magic, falling back to extension."""
    with Path(path).open("rb") as handle:
        magic = handle.read(5)
    if magic[:3] == b"ply":
        return "ply"
    if magic.startswith(b"# .PC") or magic == b"VERSI":
        return "pcd"

    suffix = Path(path).suffix.lower()
    if suffix == ".pcd":
        return "pcd"
    if suffix == ".ply":
        return "ply"
    raise ValueError("不支持的场景格式（需要 .pcd 或 .ply）: %s" % path)


def load_scene_xyz_i(path):
    """Load a PCD or point-cloud PLY scene as (N, 4) float32 points."""
    scene_format = detect_scene_format(path)
    if scene_format == "ply":
        return load_ply_xyz_i(path)
    return load_pcd_xyz_i(path)

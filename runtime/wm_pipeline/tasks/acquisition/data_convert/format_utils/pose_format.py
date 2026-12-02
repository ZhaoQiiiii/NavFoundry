"""Camera pose matching and conversion helpers.

The company pose txt format is one row per frame:
frame fx fy cx cy k1 k2 r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from wm_pipeline.tasks.acquisition.data_convert.format_utils import POSE_EXTS


class PoseFormatMixin:
    def find_pose_for_video(self, video: Path) -> Optional[Path]:
        direct = self.find_direct_pose(video)
        if direct:
            return direct

        for candidate in self.csv_camera_index.get(video.name, []):
            pose = self.materialize_pose(candidate, video)
            if pose:
                return pose

        for candidate in self.nearby_pose_candidates(video):
            pose = self.materialize_pose(candidate, video)
            if pose:
                return pose

        for key in self.pose_match_keys(video):
            for candidate in self.pose_stem_index.get(key, []):
                pose = self.materialize_pose(candidate, video)
                if pose:
                    return pose

        video_key = self.normalize_match_key(video.stem)
        for candidate in self.pose_files:
            pose_key = self.normalize_match_key(candidate.stem)
            if video_key and (video_key in pose_key or pose_key in video_key):
                pose = self.materialize_pose(candidate, video)
                if pose:
                    return pose
        return None

    def find_pose_for_image_dir(self, frame_dir: Path) -> Optional[Path]:
        for base in [frame_dir, *frame_dir.parents]:
            if base == base.parent:
                break
            for name in (
                "transforms.json",
                "camera_pose.txt",
                "camera_poses.txt",
                "camera_poses.json",
                "poses.txt",
                "poses.json",
                "annotation.hdf5",
                "annotations.hdf5",
            ):
                candidate = base / name
                if candidate.exists():
                    return self.materialize_pose(candidate, frame_dir)
            pose_like = sorted(
                [
                    *base.glob("*pose*.txt"),
                    *base.glob("*camera*.txt"),
                    *base.glob("*pose*.json"),
                    *base.glob("*camera*.json"),
                    *base.glob("*.npz"),
                    *base.glob("*.h5"),
                    *base.glob("*.hdf5"),
                ],
                key=self.natural_sort_key,
            )
            for candidate in pose_like:
                pose = self.materialize_pose(candidate, frame_dir)
                if pose:
                    return pose
            if base.resolve() in self.scan_root_set or base.resolve() in set(self.input_roots):
                break
        return None

    def find_direct_pose(self, media: Path) -> Optional[Path]:
        candidates = []
        for suffix in (".txt", ".json", ".npz", ".h5", ".hdf5"):
            candidate = media.with_suffix(suffix)
            if candidate.exists():
                candidates.append(candidate)
        for suffix in (".txt", ".json", ".npz", ".h5", ".hdf5"):
            candidates.extend(media.parent.glob(f"{media.stem}*camera*pose*{suffix}"))
            candidates.extend(media.parent.glob(f"{media.stem}*pose*{suffix}"))
            candidates.extend(media.parent.glob(f"*{media.stem}*camera*pose*{suffix}"))
        for candidate in sorted(set(candidates), key=self.natural_sort_key):
            pose = self.materialize_pose(candidate, media)
            if pose:
                return pose
        return None

    def materialize_pose(self, pose: Path, media_hint: Optional[Path] = None) -> Optional[Path]:
        pose = pose.resolve()
        suffix = pose.suffix.lower()
        hint_key = self.pose_hint_key(media_hint) if suffix in {".h5", ".hdf5"} else None
        cache_key = (pose, hint_key)
        if cache_key in self.pose_cache:
            return self.pose_cache[cache_key]
        try:
            if suffix == ".txt":
                result = pose
            elif suffix == ".json":
                result = self.convert_json_pose(pose)
            elif suffix == ".npz":
                result = self.convert_npz_pose(pose)
            elif suffix in {".h5", ".hdf5"}:
                result = self.convert_hdf5_pose(pose, media_hint)
            else:
                result = None
        except Exception as exc:
            self.warnings.append(f"failed to convert pose {pose}: {exc}")
            result = None
        self.pose_cache[cache_key] = result
        return result

    def convert_json_pose(self, pose: Path) -> Optional[Path]:
        data = json.loads(pose.read_text(encoding="utf-8"))
        out = self.pose_root / f"{self.slug_for(pose)}.txt"
        if out.exists():
            return out
        frames = data.get("frames")
        if isinstance(frames, list):
            with out.open("w", encoding="utf-8", newline="\n") as f:
                for idx, frame in enumerate(frames):
                    matrix = frame.get("transform_matrix") if isinstance(frame, dict) else None
                    if matrix is None:
                        continue
                    values = self.pose_line_values(
                        idx,
                        matrix,
                        fx=data.get("fl_x") or data.get("fx"),
                        fy=data.get("fl_y") or data.get("fy"),
                        cx=data.get("cx"),
                        cy=data.get("cy"),
                        k1=data.get("k1", 0.0),
                        k2=data.get("k2", 0.0),
                        width=data.get("w") or data.get("width"),
                        height=data.get("h") or data.get("height"),
                    )
                    f.write(format_pose_line(values) + "\n")
            return out
        matrix = data.get("transform_matrix")
        if matrix is not None:
            out.write_text(
                format_pose_line(self.pose_line_values(0, matrix)) + "\n",
                encoding="utf-8",
            )
            return out
        return None

    def convert_npz_pose(self, pose: Path) -> Optional[Path]:
        out = self.pose_root / f"{self.slug_for(pose)}.txt"
        if out.exists():
            return out
        data = np.load(pose)
        key = None
        for candidate in ("extrinsic", "extrinsics", "poses", "pose", "c2w", "w2c"):
            if candidate in data.files:
                key = candidate
                break
        if key is None:
            return None
        intrinsic = np.asarray(data["intrinsic"]) if "intrinsic" in data.files else None
        fx, fy, cx, cy = self.intrinsics_from_matrix(intrinsic)
        arr = np.asarray(data[key])
        with out.open("w", encoding="utf-8", newline="\n") as f:
            if arr.ndim == 2:
                values = self.pose_line_values(0, arr, fx=fx, fy=fy, cx=cx, cy=cy)
                f.write(format_pose_line(values) + "\n")
            elif arr.ndim >= 3:
                for idx, matrix in enumerate(arr):
                    values = self.pose_line_values(idx, matrix, fx=fx, fy=fy, cx=cx, cy=cy)
                    f.write(format_pose_line(values) + "\n")
        return out

    def convert_hdf5_pose(self, pose: Path, media_hint: Optional[Path] = None) -> Optional[Path]:
        try:
            import h5py  # type: ignore
        except Exception:
            self.warnings.append(
                f"hdf5 pose candidate found but h5py is not installed: {pose}"
            )
            return None

        camera_hint = self.camera_hint_from_media(media_hint)
        out = self.pose_root / f"{self.slug_for(pose)}__{camera_hint}.txt"
        if out.exists():
            return out

        pose_dataset = None
        intrinsic_dataset = None
        distortion = (0.0, 0.0)
        with h5py.File(pose, "r") as h5:
            calibration_group = f"calibration/{camera_hint}"
            if calibration_group in h5:
                if f"{calibration_group}/K" in h5:
                    intrinsic_dataset = np.asarray(h5[f"{calibration_group}/K"])
                if f"{calibration_group}/D" in h5:
                    d = np.asarray(h5[f"{calibration_group}/D"]).reshape(-1)
                    if len(d) >= 2:
                        distortion = (float(d[0]), float(d[1]))
            elif "calibration/cam0/K" in h5:
                intrinsic_dataset = np.asarray(h5["calibration/cam0/K"])
                if "calibration/cam0/D" in h5:
                    d = np.asarray(h5["calibration/cam0/D"]).reshape(-1)
                    if len(d) >= 2:
                        distortion = (float(d[0]), float(d[1]))

            if "slam/quat_wxyz" in h5 and "slam/trans_xyz" in h5:
                quats = np.asarray(h5["slam/quat_wxyz"])
                trans = np.asarray(h5["slam/trans_xyz"])
                width, height = self.media_size(media_hint)
                fx, fy, cx, cy = self.intrinsics_from_matrix(intrinsic_dataset)
                with out.open("w", encoding="utf-8", newline="\n") as f:
                    for idx, (quat, xyz) in enumerate(zip(quats, trans)):
                        matrix = self.matrix_from_quaternion_translation(quat, xyz, order="wxyz")
                        values = self.pose_line_values(
                            idx,
                            matrix,
                            fx=fx,
                            fy=fy,
                            cx=cx,
                            cy=cy,
                            k1=distortion[0],
                            k2=distortion[1],
                            width=width,
                            height=height,
                        )
                        f.write(format_pose_line(values) + "\n")
                return out

            datasets: List[Tuple[str, object]] = []

            def visitor(name: str, obj: object) -> None:
                if hasattr(obj, "shape"):
                    datasets.append((name, obj))

            h5.visititems(visitor)
            for name, ds in datasets:
                lower = name.lower()
                shape = tuple(int(x) for x in ds.shape)
                if intrinsic_dataset is None and "intrinsic" in lower and len(shape) == 2:
                    intrinsic_dataset = np.asarray(ds)
                if pose_dataset is None and (
                    "extrinsic" in lower
                    or "pose" in lower
                    or "camera" in lower
                    or "c2w" in lower
                    or "w2c" in lower
                ):
                    if (len(shape) == 3 and shape[-2:] in ((3, 4), (4, 4))) or (
                        len(shape) == 2 and shape in ((3, 4), (4, 4))
                    ):
                        pose_dataset = np.asarray(ds)
            if pose_dataset is None:
                return None

        fx, fy, cx, cy = self.intrinsics_from_matrix(intrinsic_dataset)
        width, height = self.media_size(media_hint)
        arr = np.asarray(pose_dataset)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            if arr.ndim == 2:
                values = self.pose_line_values(
                    0,
                    arr,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    k1=distortion[0],
                    k2=distortion[1],
                    width=width,
                    height=height,
                )
                f.write(format_pose_line(values) + "\n")
            elif arr.ndim >= 3:
                for idx, matrix in enumerate(arr):
                    values = self.pose_line_values(
                        idx,
                        matrix,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                        k1=distortion[0],
                        k2=distortion[1],
                        width=width,
                        height=height,
                    )
                    f.write(format_pose_line(values) + "\n")
        return out

    def build_csv_camera_index(self, roots: Sequence[Path]) -> Dict[str, List[Path]]:
        index: Dict[str, List[Path]] = {}
        files_by_name: Dict[str, List[Path]] = {}
        for root in roots:
            for path in self.walk_files(root):
                files_by_name.setdefault(path.name, []).append(path.resolve())
        for root in roots:
            for path in self.walk_files(root):
                if path.suffix.lower() != ".csv":
                    continue
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as f:
                        reader = csv.DictReader(f)
                        if not reader.fieldnames or "videoFile" not in reader.fieldnames:
                            continue
                        for row in reader:
                            camera_file = row.get("cameraFile") or ""
                            video_file = row.get("videoFile") or ""
                            if not camera_file or not video_file:
                                continue
                            candidate = (path.parent / camera_file).resolve()
                            if candidate.exists():
                                index.setdefault(Path(video_file).name, []).append(candidate)
                                continue
                            for found in files_by_name.get(Path(camera_file).name, []):
                                index.setdefault(Path(video_file).name, []).append(found)
                except Exception as exc:
                    self.warnings.append(f"failed to read csv index {path}: {exc}")
        return index

    def build_pose_indexes(self, roots: Sequence[Path]) -> None:
        pose_files = []
        for root in roots:
            for path in self.walk_files(root):
                if path.suffix.lower() in POSE_EXTS and self.looks_like_pose_file(path):
                    pose_files.append(path.resolve())
        self.pose_files = sorted(set(pose_files), key=self.natural_sort_key)
        index: Dict[str, List[Path]] = {}
        for path in self.pose_files:
            for key in self.pose_candidate_keys(path):
                index.setdefault(key, []).append(path)
        self.pose_stem_index = index

    def looks_like_pose_file(self, path: Path) -> bool:
        lower = path.name.lower()
        if path.suffix.lower() in {".h5", ".hdf5"}:
            return any(token in lower for token in ("annotation", "camera", "pose", "traj", "extrinsic"))
        if path.suffix.lower() == ".npz":
            return True
        return any(token in lower for token in ("camera", "pose", "traj", "transform", "extrinsic"))

    def nearby_pose_candidates(self, media: Path) -> List[Path]:
        candidates = []
        media_key = self.normalize_match_key(media.stem)
        for base in [media.parent, *media.parent.parents]:
            if base == base.parent:
                break
            for pattern in (
                "camera_pose.*",
                "camera_poses.*",
                "poses.*",
                "transforms.*",
                "annotation.hdf5",
                "annotations.hdf5",
                "*camera*pose*",
                "*pose*",
                "*traj*",
                "*.npz",
            ):
                candidates.extend(p for p in base.glob(pattern) if p.is_file())
            ranked = []
            for candidate in candidates:
                if candidate.suffix.lower() not in POSE_EXTS:
                    continue
                candidate_key = self.normalize_match_key(candidate.stem)
                score = 0
                if media_key and media_key in candidate_key:
                    score += 10
                if candidate.parent == media.parent:
                    score += 3
                if "camera" in candidate.name.lower():
                    score += 2
                if "pose" in candidate.name.lower() or "transform" in candidate.name.lower():
                    score += 2
                ranked.append((score, candidate.resolve()))
            if ranked:
                ranked.sort(key=lambda item: (-item[0], self.natural_sort_key(item[1])))
                return [candidate for _, candidate in ranked]
            if base.resolve() in self.scan_root_set or base.resolve() in set(self.input_roots):
                break
        return []

    def pose_match_keys(self, media: Path) -> List[str]:
        stem = media.stem
        keys = {
            self.normalize_match_key(stem),
            self.normalize_match_key(f"{stem}_camera_pose"),
            self.normalize_match_key(f"{stem}_pose"),
        }
        video_match = re.search(r"(video[_-]?\d+)", stem, flags=re.IGNORECASE)
        if video_match:
            keys.add(self.normalize_match_key(video_match.group(1)))
            keys.add(self.normalize_match_key(f"{video_match.group(1)}_camera_pose"))
        return [key for key in keys if key]

    def pose_candidate_keys(self, pose: Path) -> List[str]:
        stem = pose.stem
        keys = {self.normalize_match_key(stem)}
        cleaned = re.sub(
            r"(_|-)?(camera)?(_|-)?(pose|poses|trajectory|traj|transforms?)$",
            "",
            stem,
            flags=re.IGNORECASE,
        )
        keys.add(self.normalize_match_key(cleaned))
        video_match = re.search(r"(video[_-]?\d+)", stem, flags=re.IGNORECASE)
        if video_match:
            keys.add(self.normalize_match_key(video_match.group(1)))
        return [key for key in keys if key]

    def matrix_from_quaternion_translation(
        self, quat: Sequence[float], trans: Sequence[float], order: str
    ) -> np.ndarray:
        return matrix_from_quaternion_translation(quat, trans, order=order)

    def pose_line_values(
        self,
        index: int,
        matrix: object,
        fx: object = None,
        fy: object = None,
        cx: object = None,
        cy: object = None,
        k1: object = 0.0,
        k2: object = 0.0,
        width: object = None,
        height: object = None,
    ) -> List[float]:
        fx_f = self.normalize_intrinsic_value(fx, width)
        fy_f = self.normalize_intrinsic_value(fy, height)
        cx_f = self.normalize_intrinsic_value(cx, width)
        cy_f = self.normalize_intrinsic_value(cy, height)
        mat = np.asarray(matrix, dtype=float)
        if mat.shape[0] >= 3 and mat.shape[1] >= 4:
            extrinsic = mat[:3, :4].reshape(-1).tolist()
        else:
            flat = mat.reshape(-1).tolist()
            extrinsic = flat[:12] + [0.0] * max(0, 12 - len(flat))
        return [
            float(index),
            fx_f,
            fy_f,
            cx_f,
            cy_f,
            float(k1 or 0.0),
            float(k2 or 0.0),
            *[float(x) for x in extrinsic],
        ]

    def normalize_intrinsic_value(self, value: object, size: object) -> float:
        if value is None:
            return 0.0
        value_f = float(value)
        if size:
            size_f = float(size)
            if size_f and abs(value_f) > 2.0:
                return value_f / size_f
        return value_f

    def intrinsics_from_matrix(
        self, intrinsic: Optional[np.ndarray]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        if intrinsic is None:
            return None, None, None, None
        intrinsic = np.asarray(intrinsic)
        if intrinsic.ndim == 1 and intrinsic.size >= 4:
            return (
                float(intrinsic[0]),
                float(intrinsic[1]),
                float(intrinsic[2]),
                float(intrinsic[3]),
            )
        if intrinsic.ndim == 1 and intrinsic.size >= 9:
            intrinsic = intrinsic.reshape(3, 3)
        if intrinsic.ndim < 2 or intrinsic.shape[0] < 2 or intrinsic.shape[1] < 3:
            return None, None, None, None
        return (
            float(intrinsic[0, 0]),
            float(intrinsic[1, 1]),
            float(intrinsic[0, 2]),
            float(intrinsic[1, 2]),
        )

    def camera_hint_from_media(self, media_hint: Optional[Path]) -> str:
        if media_hint is None:
            return "cam0"
        name = media_hint.stem.lower() if media_hint.is_file() else media_hint.name.lower()
        if "right" in name or "cam1" in name or "camera1" in name:
            return "cam1"
        if "left" in name or "cam0" in name or "camera0" in name:
            return "cam0"
        return "cam0"

    def pose_hint_key(self, media_hint: Optional[Path]) -> Optional[str]:
        if media_hint is None:
            return None
        width, height = self.media_size(media_hint)
        return f"{self.camera_hint_from_media(media_hint)}:{width}x{height}"

    def flatten_matrix(self, matrix: object) -> List[float]:
        return [float(x) for row in matrix for x in row]


def matrix_from_quaternion_translation(
    quat: Sequence[float], trans: Sequence[float], order: str = "xyzw"
) -> np.ndarray:
    if order == "wxyz":
        w, x, y, z = [float(v) for v in quat]
    else:
        x, y, z, w = [float(v) for v in quat]
    norm = (w * w + x * x + y * y + z * z) ** 0.5
    if norm <= 1e-12:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(trans, dtype=float).reshape(-1)[:3]
    return matrix


def format_pose_line(values: Iterable[float]) -> str:
    return " ".join(format(float(x), ".18g") for x in values)

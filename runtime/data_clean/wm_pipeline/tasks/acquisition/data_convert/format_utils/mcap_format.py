"""MCAP inspection and conversion helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


class McapFormatMixin:
    def collect_mcap_rows(self, roots: Sequence[Path]) -> List[ManifestRow]:
        mcap_files = [
            p for root in roots for p in self.walk_files(root) if p.suffix.lower() == ".mcap"
        ]
        if not mcap_files:
            return []
        try:
            from mcap.reader import make_reader  # type: ignore
            from mcap_protobuf.decoder import DecoderFactory  # type: ignore
        except Exception:
            self.warnings.append(
                "mcap files found but mcap-protobuf-support is not installed; install mcap and mcap-protobuf-support"
            )
            return []
        rows: List[ManifestRow] = []
        for mcap_path in mcap_files:
            try:
                rows.extend(self.extract_mcap_file(mcap_path, make_reader, DecoderFactory))
            except Exception as exc:
                self.warnings.append(f"failed to extract mcap {mcap_path}: {exc}")
        return rows

    def extract_mcap_file(self, mcap_path: Path, make_reader, decoder_factory_cls) -> List[ManifestRow]:
        calibrations: Dict[str, Dict[str, float]] = {}
        pose_records: Dict[str, List[np.ndarray]] = {}
        video_chunks: Dict[str, List[bytes]] = {}

        with mcap_path.open("rb") as f:
            reader = make_reader(f, decoder_factories=[decoder_factory_cls()])
            for schema, channel, msg, decoded in reader.iter_decoded_messages():
                schema_name = schema.name if schema else ""
                topic = channel.topic
                prefix = self.sensor_prefix_from_topic(topic)
                if schema_name.endswith("CameraCalibration"):
                    calibration = self.calibration_from_mcap_message(decoded)
                    if calibration:
                        calibrations[prefix] = calibration
                elif schema_name.endswith("PoseInFrame"):
                    matrix = self.matrix_from_mcap_pose(decoded)
                    if matrix is not None:
                        pose_records.setdefault(prefix, []).append(matrix)
                elif schema_name.endswith("CompressedVideo"):
                    data = bytes(getattr(decoded, "data", b""))
                    if data:
                        video_chunks.setdefault(prefix, []).append(data)

        rows: List[ManifestRow] = []
        for prefix, chunks in sorted(video_chunks.items()):
            sample_name = self.slug_for(mcap_path) + "__" + self.clean_name(prefix.strip("/") or "video")
            raw_path = self.video_root / f"{sample_name}.h264"
            video_path = self.video_root / f"{sample_name}.mp4"
            if not video_path.exists():
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                with raw_path.open("wb") as f:
                    for chunk in chunks:
                        f.write(chunk)
                if not self.transcode_video_file(raw_path, video_path):
                    self.warnings.append(
                        f"failed to transcode MCAP video topic {prefix} from {mcap_path}"
                    )
                    continue

            pose_path = ""
            poses = pose_records.get(prefix)
            if poses:
                pose_out = self.pose_root / f"{sample_name}_pose.txt"
                if not pose_out.exists():
                    calibration = calibrations.get(prefix, {})
                    width = calibration.get("width")
                    height = calibration.get("height")
                    with pose_out.open("w", encoding="utf-8", newline="\n") as f:
                        for idx, matrix in enumerate(poses):
                            values = self.pose_line_values(
                                idx,
                                matrix,
                                fx=calibration.get("fx"),
                                fy=calibration.get("fy"),
                                cx=calibration.get("cx"),
                                cy=calibration.get("cy"),
                                k1=calibration.get("k1", 0.0),
                                k2=calibration.get("k2", 0.0),
                                width=width,
                                height=height,
                            )
                            f.write(" ".join(format(x, ".18g") for x in values) + "\n")
                pose_path = self.format_path(pose_out)

            rows.append(
                self.build_manifest_row(
                    file_path=f"{self.format_path(mcap_path)}:{prefix}",
                    video_path=video_path,
                    camera_pose_path=pose_path,
                )
            )
        return rows

    def sensor_prefix_from_topic(self, topic: str) -> str:
        for marker in ("/image", "/video", "/camera-info", "/pose"):
            idx = topic.find(marker)
            if idx > 0:
                return topic[:idx]
        return topic.rsplit("/", 1)[0] if "/" in topic else topic

    def calibration_from_mcap_message(self, decoded: object) -> Dict[str, float]:
        width = float(getattr(decoded, "width", 0.0) or 0.0)
        height = float(getattr(decoded, "height", 0.0) or 0.0)
        k_values = list(getattr(decoded, "K", []))
        d_values = list(getattr(decoded, "D", []))
        if len(k_values) >= 6:
            fx = float(k_values[0])
            fy = float(k_values[4])
            cx = float(k_values[2])
            cy = float(k_values[5])
        else:
            fx = fy = cx = cy = 0.0
        return {
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "k1": float(d_values[0]) if len(d_values) > 0 else 0.0,
            "k2": float(d_values[1]) if len(d_values) > 1 else 0.0,
        }

    def matrix_from_mcap_pose(self, decoded: object) -> Optional[np.ndarray]:
        pose = getattr(decoded, "pose", None)
        if pose is None:
            return None
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            return None
        quat = [
            float(getattr(orientation, "x", 0.0)),
            float(getattr(orientation, "y", 0.0)),
            float(getattr(orientation, "z", 0.0)),
            float(getattr(orientation, "w", 1.0)),
        ]
        trans = [
            float(getattr(position, "x", 0.0)),
            float(getattr(position, "y", 0.0)),
            float(getattr(position, "z", 0.0)),
        ]
        return self.matrix_from_quaternion_translation(quat, trans, order="xyzw")


def count_mcap_topics(path: Path) -> Dict[str, int]:
    from mcap.reader import make_reader

    counts: Counter[str] = Counter()
    with path.open("rb") as f:
        reader = make_reader(f)
        for _, channel, _ in reader.iter_messages():
            counts[channel.topic] += 1
    return dict(counts)

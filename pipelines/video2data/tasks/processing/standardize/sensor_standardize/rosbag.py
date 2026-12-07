import io
from pathlib import Path
import numpy as np
from video2data.tasks.ros_reader import ReviewReader
from video2data.common.storage.local import atomic_bytes, atomic_json, check_files, inventory, read_json
from video2data.tasks.base import DataError


def save_npz(path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    atomic_bytes(path, buffer.getvalue())


def xyz_from_cloud(msg):
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    fields = {f.name: f for f in msg.fields}
    if not {"x", "y", "z"} <= fields.keys() or msg.point_step <= 0 or len(fields) != len(msg.fields):
        raise DataError("invalid_pointcloud_layout")
    formats, offsets = [], []
    for name in ("x", "y", "z"):
        f = fields[name]
        if f.datatype not in types or f.count != 1 or f.offset < 0:
            raise DataError("invalid_pointcloud_layout")
        fmt = (">" if msg.is_bigendian else "<") + types[f.datatype]
        if f.offset + np.dtype(fmt).itemsize > msg.point_step:
            raise DataError("invalid_pointcloud_layout")
        formats.append(fmt)
        offsets.append(f.offset)
    if msg.row_step < msg.width * msg.point_step or len(msg.data) < msg.height * msg.row_step:
        raise DataError("invalid_pointcloud_layout")
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": formats,
                      "offsets": offsets, "itemsize": msg.point_step})
    array = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                       strides=(msg.row_step, msg.point_step))
    xyz = np.stack([array[n].reshape(-1) for n in ("x", "y", "z")], axis=1).astype(np.float32)
    return xyz[np.isfinite(xyz).all(axis=1)]


def prepare(config, item, run_dir, key):
    root = Path(run_dir) / "checkpoint" / "prepare"
    marker = root / "checkpoint.json"
    if marker.exists():
        previous = read_json(marker)
        if previous["key"] == key:
            try:
                check_files(root, previous["files"])
                return read_json(root / "prepare.json"), True
            except (ValueError, OSError):
                pass
    root.mkdir(parents=True, exist_ok=True)
    rows, center, frame_id = [], None, None
    try:
        with ReviewReader([Path(item["bag_path"])]) as reader:
            candidates = [c for c in reader.connections if c.msgtype == "sensor_msgs/msg/PointCloud2"]
            names = sorted({c.topic for c in candidates})
            preferred = [n for n in names if "no_point_filter" in n]
            topic = config.topic
            if not topic:
                if len(names) == 1 or len(preferred) == 1:
                    topic = (preferred or names)[0]
                else:
                    raise DataError("pointcloud_topic_missing_or_ambiguous")
            connections = [c for c in candidates if c.topic == topic]
            if not connections:
                raise DataError("pointcloud_topic_missing")
            for index, (conn, ts, raw) in enumerate(reader.messages(connections=connections)):
                if index % config.stride:
                    continue
                msg = reader.deserialize(raw, conn.msgtype)
                xyz = xyz_from_cloud(msg)
                header_ns = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
                if center is None:
                    if not len(xyz):
                        raise DataError("first_pointcloud_empty")
                    center = np.median(xyz[:, :2], axis=0).tolist()
                    frame_id = msg.header.frame_id
                if not frame_id or msg.header.frame_id != frame_id:
                    raise DataError("pointcloud_frame_changed_or_empty")
                if rows and (ts <= rows[-1]["record_ns"] or
                             (header_ns > 0 and rows[-1]["header_ns"] > 0 and header_ns <= rows[-1]["header_ns"])):
                    raise DataError("pointcloud_time_not_increasing")
                number = len(rows)
                save_npz(root / f"cloud_{number:04d}.npz", xyz=xyz)
                rows.append({"output_frame": number, "source_asset_id": item["bag_asset"]["asset_id"],
                             "episode_id": item["episode_id"], "topic": topic, "source_message_index": index,
                             "record_ns": int(ts), "header_ns": header_ns, "header_valid": header_ns > 0,
                             "frame_id": frame_id, "finite_points": len(xyz),
                             "total_points": int(msg.height * msg.width), "time_basis": "bag_record",
                             "point_age": "unknown", "cloud_file": f"cloud_{number:04d}.npz"})
                if len(rows) >= config.max_frames:
                    break
    except DataError:
        raise
    except Exception as exc:
        raise DataError("pointcloud_decode_failed") from exc
    if not rows:
        raise DataError("pointcloud_empty")
    result = {"center_xy": center, "frame_id": frame_id, "topic": topic, "rows": rows,
              "parameters": config.parameters(), "quality_scope": "sampled_pointcloud_messages",
              "empty_frames": sum(r["finite_points"] == 0 for r in rows), "training_eligible": False}
    atomic_json(root / "prepare.json", result)
    files = [r for r in inventory(root) if r["path"] != "checkpoint.json"]
    atomic_json(marker, {"key": key, "files": files})
    return result, False

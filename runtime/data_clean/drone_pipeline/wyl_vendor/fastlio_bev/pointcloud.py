"""FAST-LIO paired BEV: pointcloud responsibilities."""

import numpy as np


def pointcloud2_to_points(msg, point_stride, intensity_field="intensity"):
    fields = {field.name: field for field in msg.fields}
    missing = [name for name in ("x", "y", "z") if name not in fields]
    if missing:
        raise ValueError("PointCloud2 missing fields: %s" % ",".join(missing))

    endian = ">" if msg.is_bigendian else "<"
    names, formats, offsets = [], [], []
    for field in msg.fields:
        dtype_name = POINTFIELD_TO_DTYPE.get(field.datatype)
        if dtype_name is None:
            continue
        names.append(field.name)
        formats.append(endian + dtype_name)
        offsets.append(field.offset)
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": msg.point_step,
        }
    )
    count = int(msg.width) * int(msg.height)
    records = np.frombuffer(msg.data, dtype=dtype, count=count)
    stride = max(1, int(point_stride))
    if stride > 1:
        records = records[::stride]

    output = np.empty((records.shape[0], 4), dtype=np.float32)
    output[:, 0] = records["x"].astype(np.float32, copy=False)
    output[:, 1] = records["y"].astype(np.float32, copy=False)
    output[:, 2] = records["z"].astype(np.float32, copy=False)
    if intensity_field in records.dtype.names:
        output[:, 3] = records[intensity_field].astype(np.float32, copy=False)
    else:
        output[:, 3] = np.nan
    finite_xyz = np.isfinite(output[:, :3]).all(axis=1)
    return output if np.all(finite_xyz) else output[finite_xyz]


def normalize_message_intensity_in_place(points):
    """Freeze one PointCloud2 message's RViz-style automatic intensity range."""
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 4:
        return points
    intensity = points[:, 3]
    finite = np.isfinite(intensity)
    if not np.any(finite):
        return points
    low = float(np.min(intensity[finite]))
    high = float(np.max(intensity[finite]))
    if high > low:
        intensity[finite] = np.clip((intensity[finite] - low) / (high - low), 0.0, 1.0)
    else:
        intensity[finite] = 0.0
    return points


# sensor_msgs/PointField datatype IDs are fixed by the ROS message schema.
# Keeping the numeric schema here makes decoding/rendering usable without rospy.
POINTFIELD_TO_DTYPE = {
    1: "i1", 2: "u1", 3: "i2", 4: "u2",
    5: "i4", 6: "u4", 7: "f4", 8: "f8",
}

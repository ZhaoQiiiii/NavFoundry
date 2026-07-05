#!/usr/bin/env python3

import argparse

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def read_occ(path):
    # 读取 .occ, 返回 (occ_bool[nx,ny,nz], origin[3], resolution, dims)
    with open(path, "rb") as f:
        header = f.read(44)
        occ = np.fromfile(f, dtype=np.uint8)

    dims_raw = np.frombuffer(header[:12], dtype=np.int32)
    origin = np.frombuffer(header[12:36], dtype=np.float64).astype(np.float64)
    resolution = float(np.frombuffer(header[36:44], dtype=np.float64)[0])

    dims = (int(dims_raw[0]), int(dims_raw[1]), int(dims_raw[2]))
    occ = occ.reshape(dims).astype(bool)
    return occ, origin, resolution, dims


def occ_to_points(occ, origin, resolution, max_z):
    # 占据体素中心的世界坐标 (float32, N×3), 可选按 z<max_z 过滤
    idx = np.argwhere(occ)  # (N, 3) 的 x,y,z 索引
    if idx.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    pts = origin[None, :] + (idx.astype(np.float64) + 0.5) * resolution
    if max_z is not None:
        pts = pts[pts[:, 2] < max_z]
    return np.ascontiguousarray(pts, dtype=np.float32)


def make_cloud(points, frame_id):
    # N×3 float32 → PointCloud2 (x,y,z float32)
    msg = PointCloud2()
    msg.header = Header(stamp=rospy.Time.now(), frame_id=frame_id)
    msg.height = 1
    msg.width = points.shape[0]
    msg.is_bigendian = False
    msg.is_dense = True
    msg.point_step = 12
    msg.row_step = 12 * points.shape[0]
    msg.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
    ]
    msg.data = points.tobytes()
    return msg


def main():
    parser = argparse.ArgumentParser(description="未膨胀占据栅格可视化发布节点")
    parser.add_argument("--occ-file", required=True, help="未膨胀 .occ 文件路径 (3dgs.occ)")
    parser.add_argument("--topic", default="/voxel_map_raw_vis", help="发布话题")
    parser.add_argument("--frame", default="world", help="坐标系 frame_id")
    parser.add_argument("--rate", type=float, default=1.0, help="发布频率 (Hz)")
    parser.add_argument("--max-z", type=float, default=2.0, help="仅发布 z<max_z 的体素")
    args = parser.parse_args()

    rospy.init_node("pub_occ_map", anonymous=False)
    pub = rospy.Publisher(args.topic, PointCloud2, queue_size=1, latch=True)

    occ, origin, resolution, dims = read_occ(args.occ_file)
    points = occ_to_points(occ, origin, resolution, args.max_z)
    rospy.loginfo(
        "pub_occ_map: %s dims=%s res=%.2fm → 发布 %d 点 到 %s",
        args.occ_file,
        dims,
        resolution,
        points.shape[0],
        args.topic,
    )

    rate = rospy.Rate(args.rate if args.rate > 0 else 1.0)
    while not rospy.is_shutdown():
        pub.publish(make_cloud(points, args.frame))
        rate.sleep()


if __name__ == "__main__":
    main()

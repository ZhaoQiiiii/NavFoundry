#!/usr/bin/env python3
"""
将 3dgs_denoised.ply 转为体素化 PointCloud2 发布给 GCOPTER。

用法:
  python3 voxel_map_publisher.py _scene_dir:=/path/to/scene \
                                  _ply_name:=3dgs_denoised.ply \
                                  _resolution:=0.1
"""

import sys

import numpy as np
import rospy
from plyfile import PlyData
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def main():
    rospy.init_node("voxel_map_publisher", anonymous=True)

    scene_dir = rospy.get_param("~scene_dir", "")
    ply_name = rospy.get_param("~ply_name", "3dgs_denoised.ply")
    resolution = rospy.get_param("~resolution", 0.1)
    topic_name = rospy.get_param("~topic_name", "/voxel_map")

    ply_path = f"{scene_dir}/{ply_name}"

    # -- 1. Load PLY --
    try:
        plydata = PlyData.read(ply_path)
        v = plydata["vertex"].data
        xyz = np.column_stack([
            v["x"].astype(np.float64),
            v["y"].astype(np.float64),
            v["z"].astype(np.float64),
        ])
        rospy.loginfo(f"Loaded {len(xyz)} points from {ply_path}")
    except Exception as e:
        rospy.logerr(f"Failed to load PLY: {e}")
        sys.exit(1)

    if len(xyz) == 0:
        rospy.logerr("PLY file is empty")
        sys.exit(1)

    # -- 2. Voxel downsample --
    origin = np.floor(xyz.min(axis=0) / resolution) * resolution
    indices = np.floor((xyz - origin) / resolution).astype(np.int64)

    # Get unique voxel indices; keep one point per occupied voxel
    _, unique_idx = np.unique(indices, axis=0, return_index=True)
    xyz_ds = xyz[unique_idx]

    rospy.loginfo(
        f"Voxel downsampled: {len(xyz)} -> {len(xyz_ds)} points "
        f"(resolution={resolution}m)"
    )

    # -- 3. Build PointCloud2 --
    header = Header()
    header.stamp = rospy.Time.now()
    header.frame_id = "world"

    fields = [
        PointField("x", 0,  PointField.FLOAT32, 1),
        PointField("y", 4,  PointField.FLOAT32, 1),
        PointField("z", 8,  PointField.FLOAT32, 1),
    ]

    # Pack as float32
    cloud_data = xyz_ds.astype(np.float32).tobytes()

    msg = PointCloud2()
    msg.header = header
    msg.fields = fields
    msg.height = 1
    msg.width = len(xyz_ds)
    msg.point_step = 12  # 3 * float32
    msg.row_step = msg.point_step * msg.width
    msg.is_bigendian = False
    msg.is_dense = True
    msg.data = cloud_data

    # -- 4. Publish latched (stay alive to keep latch) --
    pub = rospy.Publisher(topic_name, PointCloud2, queue_size=1, latch=True)
    rospy.sleep(1.0)  # Wait for subscribers to connect
    pub.publish(msg)
    rospy.loginfo(f"Published {len(xyz_ds)} points to {topic_name} (latched)")

    # Stay alive so the latched message persists.
    # Republish every 5s in case a late subscriber connects.
    rate = rospy.Rate(0.2)  # 0.2 Hz
    while not rospy.is_shutdown():
        pub.publish(msg)
        rate.sleep()


if __name__ == "__main__":
    main()

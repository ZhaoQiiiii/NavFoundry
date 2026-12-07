"""导入已有轨迹：当前实现适配 SpatialVID 的 Pose、内参和帧索引。

输入：三个配套文件及原视频 PTS；输出：c2w 位姿、内参、源帧/时间对应。
数量不符直接报错，不静默截断；缺失帧不外推。来源轨迹本身也是估计值，
导入成功不表示得到了真实飞控位姿、米制速度或状态动作标签。
"""

import io


from pathlib import Path


import numpy as np

from scipy.spatial.transform import Rotation

from video2data.common.storage.local import atomic_json, atomic_bytes, sha256

from video2data.multisource.spatialvid import parse_indexes


from video2data.tasks.alignment.camera_pose_estimate.shared import *
from video2data.common.utils.timing import timed, span


@timed('alignment.import_validate_transform')
def source_pose(source, qc, folder):
    """将 SpatialVID 的 w2c（世界到相机）求逆为 c2w（相机到世界）。
    按原索引把位姿对回视频 PTS；位姿、内参、索引必须同长。
    四元数和矩阵结构通过检查仍不代表真实尺度已标定。
    """
    if source["kind"] != "spatialvid":
        return dict(execution="not_applicable", reason="source_camera_retained_not_imported" if source.get("source_camera_status") else "no_source_pose")
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable")
    roles = {row["role"]: row for row in source["sidecars"]}
    for key in ("indexes", "pose", "intrinsics"):
        if key not in roles or sha256(roles[key]["path"]) != roles[key]["sha256"]:
            raise ValueError("source_pose_hash_or_role_missing")
    indexes = [r["source_video_frame_index"] for r in parse_indexes(Path(roles["indexes"]["path"]).read_text())]
    with span('alignment.load_pose_intrinsics'):
        pose = np.load(roles["pose"]["path"], allow_pickle=False)
        intr = np.load(roles["intrinsics"]["path"], allow_pickle=False)
    if pose.shape != (len(indexes), 7) or intr.shape != (len(indexes), 4):
        raise ValueError("pose_intrinsics_index_count_mismatch")
    if not np.isfinite(pose).all() or not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, atol=.02):
        raise ValueError("source_quaternion_invalid")
    w2c = np.tile(np.eye(4), (len(indexes), 1, 1))
    w2c[:, :3, :3] = Rotation.from_quat(pose[:, 3:]).as_matrix()
    w2c[:, :3, 3] = pose[:, :3]
    with span('alignment.pose_frame_validation'):
        result = pose_result(np.linalg.inv(w2c), intr, np.array(indexes), qc["pts"], "source_provided_camera_estimate")
    result["intrinsics_units"] = "normalized_by_source_width_height"
    result["source_assets"] = {k: "asset_"+v["sha256"] for k,v in roles.items()}
    buff=io.BytesIO()
    np.savez_compressed(buff,c2w=np.linalg.inv(w2c),intrinsics=intr,source_frame_index=np.asarray(indexes),source_pts=np.asarray(qc["pts"])[indexes])
    atomic_bytes(folder/"camera_poses.npz",buff.getvalue())
    atomic_json(folder/"camera_poses.json",result)
    return result


"""相机轨迹入口：固定使用 ViPE。

输入仍是原视频及预处理范围；输出统一为可关联到源帧的估计相机运动。
这里没有把图像运动变成真实控制指令，也不以轨迹线是否漂亮来认定
绕行成功或没有碰撞。
"""
def estimate(source, segments, qc, segment_dir, folder, config):
    from .vipe import vipe_pose
    result = vipe_pose(source, segments, qc, segment_dir, folder, config)
    return dict(result, backend='vipe', camera_motion_estimate=True,
                metric_ground_truth=False, action_ground_truth=False)

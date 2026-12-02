"""相机轨迹后端入口：按配置选择 ViPE、Pi3 或 Pi3X。

输入仍是原视频及预处理范围；各后端保存自己的模型、版本、证据帧和失败原因。
输出统一为可关联到源帧的估计相机运动。这里没有把图像运动变成真实控制指令，
也不以轨迹线是否漂亮来认定绕行成功或没有碰撞。
"""
def estimate(source, segments, qc, segment_dir, folder, config):
    backend = config.get('trajectory', {}).get('backend', 'vipe')
    if backend == 'vipe':
        from .vipe import vipe_pose
        result = vipe_pose(source, segments, qc, segment_dir, folder, config)
    elif backend in {'pi3', 'pi3x'}:
        from .pi3 import pi3_pose
        result = pi3_pose(source, segments, qc, segment_dir, folder, config)
    else:
        raise ValueError('unknown_camera_pose_backend')
    return dict(result, backend=backend, camera_motion_estimate=True,
                metric_ground_truth=False, action_ground_truth=False)

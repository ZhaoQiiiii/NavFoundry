#!/bin/bash
# 在采集容器内直接启动 RoboKit LidarRender（LiDAR 点云渲染 + ROS bridge）。
# 用法: run_lidar_render.sh <scene-dir>

SCENE_DIR="${1:-}"
if [ -z "$SCENE_DIR" ]; then
    echo "用法: $0 <scene-dir>" >&2
    exit 1
fi
PCD_FILE="$SCENE_DIR/output/3dgs.pcd"

if [ ! -f "$PCD_FILE" ]; then
    echo -e "错误: 3dgs.pcd 文件不存在: $PCD_FILE"
    echo -e "请检查场景目录: $SCENE_DIR \n"
    exit 1
fi

# ROS Master / ROS_IP / DISPLAY 由 collect_group.sh 注入 tmux 会话并继承。
export LIDAR_ODOM_TOPIC="${LIDAR_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"
export LIDAR_LOCAL_TOPIC="${LIDAR_LOCAL_TOPIC:-/super/sim/cloud_registered}"
export LIDAR_GLOBAL_TOPIC="${LIDAR_GLOBAL_TOPIC:-/super/sim/global_pc}"
# 无 X11 时退回软件渲染，避免采集因缺少 DISPLAY 直接失败。
if [ -z "${DISPLAY:-}" ]; then
    export LIDAR_USE_XVFB="${LIDAR_USE_XVFB:-1}"
fi

# exec 让 tmux 窗口关闭时的 HUP 直接送达统一入口，由其回收渲染器与 bridge。
exec /opt/robokit/docker/entrypoint.sh lidar "$PCD_FILE"

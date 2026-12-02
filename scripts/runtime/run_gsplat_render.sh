#!/bin/bash
# 在采集容器内直接启动 RoboKit GsplatRender（RGB/深度渲染 + ROS bridge）。
# 用法: run_gsplat_render.sh <scene-dir>

SCENE_DIR="${1:-}"
if [ -z "$SCENE_DIR" ]; then
    echo "用法: $0 <scene-dir>" >&2
    exit 1
fi
PLY_FILE="$SCENE_DIR/output/3dgs.ply"

if [ ! -f "$PLY_FILE" ]; then
    echo -e "错误: 3dgs.ply 文件不存在: $PLY_FILE"
    echo -e "请检查场景目录: $SCENE_DIR \n"
    exit 1
fi

# ROS Master / ROS_IP / DISPLAY 由 collect_group.sh 注入 tmux 会话并继承。
export GSPLAT_ODOM_TOPIC="${GSPLAT_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"

# exec 让 tmux 窗口关闭时的 HUP 直接送达统一入口，由其回收渲染器与 bridge。
exec /opt/robokit/docker/entrypoint.sh gsplat "$PLY_FILE"

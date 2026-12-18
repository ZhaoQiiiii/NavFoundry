#!/bin/bash
# renderer_bridge.sh — 采集容器内的本地 ROS bridge。
#
# 渲染器运行在常驻 robokit 服务容器中；本脚本只负责把 TCP 渲染结果
# 转成采集容器自己 ROS master 下的话题。复用 vendors/RoboKit 的 bridge。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLLECTION_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNTIME_ROOT="$COLLECTION_ROOT/runtime"
ROBOKIT_VENDOR="$RUNTIME_ROOT/../vendors/RoboKit"
PYTHON_BIN="${RENDERER_PYTHON:-/usr/bin/python3}"

if [ -f /opt/ros/noetic/setup.bash ]; then
    set +u
    source /opt/ros/noetic/setup.bash
    set -u
fi

usage() {
    cat <<'EOF'
用法: renderer_bridge.sh --host HOST --scene-dir DIR \
           --gsplat-pose-port PORT --gsplat-frame-port PORT \
           --status-dir DIR [选项]

必填:
  --host HOST                 robokit 服务容器名或地址
  --scene-dir DIR             场景目录（容器内路径）
  --gsplat-pose-port PORT     gsplat 位姿端口
  --gsplat-frame-port PORT    gsplat 图像端口
  --status-dir DIR            bridge 退出码写入目录

选项:
  --lidar-pose-port PORT      LiDAR 位姿端口（与 --lidar-cloud-port 同时提供）
  --lidar-cloud-port PORT     LiDAR 点云端口
  --odom-topic TOPIC          odom 话题（默认 /super/sim/lidar_slam/odom）
  -h, --help                  显示帮助
EOF
}

die() {
    echo "renderer_bridge.sh: $*" >&2
    usage >&2
    exit 2
}

HOST=""
SCENE_DIR=""
STATUS_DIR=""
GSPLAT_POSE=""
GSPLAT_FRAME=""
LIDAR_POSE=""
LIDAR_CLOUD=""
ODOM_TOPIC="/super/sim/lidar_slam/odom"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --host) HOST="${2:?missing value for $1}"; shift 2 ;;
        --scene-dir) SCENE_DIR="${2:?missing value for $1}"; shift 2 ;;
        --status-dir) STATUS_DIR="${2:?missing value for $1}"; shift 2 ;;
        --gsplat-pose-port) GSPLAT_POSE="${2:?missing value for $1}"; shift 2 ;;
        --gsplat-frame-port) GSPLAT_FRAME="${2:?missing value for $1}"; shift 2 ;;
        --lidar-pose-port) LIDAR_POSE="${2:?missing value for $1}"; shift 2 ;;
        --lidar-cloud-port) LIDAR_CLOUD="${2:?missing value for $1}"; shift 2 ;;
        --odom-topic) ODOM_TOPIC="${2:?missing value for $1}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数: $1" ;;
    esac
done

[ -n "$HOST" ] || die "缺少 --host"
[ -n "$SCENE_DIR" ] || die "缺少 --scene-dir"
[ -n "$STATUS_DIR" ] || die "缺少 --status-dir"
[ -n "$GSPLAT_POSE" ] || die "缺少 --gsplat-pose-port"
[ -n "$GSPLAT_FRAME" ] || die "缺少 --gsplat-frame-port"
if { [ -n "$LIDAR_POSE" ] && [ -z "$LIDAR_CLOUD" ]; } \
    || { [ -z "$LIDAR_POSE" ] && [ -n "$LIDAR_CLOUD" ]; }; then
    die "--lidar-pose-port 与 --lidar-cloud-port 必须同时提供"
fi

mkdir -p "$STATUS_DIR" || die "无法创建状态目录: $STATUS_DIR"
rm -f "$STATUS_DIR/bridge.exit"

GSPLAT_PYTHONPATH="$ROBOKIT_VENDOR/tools/GsplatRender/runtime"
LIDAR_PYTHONPATH="$ROBOKIT_VENDOR/tools/SensorSim/runtime"
GSPLAT_PID=""
LIDAR_PID=""
STATUS_WRITTEN=0

write_status() {
    local code="$1"
    [ "$STATUS_WRITTEN" -eq 1 ] && return 0
    STATUS_WRITTEN=1
    mkdir -p "$STATUS_DIR" 2>/dev/null || true
    printf '%s\n' "$code" > "$STATUS_DIR/bridge.exit" 2>/dev/null || true
}

cleanup_children() {
    local pid
    for pid in "$GSPLAT_PID" "$LIDAR_PID"; do
        [ -n "$pid" ] || continue
        kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$GSPLAT_PID" "$LIDAR_PID"; do
        [ -n "$pid" ] || continue
        wait "$pid" 2>/dev/null || true
    done
}

finish() {
    local code="$1"
    cleanup_children
    write_status "$code"
    exit "$code"
}

trap 'finish 143' TERM
trap 'finish 130' INT

PYTHONPATH="$GSPLAT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" -u \
    "$ROBOKIT_VENDOR/tools/GsplatRender/runtime/gsplat_ros_bridge.py" \
    --host "$HOST" \
    --pose-port "$GSPLAT_POSE" \
    --frame-port "$GSPLAT_FRAME" \
    --odom-topic "$ODOM_TOPIC" &
GSPLAT_PID=$!

if [ -n "$LIDAR_POSE" ]; then
    PYTHONPATH="$LIDAR_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON_BIN" -u \
        "$ROBOKIT_VENDOR/tools/SensorSim/runtime/lidar_ros_bridge.py" \
        --host "$HOST" \
        --pose-port "$LIDAR_POSE" \
        --cloud-port "$LIDAR_CLOUD" \
        --odom-topic "$ODOM_TOPIC" \
        --pcd-file "$SCENE_DIR/output/mesh_surface.pcd" &
    LIDAR_PID=$!
    wait -n "$GSPLAT_PID" "$LIDAR_PID"
    rc=$?
else
    wait "$GSPLAT_PID"
    rc=$?
fi

cleanup_children
write_status "$rc"
exit "$rc"

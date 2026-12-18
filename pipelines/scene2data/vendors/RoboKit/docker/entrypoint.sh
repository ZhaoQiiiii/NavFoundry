#!/bin/bash
# robokit:latest 统一入口：gsplat、lidar、both 或 sensorsim。
#
# 各工具原先分散在 tools/*/docker/entrypoint.sh 的进程编排都合并到这里；
# 那三个文件保留为兼容转发（见各文件）。
set -euo pipefail
set -m

LOG_DIR="${ROBOKIT_LOG_DIR:-/logs}"
ROBOKIT_TMP="$(mktemp -d)"
PIDS=()

usage() {
    echo "用法: <gsplat <ply> [renderer 参数...]|lidar <pcd>|both <ply> <pcd>|sensorsim <scene> <sensor-config>>" >&2
}

# 同一容器内的每个子进程各占一个进程组，退出时按组发信号。
start_tool() {
    local log="$1"
    shift
    if [ -d "$LOG_DIR" ] && [ -w "$LOG_DIR" ]; then
        bash -c 'exec >>"$1" 2>&1; shift; exec "$@"' _ "$LOG_DIR/$log" "$@" &
    else
        "$@" &
    fi
    PIDS+=("$!")
}

cleanup() {
    local status="$1"
    trap - EXIT TERM INT HUP
    local pid attempt alive
    for pid in "${PIDS[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    # 子进程可能卡在第三方库的信号处理里；给短时间收尾后强制回收，
    # 避免 tmux/外部 kill 打断本函数时留下孤儿进程并继续占着端口锁。
    for attempt in $(seq 1 20); do
        alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 -- "-$pid" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [ "$alive" -eq 0 ] && break
        sleep 0.1
    done
    for pid in "${PIDS[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    rm -rf "$ROBOKIT_TMP"
    exit "$status"
}

on_signal() { cleanup $((128 + $1)); }
trap 'on_signal 15' TERM
trap 'on_signal 2' INT
trap 'on_signal 1' HUP
# 正常结束和校验失败也走同一套清理；保留原始退出状态。
trap 'cleanup $?' EXIT

# ---------------------------------------------------------------- GsplatRender

prepare_gsplat_ports() {
    if [ -z "${GSPLAT_POSE_PORT:-}" ] || [ -z "${GSPLAT_FRAME_PORT:-}" ]; then
        # shellcheck source=/dev/null
        source /opt/robokit/scripts/lib/port_alloc.sh
        robokit_reserve_auto 19080 2 \
            || { echo "错误: 19080 附近没有可用的 renderer 端口" >&2; exit 1; }
        export GSPLAT_POSE_PORT="${ROBOKIT_PORTS[0]}"
        export GSPLAT_FRAME_PORT="${ROBOKIT_PORTS[1]}"
        echo "[ports] gsplat pose=$GSPLAT_POSE_PORT frame=$GSPLAT_FRAME_PORT"
    fi
}

start_gsplat() {
    local ply="$1"
    shift
    local app=/opt/gsplat-render
    local host="${GSPLAT_HOST:-127.0.0.1}"
    local pose_port="${GSPLAT_POSE_PORT:-19080}"
    local frame_port="${GSPLAT_FRAME_PORT:-19081}"
    local odom_topic="${GSPLAT_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"

    start_tool gsplat_renderer.log \
        /opt/gsplat-venv/bin/python -u "$app/runtime/gsplat_render_tcp.py" \
        --ply_file "$ply" \
        --params_file "$app/config/params.yaml" \
        --host "$host" \
        --pose-port "$pose_port" \
        --frame-port "$frame_port" \
        --enable_gimbal "$@"

    start_tool gsplat_renderer.log \
        bash -c 'set +u; source /opt/ros/noetic/setup.bash; set -u; exec "$@"' _ \
        /usr/bin/python3 -u "$app/runtime/gsplat_ros_bridge.py" \
        --host "$host" \
        --pose-port "$pose_port" \
        --frame-port "$frame_port" \
        --odom-topic "$odom_topic"
}

# -------------------------------------------------------------- Legacy LiDAR

prepare_lidar_ports() {
    if [ -z "${LIDAR_POSE_PORT:-}" ] || [ -z "${LIDAR_CLOUD_PORT:-}" ]; then
        # shellcheck source=/dev/null
        source /opt/robokit/scripts/lib/port_alloc.sh
        robokit_reserve_auto 19082 2 \
            || { echo "错误: 19082 附近没有可用的 renderer 端口" >&2; exit 1; }
        export LIDAR_POSE_PORT="${ROBOKIT_PORTS[0]}"
        export LIDAR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
        echo "[ports] lidar pose=$LIDAR_POSE_PORT cloud=$LIDAR_CLOUD_PORT"
    fi
}

start_lidar() {
    local pcd="$1"
    local host="${LIDAR_HOST:-127.0.0.1}"
    local pose_port="${LIDAR_POSE_PORT:-19082}"
    local cloud_port="${LIDAR_CLOUD_PORT:-19083}"
    local odom_topic="${LIDAR_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"
    local local_topic="${LIDAR_LOCAL_TOPIC:-/super/sim/cloud_registered}"
    local global_topic="${LIDAR_GLOBAL_TOPIC:-/super/sim/global_pc}"
    local frame_id="${LIDAR_FRAME_ID:-world}"
    local config="${LIDAR_CONFIG:-/opt/robokit/config/sensorsim.yaml}"
    if [ -z "${LIDAR_CONFIG:-}" ] && [ ! -f "$config" ] && \
       [ -f /opt/lidar-render/config/params.yaml ]; then
        config=/opt/lidar-render/config/params.yaml
    fi

    # PLY 点云先转成 binary PCD；renderer 和 bridge 都只读 PCD。
    if [ "$(head -c 3 "$pcd" 2>/dev/null)" = "ply" ]; then
        local converted="$ROBOKIT_TMP/lidar_render_scene.pcd"
        echo "[legacy LiDAR] 转换 PLY -> PCD: $pcd"
        /usr/bin/python3 -u /opt/lidar-render/runtime/ply_to_pcd.py "$pcd" "$converted"
        pcd="$converted"
    fi

    # Independent CPU/CUDA backends need no DISPLAY or Xvfb; LIDAR_USE_XVFB
    # remains accepted for compatibility and is ignored.
    start_tool lidar_render.log \
        /opt/lidar-render/bin/lidar_render_tcp \
        --pcd_file "$pcd" \
        --config_file "$config" \
        --host "$host" \
        --pose_port "$pose_port" \
        --cloud_port "$cloud_port" \
        --frame_id "$frame_id" \
        --backend "${LIDAR_BACKEND:-auto}" \
        --cuda-device "${LIDAR_CUDA_DEVICE:-0}"

    start_tool lidar_render.log \
        bash -c 'set +u; source /opt/ros/noetic/setup.bash; set -u; exec "$@"' _ \
        /usr/bin/python3 -u /opt/lidar-render/runtime/lidar_ros_bridge.py \
        --host "$host" \
        --pose-port "$pose_port" \
        --cloud-port "$cloud_port" \
        --odom-topic "$odom_topic" \
        --local-cloud-topic "$local_topic" \
        --global-cloud-topic "$global_topic" \
        --pcd-file "$pcd" \
        --frame-id "$frame_id"
}

# ------------------------------------------------------------------ SensorSim

sensorsim_mode() {
    /usr/bin/python3 - "$1" <<'PY'
import sys
import yaml

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = yaml.safe_load(handle)
print((data or {}).get("mode", ""))
PY
}

prepare_sensorsim_ports() {
    local mode="$1"
    local need_cloud=0 need_depth=0
    [ "$mode" != "depth" ] && need_cloud=1
    [ "$mode" != "lidar" ] && need_depth=1

    if [ -n "${SENSOR_POSE_PORT:-}${SENSOR_CLOUD_PORT:-}${SENSOR_DEPTH_PORT:-}" ]; then
        [ -n "${SENSOR_POSE_PORT:-}" ] \
            || { echo "错误: 缺少 SENSOR_POSE_PORT" >&2; exit 2; }
        if [ "$need_cloud" -eq 1 ]; then
            [ -n "${SENSOR_CLOUD_PORT:-}" ] \
                || { echo "错误: 缺少 SENSOR_CLOUD_PORT" >&2; exit 2; }
        fi
        if [ "$need_depth" -eq 1 ]; then
            [ -n "${SENSOR_DEPTH_PORT:-}" ] \
                || { echo "错误: 缺少 SENSOR_DEPTH_PORT" >&2; exit 2; }
        fi
        echo "[ports] sensorsim mode=$mode pose=$SENSOR_POSE_PORT cloud=${SENSOR_CLOUD_PORT:-<off>} depth=${SENSOR_DEPTH_PORT:-<off>} (explicit)"
        return 0
    fi

    # shellcheck source=/dev/null
    source /opt/robokit/scripts/lib/port_alloc.sh
    case "$mode" in
        both)
            robokit_reserve_auto 19100 3 \
                || { echo "错误: 19100 附近没有可用的 SensorSim 端口" >&2; exit 2; }
            SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
            SENSOR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
            SENSOR_DEPTH_PORT="${ROBOKIT_PORTS[2]}"
            ;;
        lidar)
            robokit_reserve_auto 19100 2 \
                || { echo "错误: 19100 附近没有可用的 SensorSim 端口" >&2; exit 2; }
            SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
            SENSOR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
            ;;
        depth)
            local offset reserved=0
            for ((offset = 0; offset < ROBOKIT_PORT_SEARCH_LIMIT; offset++)); do
                if robokit_reserve_ports $((19100 + offset)) $((19102 + offset)); then
                    reserved=1
                    break
                fi
            done
            [ "$reserved" -eq 1 ] \
                || { echo "错误: 19100/19102 附近没有可用的 SensorSim 端口" >&2; exit 2; }
            SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
            SENSOR_DEPTH_PORT="${ROBOKIT_PORTS[1]}"
            ;;
        *)
            echo "错误: 未知 sensorsim mode: $mode" >&2
            exit 2
            ;;
    esac
    export SENSOR_POSE_PORT
    [ -n "${SENSOR_CLOUD_PORT:-}" ] && export SENSOR_CLOUD_PORT
    [ -n "${SENSOR_DEPTH_PORT:-}" ] && export SENSOR_DEPTH_PORT
    echo "[ports] sensorsim mode=$mode pose=$SENSOR_POSE_PORT cloud=${SENSOR_CLOUD_PORT:-<off>} depth=${SENSOR_DEPTH_PORT:-<off>}"
}

start_sensorsim() {
    local pcd="$1"
    local config="$2"
    local host="${SENSOR_HOST:-127.0.0.1}"
    local pose_port="${SENSOR_POSE_PORT:-19100}"
    local cloud_port="${SENSOR_CLOUD_PORT:-19101}"
    local depth_port="${SENSOR_DEPTH_PORT:-19102}"
    local odom_topic="${SENSOR_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"
    local local_topic="${SENSOR_LOCAL_TOPIC:-/super/sim/cloud_registered}"
    local global_topic="${SENSOR_GLOBAL_TOPIC:-/super/sim/global_pc}"
    local depth_topic="${SENSOR_DEPTH_TOPIC:-/sensor_sim/depth/image_raw}"
    local camera_info_topic="${SENSOR_CAMERA_INFO_TOPIC:-/sensor_sim/depth/camera_info}"
    # Independent CPU/CUDA backends need no DISPLAY or Xvfb; SENSOR_USE_XVFB
    # remains accepted for compatibility and is ignored.
    echo "[sensorsim] config: $config"
    start_tool sensorsim_render.log \
        /opt/sensor-sim/bin/sensor_sim_tcp \
        --pcd_file "$pcd" \
        --config_file "$config" \
        --host "$host" \
        --pose_port "$pose_port" \
        --cloud_port "$cloud_port" \
        --depth_port "$depth_port" \
        --backend "${SENSOR_BACKEND:-auto}" \
        --cuda-device "${SENSOR_CUDA_DEVICE:-0}"

    start_tool sensorsim_bridge.log \
        bash -c 'set +u; source /opt/ros/noetic/setup.bash; set -u; \
                 export PYTHONPATH=/opt/sensor-sim/runtime:${PYTHONPATH}; exec "$@"' _ \
        /usr/bin/python3 -u /opt/sensor-sim/runtime/sensor_ros_bridge.py \
        --host "$host" \
        --pose-port "$pose_port" \
        --cloud-port "$cloud_port" \
        --depth-port "$depth_port" \
        --config_file "$config" \
        --odom-topic "$odom_topic" \
        --local-cloud-topic "$local_topic" \
        --global-cloud-topic "$global_topic" \
        --depth-image-topic "$depth_topic" \
        --camera-info-topic "$camera_info_topic" \
        --pcd-file "$pcd"
}

# -------------------------------------------------------------------- dispatch

tool="${1:-}"
PLY_FILE=""
PCD_FILE=""
SENSOR_CONFIG=""
SENSORSIM=0
LEGACY_LIDAR=0
GSPLAT_EXTRA=()
case "$tool" in
    gsplat)
        shift
        PLY_FILE="${1:-}"
        [ -n "$PLY_FILE" ] || { usage; exit 2; }
        [ -f "$PLY_FILE" ] || { echo "错误: PLY 文件不存在: $PLY_FILE" >&2; exit 2; }
        shift
        GSPLAT_EXTRA=("$@")
        ;;
    lidar)
        shift
        PCD_FILE="${1:-}"
        [ -n "$PCD_FILE" ] || { usage; exit 2; }
        [ -f "$PCD_FILE" ] || { echo "错误: 场景文件不存在: $PCD_FILE" >&2; exit 2; }
        [ "$#" -le 1 ] || { usage; exit 2; }
        LEGACY_LIDAR=1
        ;;
    both)
        shift
        PLY_FILE="${1:-}"
        PCD_FILE="${2:-}"
        if [ -z "$PLY_FILE" ] || [ -z "$PCD_FILE" ]; then
            usage
            exit 2
        fi
        [ -f "$PLY_FILE" ] || { echo "错误: PLY 文件不存在: $PLY_FILE" >&2; exit 2; }
        [ -f "$PCD_FILE" ] || { echo "错误: PCD 文件不存在: $PCD_FILE" >&2; exit 2; }
        LEGACY_LIDAR=1
        ;;
    sensorsim)
        shift
        PCD_FILE="${1:-}"
        SENSOR_CONFIG="${2:-}"
        if [ -z "$PCD_FILE" ] || [ -z "$SENSOR_CONFIG" ]; then
            usage
            exit 2
        fi
        [ -f "$PCD_FILE" ] || { echo "错误: 场景文件不存在: $PCD_FILE" >&2; exit 2; }
        [ -f "$SENSOR_CONFIG" ] || { echo "错误: 传感器配置不存在: $SENSOR_CONFIG" >&2; exit 2; }
        [ "$#" -le 2 ] || { usage; exit 2; }
        SENSORSIM=1
        if [ -n "${SENSORSIM_PLY_FILE:-}" ]; then
            PLY_FILE="$SENSORSIM_PLY_FILE"
            [ -f "$PLY_FILE" ] || { echo "错误: PLY 文件不存在: $PLY_FILE" >&2; exit 2; }
        fi
        if [ "${SENSORSIM_WITH_LEGACY_LIDAR:-0}" = "1" ]; then
            LEGACY_LIDAR=1
        fi
        ;;
    *)
        usage
        exit 2
        ;;
esac

# 所有校验和端口预留都在启动进程之前完成。
if [ -n "$PLY_FILE" ]; then
    prepare_gsplat_ports
fi
if [ "$LEGACY_LIDAR" -eq 1 ]; then
    prepare_lidar_ports
fi
if [ "$SENSORSIM" -eq 1 ]; then
    SENSOR_MODE="$(sensorsim_mode "$SENSOR_CONFIG")"
    [ -n "$SENSOR_MODE" ] \
        || { echo "错误: 无法读取 sensorsim mode: $SENSOR_CONFIG" >&2; exit 2; }
    prepare_sensorsim_ports "$SENSOR_MODE"
fi

if [ -n "$PLY_FILE" ]; then
    start_gsplat "$PLY_FILE" "${GSPLAT_EXTRA[@]}"
fi
if [ "$LEGACY_LIDAR" -eq 1 ]; then
    start_lidar "$PCD_FILE"
fi
if [ "$SENSORSIM" -eq 1 ]; then
    start_sensorsim "$PCD_FILE" "$SENSOR_CONFIG"
fi

# 任一工具退出即停止其余工具，并把它（或信号）的退出状态传回。
status=0
wait -n || status=$?
cleanup "$status"

#!/bin/bash
# SensorSim launcher and docker-argument builder.
#
# Usage (standalone):
#   bash scripts/runtime/run_sensorsim.sh --pcd scene.pcd --config sensorsim.yaml [options]
#
# run.sh sources this file and calls sensorsim_prepare_args() instead of main.
#
# Options:
#   --name NAME           容器名，默认 robokit-sensorsim
#   --pcd FILE            PCD 或点云 PLY（必填）
#   --config FILE         传感器 YAML（必填）
#   --odom-topic T        订阅的 odom 话题
#   --local-topic T       局部点云话题
#   --global-topic T      全局点云话题
#   --depth-topic T       深度 Image 话题
#   --camera-info-topic T CameraInfo 话题
#   --use-xvfb            没有 DISPLAY 时用 xvfb-run
#   --log-dir DIR         宿主日志目录
#   -d, --detach          后台运行
#
# Env: IMAGE、DISPLAY、ROS_MASTER_URI、SENSOR_POSE_PORT、SENSOR_CLOUD_PORT、
#      SENSOR_DEPTH_PORT

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/run_common.sh"

NAME="robokit-sensorsim"
PCD_FILE=""
SENSOR_CONFIG=""
ODOM_TOPIC="/super/sim/lidar_slam/odom"
LOCAL_TOPIC="/super/sim/cloud_registered"
GLOBAL_TOPIC="/super/sim/global_pc"
DEPTH_TOPIC="/sensor_sim/depth/image_raw"
CAMERA_INFO_TOPIC="/sensor_sim/depth/camera_info"
USE_XVFB=0
LOG_DIR=""
DETACH=0
SENSORSIM_MODE=""
BACKEND=""
CUDA_DEVICE=""

usage() {
    cat >&2 <<'EOF'
用法: bash scripts/runtime/run_sensorsim.sh --pcd FILE --config FILE [选项]

选项:
  --name NAME           容器名，默认 robokit-sensorsim
  --pcd FILE            PCD 或点云 PLY（必填）
  --config FILE         传感器 YAML（必填）
  --odom-topic T        默认 /super/sim/lidar_slam/odom
  --local-topic T       默认 /super/sim/cloud_registered
  --global-topic T      默认 /super/sim/global_pc
  --depth-topic T       默认 /sensor_sim/depth/image_raw
  --camera-info-topic T 默认 /sensor_sim/depth/camera_info
  --use-xvfb            兼容参数；独立后端不再需要 Xvfb
  --backend VALUE       auto/cuda/cpu（高于 YAML，默认 auto）
  --cuda-device ID      非负整数，默认 0
  --log-dir DIR         宿主日志目录
  -d, --detach          后台运行
EOF
}

sensor_mode_from_config() {
    local config="$1"
    local mode
    mode="$(python3 - "$config" <<'PY'
import sys

import yaml

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = yaml.safe_load(handle)
print((data or {}).get("mode", ""))
PY
)"
    case "$mode" in
        lidar|depth|both) echo "$mode" ;;
        *) die "无法从传感器配置读取 mode: $config" ;;
    esac
}

reserve_sensorsim_ports() {
    local mode="$1"
    local need_cloud=0 need_depth=0
    [ "$mode" != "depth" ] && need_cloud=1
    [ "$mode" != "lidar" ] && need_depth=1
    # A stale variable from a previous mode must not leak into this launch.
    [ "$need_cloud" -eq 0 ] && unset SENSOR_CLOUD_PORT
    [ "$need_depth" -eq 0 ] && unset SENSOR_DEPTH_PORT

    if [ -n "${SENSOR_POSE_PORT:-}" ] || \
       { [ "$need_cloud" -eq 1 ] && [ -n "${SENSOR_CLOUD_PORT:-}" ]; } || \
       { [ "$need_depth" -eq 1 ] && [ -n "${SENSOR_DEPTH_PORT:-}" ]; }; then
        [ -n "${SENSOR_POSE_PORT:-}" ] || die "缺少 SENSOR_POSE_PORT"
        if [ "$need_cloud" -eq 1 ]; then
            [ -n "${SENSOR_CLOUD_PORT:-}" ] || die "缺少 SENSOR_CLOUD_PORT"
        fi
        if [ "$need_depth" -eq 1 ]; then
            [ -n "${SENSOR_DEPTH_PORT:-}" ] || die "缺少 SENSOR_DEPTH_PORT"
        fi
        local -a explicit=( "$SENSOR_POSE_PORT" )
        [ "$need_cloud" -eq 1 ] && explicit+=( "$SENSOR_CLOUD_PORT" )
        [ "$need_depth" -eq 1 ] && explicit+=( "$SENSOR_DEPTH_PORT" )
        robokit_reserve_ports "${explicit[@]}" \
            || die "显式 SENSOR_POSE/CLOUD/DEPTH_PORT 被占用"
        SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
        if [ "$need_cloud" -eq 1 ]; then
            SENSOR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
        fi
        if [ "$need_depth" -eq 1 ]; then
            local depth_index=1
            [ "$need_cloud" -eq 1 ] && depth_index=2
            SENSOR_DEPTH_PORT="${ROBOKIT_PORTS[$depth_index]}"
        fi
    else
        case "$mode" in
            both)
                robokit_reserve_auto 19100 3 \
                    || die "19100 附近没有可用的 SensorSim 端口"
                SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
                SENSOR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
                SENSOR_DEPTH_PORT="${ROBOKIT_PORTS[2]}"
                ;;
            lidar)
                robokit_reserve_auto 19100 2 \
                    || die "19100 附近没有可用的 SensorSim 端口"
                SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
                SENSOR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
                ;;
            depth)
                local offset
                for ((offset = 0; offset < ROBOKIT_PORT_SEARCH_LIMIT; offset++)); do
                    if robokit_reserve_ports $((19100 + offset)) $((19102 + offset)); then
                        break
                    fi
                done
                [ "${#ROBOKIT_PORTS[@]}" -eq 2 ] \
                    || die "19100/19102 附近没有可用的 SensorSim 端口"
                SENSOR_POSE_PORT="${ROBOKIT_PORTS[0]}"
                SENSOR_DEPTH_PORT="${ROBOKIT_PORTS[1]}"
                ;;
        esac
    fi
    export SENSOR_POSE_PORT
    [ -n "${SENSOR_CLOUD_PORT:-}" ] && export SENSOR_CLOUD_PORT
    [ -n "${SENSOR_DEPTH_PORT:-}" ] && export SENSOR_DEPTH_PORT
    info "[ports] sensorsim mode=$mode pose=$SENSOR_POSE_PORT" \
         "cloud=${SENSOR_CLOUD_PORT:-<off>} depth=${SENSOR_DEPTH_PORT:-<off>}"
}

# Fills the global SENSORSIM_ARGS with the docker arguments this tool needs.
# mount_code=1 adds the host code/config bind mounts used by the standalone
# debug entry; run.sh passes 0 and uses the image contents.
sensorsim_prepare_args() {
    local pcd_abs="$1"
    local config_abs="$2"
    local odom_topic="$3"
    local local_topic="$4"
    local global_topic="$5"
    local depth_topic="$6"
    local camera_info_topic="$7"
    local use_xvfb="$8"
    local mount_code="$9"
    local backend="${10:-}"
    local device="${11:-}"

    [ -f "$pcd_abs" ] || die "场景文件不存在: $pcd_abs"
    [ -f "$config_abs" ] || die "传感器配置不存在: $config_abs"
    SENSORSIM_MODE="$(sensor_mode_from_config "$config_abs")"
    sensor_backend_resolve SENSOR "$config_abs" "$backend" "$device"
    reserve_sensorsim_ports "$SENSORSIM_MODE"

    local config_dir config_name
    config_dir="$(dirname "$config_abs")"
    config_name="$(basename "$config_abs")"
    info "[sensorsim] config: $config_abs (容器内 /data/sensor-config/$config_name)"

    SENSORSIM_ARGS=(
        -e "SENSOR_POSE_PORT=$SENSOR_POSE_PORT"
        -e "SENSOR_CONFIG_FILE=/data/sensor-config/$config_name"
        -e "SENSOR_ODOM_TOPIC=$odom_topic"
        -e "SENSOR_LOCAL_TOPIC=$local_topic"
        -e "SENSOR_GLOBAL_TOPIC=$global_topic"
        -e "SENSOR_DEPTH_TOPIC=$depth_topic"
        -e "SENSOR_CAMERA_INFO_TOPIC=$camera_info_topic"
        -e "SENSOR_USE_XVFB=$use_xvfb"
        -e "SENSOR_BACKEND=$SENSOR_BACKEND"
        -e "SENSOR_CUDA_DEVICE=$SENSOR_CUDA_DEVICE"
        -v "$pcd_abs:/data/scene.pcd:ro"
        -v "$config_dir:/data/sensor-config:ro"
    )
    if [ -n "${SENSOR_HOST:-}" ]; then
        SENSORSIM_ARGS+=(-e "SENSOR_HOST=$SENSOR_HOST")
    fi
    if [ -n "${SENSOR_CLOUD_PORT:-}" ]; then
        SENSORSIM_ARGS+=(-e "SENSOR_CLOUD_PORT=$SENSOR_CLOUD_PORT")
    fi
    if [ -n "${SENSOR_DEPTH_PORT:-}" ]; then
        SENSORSIM_ARGS+=(-e "SENSOR_DEPTH_PORT=$SENSOR_DEPTH_PORT")
    fi
    if [ "$mount_code" -eq 1 ]; then
        SENSORSIM_ARGS+=(
            -v "$ROBOKIT_ROOT/tools/SensorSim/runtime:/opt/sensor-sim/runtime:ro"
            -v "$ROBOKIT_ROOT/tools/SensorSim/configs:/opt/sensor-sim/configs:ro"
            -v "$ROBOKIT_ROOT/docker/entrypoint.sh:/opt/robokit/docker/entrypoint.sh:ro"
        )
    fi
}

main() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --name) [ "$#" -ge 2 ] || die "--name 需要参数"; NAME="$2"; shift 2 ;;
            --pcd) [ "$#" -ge 2 ] || die "--pcd 需要参数"; PCD_FILE="$2"; shift 2 ;;
            --config) [ "$#" -ge 2 ] || die "--config 需要参数"; SENSOR_CONFIG="$2"; shift 2 ;;
            --odom-topic) [ "$#" -ge 2 ] || die "--odom-topic 需要参数"; ODOM_TOPIC="$2"; shift 2 ;;
            --local-topic) [ "$#" -ge 2 ] || die "--local-topic 需要参数"; LOCAL_TOPIC="$2"; shift 2 ;;
            --global-topic) [ "$#" -ge 2 ] || die "--global-topic 需要参数"; GLOBAL_TOPIC="$2"; shift 2 ;;
            --depth-topic) [ "$#" -ge 2 ] || die "--depth-topic 需要参数"; DEPTH_TOPIC="$2"; shift 2 ;;
            --camera-info-topic) [ "$#" -ge 2 ] || die "--camera-info-topic 需要参数"; CAMERA_INFO_TOPIC="$2"; shift 2 ;;
            --use-xvfb) USE_XVFB=1; shift ;;
            --backend) [ "$#" -ge 2 ] || die "--backend 需要参数"; BACKEND="$2"; shift 2 ;;
            --cuda-device) [ "$#" -ge 2 ] || die "--cuda-device 需要参数"; CUDA_DEVICE="$2"; shift 2 ;;
            --log-dir) [ "$#" -ge 2 ] || die "--log-dir 需要参数"; LOG_DIR="$2"; shift 2 ;;
            -d|--detach) DETACH=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage; die "未知选项 $1" ;;
        esac
    done
    [ -n "$PCD_FILE" ] || { usage; exit 2; }
    [ -n "$SENSOR_CONFIG" ] || { usage; exit 2; }

    require_docker
    require_image
    common_container_args
    log_mount_args

    sensorsim_prepare_args "$(realpath "$PCD_FILE")" "$(realpath "$SENSOR_CONFIG")" \
        "$ODOM_TOPIC" "$LOCAL_TOPIC" "$GLOBAL_TOPIC" "$DEPTH_TOPIC" \
        "$CAMERA_INFO_TOPIC" "$USE_XVFB" 1 "$BACKEND" "$CUDA_DEVICE"

    local -a gpu_flags=()
    local allow_retry=0
    if [ "$SENSOR_NEEDS_GPU" -eq 1 ]; then
        local probe_status=0
        gpu_probe_image "$SENSOR_CUDA_DEVICE" || probe_status=$?
        if [ "$probe_status" -eq 0 ]; then
            gpu_flags=(--gpus all)
            if [ "$SENSOR_BACKEND" = "auto" ]; then
                allow_retry=1
            fi
        elif [ "$SENSOR_BACKEND" = "cuda" ]; then
            die "CUDA 后端不可用（probe 退出码 $probe_status）"
        else
            info "[backend] 无可用 GPU；auto 以无 GPU 容器启动"
            gpu_flags=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void)
        fi
    else
        gpu_flags=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void)
    fi

    if [ -n "${DISPLAY:-}" ]; then
        command -v xhost >/dev/null 2>&1 && xhost +local: >/dev/null 2>&1 || true
    fi

    local config_name
    config_name="$(basename "$(realpath "$SENSOR_CONFIG")")"
    local -a base_args=(
        "${COMMON_ARGS[@]}"
        "${LOG_ARGS[@]}"
        "${SENSORSIM_ARGS[@]}"
        --name "$NAME"
        --entrypoint /opt/robokit/docker/entrypoint.sh
        "$IMAGE" sensorsim /data/scene.pcd "/data/sensor-config/$config_name"
    )
    local -a args=("${gpu_flags[@]}" "${base_args[@]}")
    FALLBACK_DOCKER_ARGS=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void "${base_args[@]}")
    [ -n "$LOG_DIR" ] && DOCKER_TEE_LOG="$LOG_DIR/sensorsim.log"

    if [ "$DETACH" -eq 1 ]; then
        if [ "$allow_retry" -eq 1 ]; then
            FALLBACK_DOCKER_ARGS=(-d "${FALLBACK_DOCKER_ARGS[@]}")
        fi
        run_docker_with_fallback "$allow_retry" -d "${args[@]}"
        robokit_hold_reservations "$NAME"
        info "SensorSim 容器已启动: $NAME"
        echo "查看日志: docker logs -f $NAME"
        echo "停止: docker rm -f $NAME"
    else
        run_docker_with_fallback "$allow_retry" --rm "${args[@]}"
    fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi

#!/bin/bash
# Legacy LiDAR launcher and arg builder.
#
# Usage (standalone):
#   bash scripts/runtime/run_lidar.sh --pcd scene.pcd [options]
#
# run.sh sources this file and calls lidar_prepare_args() instead of main.
#
# Options:
#   --name NAME        容器名，默认 robokit-lidar
#   --pcd FILE         PCD 或点云 PLY（必填）
#   --odom-topic T     订阅的 odom 话题，默认 /super/sim/lidar_slam/odom
#   --local-topic T    局部点云输出话题，默认 /super/sim/cloud_registered
#   --global-topic T   全局点云输出话题，默认 /super/sim/global_pc
#   --config FILE      legacy lidar 配置（缺省从 configs/base.yaml 生成）
#   --use-xvfb         没有 DISPLAY 时用 xvfb-run
#   --log-dir DIR      宿主日志目录；设置后写 lidar_render.log
#   -d, --detach       后台运行；默认前台运行且退出后删除容器
#
# Env: IMAGE（默认 robokit:latest）、DISPLAY、ROS_MASTER_URI

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/run_common.sh"

NAME="robokit-lidar"
PCD_FILE=""
ODOM_TOPIC="/super/sim/lidar_slam/odom"
LOCAL_TOPIC="/super/sim/cloud_registered"
GLOBAL_TOPIC="/super/sim/global_pc"
USE_XVFB=0
LOG_DIR=""
DETACH=0
CONFIG_FILE=""
BACKEND=""
CUDA_DEVICE=""

usage() {
    cat >&2 <<'EOF'
用法: bash scripts/runtime/run_lidar.sh --pcd FILE [选项]

选项:
  --name NAME        容器名，默认 robokit-lidar
  --pcd FILE         PCD 或点云 PLY（必填）
  --odom-topic T     odom 话题，默认 /super/sim/lidar_slam/odom
  --local-topic T    局部点云输出话题，默认 /super/sim/cloud_registered
  --global-topic T   全局点云输出话题，默认 /super/sim/global_pc
  --config FILE      legacy lidar 配置（缺省从 configs/base.yaml 生成）
  --use-xvfb         兼容参数；独立后端不再需要 Xvfb
  --backend VALUE    auto/cuda/cpu（高于 YAML，默认 auto）
  --cuda-device ID   非负整数，默认 0
  --log-dir DIR      宿主日志目录；设置后写 lidar_render.log
  -d, --detach       后台运行
EOF
}

# Fills the global LIDAR_ARGS with the docker arguments this tool needs.
# mount_code=1 adds the host code/config/entrypoint bind mounts used by the
# standalone debug entry; run.sh passes 0 and uses the image contents.
# mount_pcd=0 lets a coexisting SensorSim own the /data/scene.pcd mount.
lidar_prepare_args() {
    local pcd_abs="$1"
    local odom_topic="$2"
    local local_topic="$3"
    local global_topic="$4"
    local use_xvfb="$5"
    local mount_code="$6"
    local mount_pcd="${7:-1}"
    local config_abs="${8:-}"
    local backend="${9:-}"
    local device="${10:-}"

    [ -f "$pcd_abs" ] || die "场景文件不存在: $pcd_abs"

    if [ -z "$config_abs" ] && [ -f "$ROBOKIT_ROOT/configs/base.yaml" ]; then
        python3 "$ROBOKIT_ROOT/scripts/lib/render_default_configs.py" \
            "$ROBOKIT_ROOT/configs/base.yaml" \
            "$ROBOKIT_ROOT/logs/configs" --tool sensorsim >/dev/null \
            || die "无法从 configs/base.yaml 生成 sensorsim 配置"
        config_abs="$ROBOKIT_ROOT/logs/configs/sensorsim.yaml"
    fi
    if [ -n "$config_abs" ]; then
        [ -f "$config_abs" ] || die "lidar 配置不存在: $config_abs"
    fi
    [ -n "$config_abs" ] || die "缺少 lidar 配置，无法解析后端"
    sensor_backend_resolve LIDAR "$config_abs" "$backend" "$device"

    # 端口是 renderer ↔ bridge 的内部通道；默认端口被占用时自动顺延。
    if [ -z "${LIDAR_POSE_PORT:-}" ] || [ -z "${LIDAR_CLOUD_PORT:-}" ]; then
        robokit_reserve_auto 19082 2 || die "19082 附近没有可用的 renderer 端口"
        LIDAR_POSE_PORT="${ROBOKIT_PORTS[0]}"
        LIDAR_CLOUD_PORT="${ROBOKIT_PORTS[1]}"
        export LIDAR_POSE_PORT LIDAR_CLOUD_PORT
        info "[ports] lidar pose=$LIDAR_POSE_PORT cloud=$LIDAR_CLOUD_PORT"
    fi

    LIDAR_ARGS=(
        -e "LIDAR_POSE_PORT=$LIDAR_POSE_PORT"
        -e "LIDAR_CLOUD_PORT=$LIDAR_CLOUD_PORT"
        -e "LIDAR_ODOM_TOPIC=$odom_topic"
        -e "LIDAR_LOCAL_TOPIC=$local_topic"
        -e "LIDAR_GLOBAL_TOPIC=$global_topic"
        -e "LIDAR_USE_XVFB=$use_xvfb"
        -e "LIDAR_BACKEND=$LIDAR_BACKEND"
        -e "LIDAR_CUDA_DEVICE=$LIDAR_CUDA_DEVICE"
    )
    if [ -n "${LIDAR_HOST:-}" ]; then
        LIDAR_ARGS+=(-e "LIDAR_HOST=$LIDAR_HOST")
    fi
    if [ -n "${LIDAR_FRAME_ID:-}" ]; then
        LIDAR_ARGS+=(-e "LIDAR_FRAME_ID=$LIDAR_FRAME_ID")
    fi
    if [ -n "$config_abs" ]; then
        LIDAR_ARGS+=(
            -e "LIDAR_CONFIG=/data/lidar-config.yaml"
            -v "$config_abs:/data/lidar-config.yaml:ro"
        )
    fi
    if [ "$mount_pcd" -eq 1 ]; then
        LIDAR_ARGS+=(-v "$pcd_abs:/data/scene.pcd:ro")
    fi
    if [ "$mount_code" -eq 1 ]; then
        LIDAR_ARGS+=(
            -v "$ROBOKIT_ROOT/tools/SensorSim/runtime:/opt/lidar-render/runtime:ro"
            -v "$ROBOKIT_ROOT/docker/entrypoint.sh:/opt/robokit/docker/entrypoint.sh:ro"
        )
    fi
}

main() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --name)
                [ "$#" -ge 2 ] || die "--name 需要参数"
                NAME="$2"
                shift 2
                ;;
            --pcd)
                [ "$#" -ge 2 ] || die "--pcd 需要参数"
                PCD_FILE="$2"
                shift 2
                ;;
            --odom-topic)
                [ "$#" -ge 2 ] || die "--odom-topic 需要参数"
                ODOM_TOPIC="$2"
                shift 2
                ;;
            --local-topic)
                [ "$#" -ge 2 ] || die "--local-topic 需要参数"
                LOCAL_TOPIC="$2"
                shift 2
                ;;
            --global-topic)
                [ "$#" -ge 2 ] || die "--global-topic 需要参数"
                GLOBAL_TOPIC="$2"
                shift 2
                ;;
            --config)
                [ "$#" -ge 2 ] || die "--config 需要参数"
                CONFIG_FILE="$2"
                shift 2
                ;;
            --use-xvfb)
                USE_XVFB=1
                shift
                ;;
            --backend)
                [ "$#" -ge 2 ] || die "--backend 需要参数"
                BACKEND="$2"
                shift 2
                ;;
            --cuda-device)
                [ "$#" -ge 2 ] || die "--cuda-device 需要参数"
                CUDA_DEVICE="$2"
                shift 2
                ;;
            --log-dir)
                [ "$#" -ge 2 ] || die "--log-dir 需要参数"
                LOG_DIR="$2"
                shift 2
                ;;
            -d|--detach)
                DETACH=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                usage
                die "未知选项 $1"
                ;;
        esac
    done

    [ -n "$PCD_FILE" ] || { usage; exit 2; }

    local lidar_config_abs=""
    if [ -n "$CONFIG_FILE" ]; then
        [ -f "$CONFIG_FILE" ] || die "lidar 配置不存在: $CONFIG_FILE"
        lidar_config_abs="$(realpath "$CONFIG_FILE")"
    fi

    require_docker
    require_image
    common_container_args
    log_mount_args

    lidar_prepare_args "$(realpath "$PCD_FILE")" "$ODOM_TOPIC" "$LOCAL_TOPIC" \
        "$GLOBAL_TOPIC" "$USE_XVFB" 1 1 "$lidar_config_abs" "$BACKEND" "$CUDA_DEVICE"

    local -a gpu_flags=()
    local allow_retry=0
    if [ "$LIDAR_NEEDS_GPU" -eq 1 ]; then
        local probe_status=0
        gpu_probe_image "$LIDAR_CUDA_DEVICE" || probe_status=$?
        if [ "$probe_status" -eq 0 ]; then
            gpu_flags=(--gpus all)
            if [ "$LIDAR_BACKEND" = "auto" ]; then
                allow_retry=1
            fi
        elif [ "$LIDAR_BACKEND" = "cuda" ]; then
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

    local -a base_args=(
        "${COMMON_ARGS[@]}"
        "${LOG_ARGS[@]}"
        "${LIDAR_ARGS[@]}"
        --name "$NAME"
        --entrypoint /opt/robokit/docker/entrypoint.sh
        "$IMAGE" lidar /data/scene.pcd
    )
    local -a args=("${gpu_flags[@]}" "${base_args[@]}")
    FALLBACK_DOCKER_ARGS=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void "${base_args[@]}")
    [ -n "$LOG_DIR" ] && DOCKER_TEE_LOG="$LOG_DIR/lidar_render.log"

    if [ "$DETACH" -eq 1 ]; then
        if [ "$allow_retry" -eq 1 ]; then
            FALLBACK_DOCKER_ARGS=(-d "${FALLBACK_DOCKER_ARGS[@]}")
        fi
        run_docker_with_fallback "$allow_retry" -d "${args[@]}"
        robokit_hold_reservations "$NAME"
        info "Legacy LiDAR 容器已启动: $NAME"
        echo "查看日志: docker logs -f $NAME"
        echo "停止: docker rm -f $NAME"
    else
        run_docker_with_fallback "$allow_retry" --rm "${args[@]}"
    fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi

#!/bin/bash
# RoboKit launcher: reads one YAML config, asks each runtime launcher for its
# docker arguments, and starts ONE robokit:latest container.
#
# Usage:
#   bash scripts/run.sh --config FILE [--overlay FILE]... [--resolved-out DIR]
#
# 配置字段见 configs/base.yaml。相对路径按配置文件所在目录解析。
# tools 缺省为 [gsplat, lidar]；容器名取自 name（默认 robokit）。
#
# 环境变量:
#   IMAGE          镜像名，默认 robokit:latest
#   ROS_MASTER_URI 设置时透传给容器

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-robokit:latest}"

source "$ROOT/scripts/runtime/run_common.sh"
source "$ROOT/scripts/runtime/run_gsplat.sh"
source "$ROOT/scripts/runtime/run_lidar.sh"
source "$ROOT/scripts/runtime/run_sensorsim.sh"

usage() {
    cat >&2 <<'EOF'
用法: bash scripts/run.sh --config FILE [--overlay FILE]... [--resolved-out DIR]

  --config FILE      完整配置，或 extends: base.yaml 的覆盖文件
  --overlay FILE     额外叠加配置，可重复；按出现顺序合并
  --resolved-out DIR 写入合并后的 run_config.resolved.json 与 sources.json

配置字段:
  name               容器名，默认 robokit
  detach             是否后台运行，默认 false
  tools              要启动的工具：[gsplat, lidar, sensorsim]，默认 [gsplat, lidar]
  log_dir            宿主日志目录（可选）
  gsplat.ply         PLY 场景（启用 gsplat 时必填）
  gsplat.params      Gsplat 渲染参数（内嵌；也可用 gsplat.config 指向宿主文件）
  gsplat.odom_topic  odom 话题（可选）
  lidar.pcd          PCD 或点云 PLY（启用 lidar 时必填）
  lidar.params       legacy lidar 参数（可选，默认复用 sensorsim.params）
  lidar.*            odom_topic / local_topic / global_topic / use_xvfb
  sensorsim.pcd      PCD 或点云 PLY（启用 sensorsim 时必填）
  sensorsim.params   传感器参数（启用 sensorsim 时必填，或用 sensorsim.config）
  sensorsim.use_xvfb 没有 DISPLAY 时用 xvfb-run

相对路径按配置文件所在目录解析。示例见 configs/base.yaml。
EOF
}

main() {
    local config_file=""
    local -a config_reader_args=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --config)
                [ "$#" -ge 2 ] || { echo "错误: --config 需要参数" >&2; exit 2; }
                config_file="$2"
                shift 2
                ;;
            --overlay)
                [ "$#" -ge 2 ] || { echo "错误: --overlay 需要参数" >&2; exit 2; }
                config_reader_args+=(--overlay "$2")
                shift 2
                ;;
            --resolved-out)
                [ "$#" -ge 2 ] || { echo "错误: --resolved-out 需要参数" >&2; exit 2; }
                config_reader_args+=(--resolved-out "$2")
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "错误: 未知参数 $1（只接受 --config/--overlay/--resolved-out）" >&2
                usage
                exit 2
                ;;
        esac
    done

    [ -n "$config_file" ] || { usage; exit 2; }
    [ -f "$config_file" ] || { echo "错误: 配置文件不存在: $config_file" >&2; exit 2; }

    local config_out
    if ! config_out="$(python3 "$ROOT/scripts/lib/read_config.py" \
            "$config_file" "${config_reader_args[@]}")"; then
        exit 2
    fi
    eval "$config_out"

    NAME="$CFG_NAME"
    local detach="$CFG_DETACH"
    LOG_DIR="$CFG_LOG_DIR"

    local run_gs=0 run_lidar=0 run_sensorsim=0 tool
    for tool in "${CFG_TOOLS[@]}"; do
        case "$tool" in
            gsplat) run_gs=1 ;;
            lidar) run_lidar=1 ;;
            sensorsim) run_sensorsim=1 ;;
        esac
    done

    local ply_file="" pcd_file="" sensor_pcd="" sensor_config=""
    if [ "$run_gs" -eq 1 ]; then
        ply_file="$CFG_GS_PLY"
        [ -f "$ply_file" ] || die "PLY 文件不存在: $ply_file"
    fi
    if [ "$run_lidar" -eq 1 ]; then
        pcd_file="$CFG_LIDAR_PCD"
        [ -f "$pcd_file" ] || die "PCD 文件不存在: $pcd_file"
    fi
    if [ "$run_sensorsim" -eq 1 ]; then
        sensor_pcd="$CFG_SENSORSIM_PCD"
        sensor_config="$CFG_SENSORSIM_CONFIG"
        [ -f "$sensor_pcd" ] || die "SensorSim PCD 不存在: $sensor_pcd"
        [ -f "$sensor_config" ] || die "传感器配置不存在: $sensor_config"
        if [ "$run_lidar" -eq 1 ]; then
            [ "$(realpath "$pcd_file")" = "$(realpath "$sensor_pcd")" ] \
                || die "同时启用 lidar 与 sensorsim 时要求 lidar.pcd 与 sensorsim.pcd 相同"
        fi
    fi

    local odom_topic="${CFG_GS_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"
    local lidar_odom="${CFG_LIDAR_ODOM_TOPIC:-/super/sim/lidar_slam/odom}"
    local lidar_local="${CFG_LIDAR_LOCAL_TOPIC:-/super/sim/cloud_registered}"
    local lidar_global="${CFG_LIDAR_GLOBAL_TOPIC:-/super/sim/global_pc}"

    command -v docker >/dev/null 2>&1 || die "没有可用的 docker"
    docker info >/dev/null 2>&1 || die "docker daemon 不可用"
    docker image inspect "$IMAGE" >/dev/null 2>&1 || {
        echo "错误: 镜像不存在: $IMAGE" >&2
        echo "先运行: bash $ROOT/scripts/build.sh" >&2
        exit 1
    }

    # 所有校验与端口预留都在启动进程之前完成。
    GS_ARGS=()
    LIDAR_ARGS=()
    SENSORSIM_ARGS=()
    if [ "$run_gs" -eq 1 ]; then
        gsplat_prepare_args "$(realpath "$ply_file")" "$odom_topic" 0 "$CFG_GS_CONFIG"
    fi
    if [ "$run_lidar" -eq 1 ]; then
        local use_xvfb="$CFG_LIDAR_USE_XVFB"
        if [ -z "${DISPLAY:-}" ]; then
            use_xvfb=1
        fi
        local mount_lidar_pcd=1
        [ "$run_sensorsim" -eq 1 ] && mount_lidar_pcd=0
        lidar_prepare_args "$(realpath "$pcd_file")" "$lidar_odom" "$lidar_local" \
            "$lidar_global" "$use_xvfb" 0 "$mount_lidar_pcd" "$CFG_LIDAR_CONFIG" \
            "${CFG_LIDAR_BACKEND:-}" "${CFG_LIDAR_CUDA_DEVICE:-}"
    fi
    if [ "$run_sensorsim" -eq 1 ]; then
        local sensor_xvfb="$CFG_SENSORSIM_USE_XVFB"
        if [ -z "${DISPLAY:-}" ]; then
            sensor_xvfb=1
        fi
        sensorsim_prepare_args "$(realpath "$sensor_pcd")" \
            "$(realpath "$sensor_config")" "$lidar_odom" "$lidar_local" \
            "$lidar_global" "/sensor_sim/depth/image_raw" \
            "/sensor_sim/depth/camera_info" "$sensor_xvfb" 0 \
            "${CFG_SENSORSIM_BACKEND:-}" "${CFG_SENSORSIM_CUDA_DEVICE:-}"
        if [ "$run_lidar" -eq 1 ]; then
            SENSORSIM_ARGS+=(-e "SENSORSIM_WITH_LEGACY_LIDAR=1")
        fi
        if [ "$run_gs" -eq 1 ]; then
            SENSORSIM_ARGS+=(-e "SENSORSIM_PLY_FILE=/data/scene.ply")
        fi
    fi

    common_container_args
    log_mount_args
    local extra_mount extra_env_value
    for extra_mount in "${CFG_EXTRA_MOUNTS[@]}"; do
        COMMON_ARGS+=(-v "$extra_mount")
    done
    for extra_env_value in "${CFG_EXTRA_ENV[@]}"; do
        COMMON_ARGS+=(-e "$extra_env_value")
    done

    # GPU exposure: an explicit container.gpus wins; otherwise gsplat always
    # needs a GPU and never downgrades the whole container, while
    # SensorSim/legacy auto may fall back to a CPU container when the probe
    # fails; strict cuda fails.
    local -a gpu_flags=()
    local allow_retry=0
    local sensor_needs_gpu=0
    local strict_cuda=0
    if [ -n "${ROBOKIT_GPUS:-}" ] && [ "$ROBOKIT_GPUS" != "auto" ]; then
        gpu_flags=(--gpus "$ROBOKIT_GPUS")
    else
        if [ "$run_sensorsim" -eq 1 ] && [ "${SENSOR_NEEDS_GPU:-0}" -eq 1 ]; then
            sensor_needs_gpu=1
            [ "${SENSOR_BACKEND:-auto}" = "cuda" ] && strict_cuda=1
        fi
        if [ "$run_lidar" -eq 1 ] && [ "${LIDAR_NEEDS_GPU:-0}" -eq 1 ]; then
            sensor_needs_gpu=1
            [ "${LIDAR_BACKEND:-auto}" = "cuda" ] && strict_cuda=1
        fi
        if [ "$run_gs" -eq 1 ]; then
            gpu_flags=(--gpus all)
        elif [ "$sensor_needs_gpu" -eq 1 ]; then
            local probe_device=0
            if [ "$run_sensorsim" -eq 1 ]; then
                probe_device="${SENSOR_CUDA_DEVICE:-0}"
            else
                probe_device="${LIDAR_CUDA_DEVICE:-0}"
            fi
            local probe_status=0
            gpu_probe_image "$probe_device" || probe_status=$?
            if [ "$probe_status" -eq 0 ]; then
                gpu_flags=(--gpus all)
                [ "$strict_cuda" -eq 0 ] && allow_retry=1
            elif [ "$strict_cuda" -eq 1 ]; then
                die "CUDA 后端不可用（probe 退出码 $probe_status）"
            else
                info "[backend] 无可用 GPU；auto 以无 GPU 容器启动"
                gpu_flags=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void)
            fi
        else
            gpu_flags=(--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void)
        fi
    fi
    local -a args=(--rm "${COMMON_ARGS[@]}" "${LOG_ARGS[@]}" "${gpu_flags[@]}")
    args+=("${GS_ARGS[@]}" "${LIDAR_ARGS[@]}" \
           "${SENSORSIM_ARGS[@]}" --name "$NAME" "$IMAGE")
    if [ "$run_sensorsim" -eq 1 ]; then
        args+=(sensorsim /data/scene.pcd \
               "/data/sensor-config/$(basename "$sensor_config")")
    elif [ "$run_gs" -eq 1 ] && [ "$run_lidar" -eq 1 ]; then
        args+=(both /data/scene.ply /data/scene.pcd)
    elif [ "$run_gs" -eq 1 ]; then
        args+=(gsplat /data/scene.ply)
        args+=("${CFG_GS_EXTRA_ARGS[@]}")
    elif [ "$run_lidar" -eq 1 ]; then
        args+=(lidar /data/scene.pcd)
    fi

    FALLBACK_DOCKER_ARGS=(--rm "${COMMON_ARGS[@]}" "${LOG_ARGS[@]}"
        --runtime=runc -e NVIDIA_VISIBLE_DEVICES=void
        "${GS_ARGS[@]}" "${LIDAR_ARGS[@]}"
        "${SENSORSIM_ARGS[@]}" --name "$NAME" "$IMAGE")
    if [ "$detach" -eq 1 ]; then
        if [ "$allow_retry" -eq 1 ]; then
            FALLBACK_DOCKER_ARGS=(-d "${FALLBACK_DOCKER_ARGS[@]}")
        fi
        run_docker_with_fallback "$allow_retry" -d "${args[@]}"
        robokit_hold_reservations "$NAME"
        echo "RoboKit 容器: $NAME"
        echo "查看日志: docker logs -f $NAME"
        echo "停止: docker stop $NAME"
        exit 0
    fi

    cleanup() {
        local status=$?
        trap - EXIT TERM INT
        wait 2>/dev/null || true
        exit "$status"
    }
    trap cleanup EXIT TERM INT

    run_docker_with_fallback "$allow_retry" "${args[@]}"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi

#!/bin/bash
# GsplatRender launcher and arg builder.
#
# Usage (standalone):
#   bash scripts/runtime/run_gsplat.sh --ply scene.ply [options]
#
# run.sh sources this file and calls gsplat_prepare_args() instead of main.
#
# Options:
#   --name NAME       容器名，默认 robokit-gsplat
#   --ply FILE        PLY 场景（必填）
#   --odom-topic T    GsplatRender 订阅的 odom 话题，默认 /super/sim/lidar_slam/odom
#   --config FILE     渲染参数 YAML（缺省从 configs/base.yaml 的 gsplat.params 生成）
#   --log-dir DIR     宿主日志目录；设置后写 gsplat_renderer.log
#   -d, --detach      后台运行；默认前台运行且退出后删除容器
#   -- ARGS...        其余参数原样传给 gsplat_render_tcp.py
#
# Env: IMAGE（默认 robokit:latest）、DISPLAY、ROS_MASTER_URI

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/run_common.sh"

NAME="robokit-gsplat"
PLY_FILE=""
ODOM_TOPIC="/super/sim/lidar_slam/odom"
CONFIG_FILE=""
LOG_DIR=""
DETACH=0
RENDERER_ARGS=()

usage() {
    cat >&2 <<'EOF'
用法: bash scripts/runtime/run_gsplat.sh --ply FILE [选项]

选项:
  --name NAME       容器名，默认 robokit-gsplat
  --ply FILE        PLY 场景（必填）
  --odom-topic T    odom 话题，默认 /super/sim/lidar_slam/odom
  --config FILE     渲染参数 YAML（缺省从 configs/base.yaml 生成）
  --log-dir DIR     宿主日志目录；设置后写 gsplat_renderer.log
  -d, --detach      后台运行
  -- ARGS...        其余参数原样传给 gsplat_render_tcp.py
EOF
}

# Fills the global GS_ARGS with the docker arguments this tool needs.
# mount_code=1 adds the host code/config/entrypoint bind mounts used by the
# standalone debug entry; run.sh passes 0 and uses the image contents.
gsplat_prepare_args() {
    local ply_abs="$1"
    local odom_topic="$2"
    local mount_code="$3"
    local config_abs="${4:-}"

    [ -f "$ply_abs" ] || die "PLY 文件不存在: $ply_abs"

    if [ -z "$config_abs" ] && [ -f "$ROBOKIT_ROOT/configs/base.yaml" ]; then
        python3 "$ROBOKIT_ROOT/scripts/lib/render_default_configs.py" \
            "$ROBOKIT_ROOT/configs/base.yaml" \
            "$ROBOKIT_ROOT/logs/configs" --tool gsplat >/dev/null \
            || die "无法从 configs/base.yaml 生成 gsplat 配置"
        config_abs="$ROBOKIT_ROOT/logs/configs/gsplat.yaml"
    fi
    if [ -n "$config_abs" ]; then
        [ -f "$config_abs" ] || die "Gsplat 配置不存在: $config_abs"
    fi

    # 端口是 renderer ↔ bridge 的内部通道；默认端口被占用时自动顺延。
    if [ -z "${GSPLAT_POSE_PORT:-}" ] || [ -z "${GSPLAT_FRAME_PORT:-}" ]; then
        robokit_reserve_auto 19080 2 || die "19080 附近没有可用的 renderer 端口"
        GSPLAT_POSE_PORT="${ROBOKIT_PORTS[0]}"
        GSPLAT_FRAME_PORT="${ROBOKIT_PORTS[1]}"
        export GSPLAT_POSE_PORT GSPLAT_FRAME_PORT
        info "[ports] gsplat pose=$GSPLAT_POSE_PORT frame=$GSPLAT_FRAME_PORT"
    fi

    GS_ARGS=(
        -e "GSPLAT_POSE_PORT=$GSPLAT_POSE_PORT"
        -e "GSPLAT_FRAME_PORT=$GSPLAT_FRAME_PORT"
        -e "GSPLAT_ODOM_TOPIC=$odom_topic"
        -v "$ply_abs:/data/scene.ply:ro"
    )
    if [ -n "${GSPLAT_HOST:-}" ]; then
        GS_ARGS+=(-e "GSPLAT_HOST=$GSPLAT_HOST")
    fi
    if [ -n "$config_abs" ]; then
        GS_ARGS+=(
            -v "$config_abs:/opt/gsplat-render/config/params.yaml:ro"
        )
    fi
    if [ "$mount_code" -eq 1 ]; then
        GS_ARGS+=(
            -v "$ROBOKIT_ROOT/tools/GsplatRender:/opt/gsplat-render/runtime:ro"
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
            --ply)
                [ "$#" -ge 2 ] || die "--ply 需要参数"
                PLY_FILE="$2"
                shift 2
                ;;
            --odom-topic)
                [ "$#" -ge 2 ] || die "--odom-topic 需要参数"
                ODOM_TOPIC="$2"
                shift 2
                ;;
            --config)
                [ "$#" -ge 2 ] || die "--config 需要参数"
                CONFIG_FILE="$2"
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
            --)
                shift
                RENDERER_ARGS=("$@")
                break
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

    [ -n "$PLY_FILE" ] || { usage; exit 2; }

    local config_abs=""
    if [ -n "$CONFIG_FILE" ]; then
        [ -f "$CONFIG_FILE" ] || die "Gsplat 配置不存在: $CONFIG_FILE"
        config_abs="$(realpath "$CONFIG_FILE")"
    fi

    require_docker
    require_image
    common_container_args
    log_mount_args

    gsplat_prepare_args "$(realpath "$PLY_FILE")" "$ODOM_TOPIC" 1 "$config_abs"

    local -a args=(
        --gpus all
        "${COMMON_ARGS[@]}"
        "${LOG_ARGS[@]}"
        "${GS_ARGS[@]}"
        --name "$NAME"
        --entrypoint /opt/robokit/docker/entrypoint.sh
        "$IMAGE" gsplat /data/scene.ply
    )
    if [ "${#RENDERER_ARGS[@]}" -gt 0 ]; then
        args+=("${RENDERER_ARGS[@]}")
    fi

    if [ "$DETACH" -eq 1 ]; then
        docker run -d "${args[@]}"
        robokit_hold_reservations "$NAME"
        info "GsplatRender 容器已启动: $NAME"
        echo "查看日志: docker logs -f $NAME"
        echo "停止: docker rm -f $NAME"
    elif [ -n "$LOG_DIR" ]; then
        docker run --rm "${args[@]}" 2>&1 | tee -a "$LOG_DIR/gsplat_renderer.log"
    else
        docker run --rm "${args[@]}"
    fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi

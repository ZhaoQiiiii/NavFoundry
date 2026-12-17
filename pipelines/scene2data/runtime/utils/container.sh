#!/bin/bash
# container.sh — ZeroFoundry 容器生命周期：create / enter / stop。
# create 直接删除同名容器后重建，会终止容器内所有进程。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

IMAGE_NAME="$CONTAINER_IMAGE"
REPO_MOUNT_TARGET="/workspace/ZeroFoundry"
REAL_USER="${SUDO_USER:-$USER}"
REAL_HOME="$(getent passwd "$REAL_USER" | cut -d: -f6)"
REAL_UID="$(id -u "$REAL_USER")"
REAL_GID="$(id -g "$REAL_USER")"

usage() {
    cat >&2 <<'EOF'
用法:
  container.sh create [选项]
  container.sh enter  [选项]
  container.sh stop   [选项]

create 选项（会删除同名容器后重建，终止容器内所有进程）:
  --image IMAGE              镜像名（默认 config 的 container.image）
  --container NAME           容器名（默认 zero-foundry）
  --datasets-dir DIR         数据集目录（默认配置的 DATASETS_DIR）
  --visualization-mode MODE  local / off（默认配置）
  --cpus N                   限制 CPU 核数（可选）
  --memory MB                限制内存（MB，可选）

enter 选项:
  --container NAME           容器名
  --login                    docker exec 使用 bash -l（默认）
  --no-login                 使用 bash

stop 选项:
  --container NAME           容器名
  注: stop 不检查采集状态，等价于 docker rm -f

create-scene 选项（批量采集的一个场景）:
  --container NAME           容器名（必填）
  --work-dir DIR             场景工作目录（挂载为 /workspace/scene）
  --plans-dir DIR            批次计划目录（只读挂载为 /workspace/plans）
  --batch-id ID              批次 ID（写入容器标签）
  --scene-key KEY            场景键（写入容器标签）
  --gpu UUID|all             显式 GPU 设备，默认 all
  --image IMAGE              镜像名（默认 config 的 container.image）
  --datasets-dir DIR         数据集目录（只读挂载，默认配置的 DATASETS_DIR）
  --cpus N                   限制 CPU 核数（可选）
  --memory MB                限制内存（MB，可选）
EOF
}

die() {
    echo "container.sh: $*" >&2
    exit 1
}

create_command() {
    local container="$CONTAINER_NAME"
    local image="$IMAGE_NAME"
    local datasets_dir="$DATASETS_DIR"
    local vis_mode="$VISUALIZATION_MODE"
    local cpus=""
    local memory_mb=""

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --image)
                image="${2:?missing value for $1}"
                shift 2
                ;;
            --container)
                container="${2:?missing value for $1}"
                shift 2
                ;;
            --datasets-dir)
                datasets_dir="${2:?missing value for $1}"
                shift 2
                ;;
            --visualization-mode)
                vis_mode="${2:?missing value for $1}"
                shift 2
                ;;
            --cpus)
                cpus="${2:?missing value for $1}"
                shift 2
                ;;
            --memory)
                memory_mb="${2:?missing value for $1}"
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unknown option: $1"
                ;;
        esac
    done

    case "$vis_mode" in
        local|off) ;;
        *) die "--visualization-mode must be local or off: $vis_mode" ;;
    esac
    [ -n "$REAL_HOME" ] || die "cannot resolve home directory for $REAL_USER"

    docker image inspect "$image" >/dev/null 2>&1 || die "image '$image' not found; build it first"

    local datasets_mount=0
    if [ -n "$datasets_dir" ] && [ -d "$datasets_dir" ]; then
        datasets_mount=1
    elif [ -n "$datasets_dir" ]; then
        echo "  -> 警告: 数据集目录不存在: $datasets_dir"
    fi

    if [ -n "$(docker ps -aq -f "name=^/${container}$")" ]; then
        echo "[Container] removing existing '$container' ..."
        docker rm -f "$container" >/dev/null
    fi

    echo "[Container] creating '$container' from $image ..."

    local -a display_args=(-e "VISUALIZATION_MODE=$vis_mode")
    case "$vis_mode" in
        local)
            if command -v xhost >/dev/null 2>&1; then
                xhost +local: >/dev/null || die "无法访问本地 X11，请检查 DISPLAY 或使用 --visualization-mode off"
            else
                echo "  -> 警告: 未找到 xhost，GUI 程序可能无法显示"
            fi
            display_args+=(-e "DISPLAY=${DISPLAY:-:0}" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
            ;;
        off)
            display_args+=(-e DISPLAY=)
            ;;
    esac

    local -a datasets_args=()
    if [ "$datasets_mount" -eq 1 ]; then
        datasets_args=(-v "${datasets_dir}:${datasets_dir}:rw")
    fi
    local -a data_args=()
    case "$DATA_OUTPUT_DIR" in
        "$COLLECTION_ROOT"|"$COLLECTION_ROOT"/*) ;;
        *)
            mkdir -p "$DATA_OUTPUT_DIR"
            data_args=(-v "${DATA_OUTPUT_DIR}:${DATA_OUTPUT_DIR}:rw")
            ;;
    esac
    local models_dir="${FLOWPILOT_MODELS_DIR:-$REAL_HOME/model/flowpilot}"
    local -a models_args=()
    if [ -d "$models_dir" ]; then
        models_args=(-v "${models_dir}:/models:ro")
    fi
    local -a limit_args=()
    if [ -n "$cpus" ]; then
        limit_args+=(--cpus "$cpus")
    fi
    if [ -n "$memory_mb" ]; then
        limit_args+=(--memory "${memory_mb}m")
    fi
    docker network inspect "$RENDERER_NETWORK" >/dev/null 2>&1 \
        || docker network create "$RENDERER_NETWORK" >/dev/null
    local -a network_args=(--network "$RENDERER_NETWORK")

    docker run -it -d \
        --gpus all \
        --name "$container" \
        "${network_args[@]}" \
        --ipc=host \
        --user "${REAL_UID}:${REAL_GID}" \
        -e "HOME=/home/${REAL_USER}" \
        -e "USER=${REAL_USER}" \
        -e "NVIDIA_DRIVER_CAPABILITIES=all" \
        "${display_args[@]}" \
        -e "QT_X11_NO_MITSHM=1" \
        -e "NO_AT_BRIDGE=1" \
        -e "MPLBACKEND=Agg" \
        -e "DATA_OUTPUT_DIR=${DATA_OUTPUT_DIR}" \
        -v /etc/localtime:/etc/localtime:ro \
        -v /etc/passwd:/etc/passwd:ro \
        -v /etc/group:/etc/group:ro \
        -v "${REAL_HOME}/.ssh:/home/${REAL_USER}/.ssh:rw" \
        -v "${REPO_ROOT}:${REPO_MOUNT_TARGET}:rw" \
        -v "${COLLECTION_ROOT}:${COLLECTION_ROOT}:rw" \
        "${datasets_args[@]}" \
        "${data_args[@]}" \
        "${models_args[@]}" \
        "${limit_args[@]}" \
        "$image" /bin/bash

    [ "$(docker inspect -f '{{.State.Running}}' "$container")" = "true" ] || die "container '$container' did not start"

    docker exec -u 0 "$container" bash -c "
    USER_NAME='${REAL_USER}'
    USER_UID=${REAL_UID}
    USER_GID=${REAL_GID}
    USER_HOME=/home/\${USER_NAME}
    mkdir -p \${USER_HOME}/.config
    chown -R \${USER_UID}:\${USER_GID} \${USER_HOME}
    chmod 755 /root

    if [ ! -f \${USER_HOME}/.bashrc ]; then
        cp /root/.bashrc \${USER_HOME}/.bashrc
    fi

    if ! grep -q 'setup.bash' \${USER_HOME}/.bashrc 2>/dev/null; then
        echo 'source /opt/ros/noetic/setup.bash' >> \${USER_HOME}/.bashrc
    fi

    chown -R \${USER_UID}:\${USER_GID} \${USER_HOME}
"

    echo "[Container] '$container' is running."
}

enter_command() {
    local container="$CONTAINER_NAME"
    local login=1

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --container)
                container="${2:?missing value for $1}"
                shift 2
                ;;
            --login)
                login=1
                shift
                ;;
            --no-login)
                login=0
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unknown option: $1"
                ;;
        esac
    done

    [ -n "$(docker ps -q -f "name=^/${container}$")" ] || \
        die "container '$container' is not running; run 'container.sh create' first"

    if [ "$login" -eq 1 ]; then
        docker exec -it "$container" bash -l
    else
        docker exec -it "$container" bash
    fi
}

stop_command() {
    local container="$CONTAINER_NAME"

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --container)
                container="${2:?missing value for $1}"
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unknown option: $1"
                ;;
        esac
    done

    if [ -z "$(docker ps -aq -f "name=^/${container}$")" ]; then
        echo "[Container] '$container' is not present."
        return 0
    fi

    docker rm -f "$container" >/dev/null
    echo "[Container] '$container' removed."
}

create_scene_command() {
    local container=""
    local image="$IMAGE_NAME"
    local work_dir=""
    local plans_dir=""
    local batch_id=""
    local scene_key=""
    local gpu="all"
    local datasets_dir="$DATASETS_DIR"
    local cpus=""
    local memory_mb=""

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --container) container="${2:?missing value for $1}"; shift 2 ;;
            --image) image="${2:?missing value for $1}"; shift 2 ;;
            --work-dir) work_dir="${2:?missing value for $1}"; shift 2 ;;
            --plans-dir) plans_dir="${2:?missing value for $1}"; shift 2 ;;
            --batch-id) batch_id="${2:?missing value for $1}"; shift 2 ;;
            --scene-key) scene_key="${2:?missing value for $1}"; shift 2 ;;
            --gpu) gpu="${2:?missing value for $1}"; shift 2 ;;
            --datasets-dir) datasets_dir="${2:?missing value for $1}"; shift 2 ;;
            --cpus) cpus="${2:?missing value for $1}"; shift 2 ;;
            --memory) memory_mb="${2:?missing value for $1}"; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown option: $1" ;;
        esac
    done

    [ -n "$container" ] || die "create-scene requires --container"
    [ -n "$work_dir" ] && [ -d "$work_dir" ] || die "create-scene requires an existing --work-dir"
    [ -n "$plans_dir" ] && [ -d "$plans_dir" ] || die "create-scene requires an existing --plans-dir"
    [ -n "$batch_id" ] || die "create-scene requires --batch-id"
    [ -n "$scene_key" ] || die "create-scene requires --scene-key"
    work_dir="$(realpath "$work_dir")"
    plans_dir="$(realpath "$plans_dir")"
    [ -n "$REAL_HOME" ] || die "cannot resolve home directory for $REAL_USER"
    docker image inspect "$image" >/dev/null 2>&1 || die "image '$image' not found; build it first"
    if [ -n "$(docker ps -aq -f "name=^/${container}$")" ]; then
        local existing_batch existing_scene
        existing_batch="$(docker inspect -f '{{index .Config.Labels "zero-foundry.batch_id"}}' "$container" 2>/dev/null || true)"
        existing_scene="$(docker inspect -f '{{index .Config.Labels "zero-foundry.scene_key"}}' "$container" 2>/dev/null || true)"
        if [ "$existing_batch" = "$batch_id" ] && [ "$existing_scene" = "$scene_key" ]; then
            docker rm -f "$container" >/dev/null
        else
            die "container '$container' already exists and does not belong to batch=$batch_id scene=$scene_key"
        fi
    fi

    local -a datasets_args=()
    if [ -n "$datasets_dir" ] && [ -d "$datasets_dir" ]; then
        datasets_args=(-v "${datasets_dir}:${datasets_dir}:ro")
    elif [ -n "$datasets_dir" ]; then
        echo "  -> 警告: 数据集目录不存在: $datasets_dir"
    fi
    local models_dir="${FLOWPILOT_MODELS_DIR:-$REAL_HOME/model/flowpilot}"
    local -a models_args=()
    if [ -d "$models_dir" ]; then
        models_args=(-v "${models_dir}:/models:ro")
    fi
    local -a limit_args=()
    [ -n "$cpus" ] && limit_args+=(--cpus "$cpus")
    [ -n "$memory_mb" ] && limit_args+=(--memory "${memory_mb}m")

    local gpu_args=("--gpus" "all")
    [ "$gpu" != "all" ] && gpu_args=("--gpus" "device=${gpu}")
    docker network inspect "$RENDERER_NETWORK" >/dev/null 2>&1 \
        || docker network create "$RENDERER_NETWORK" >/dev/null
    local -a network_args=(--network "$RENDERER_NETWORK")

    docker run -d \
        --name "$container" \
        "${network_args[@]}" \
        "${gpu_args[@]}" \
        --user "${REAL_UID}:${REAL_GID}" \
        --label "zero-foundry.batch_id=${batch_id}" \
        --label "zero-foundry.scene_key=${scene_key}" \
        --label "zero-foundry.role=collection-scene" \
        -e "HOME=/workspace/scene/home" \
        -e "USER=${REAL_USER}" \
        -e "NVIDIA_DRIVER_CAPABILITIES=all" \
        -e "PYTHONDONTWRITEBYTECODE=1" \
        -e "VISUALIZATION_MODE=off" \
        -e "DISPLAY=" \
        -e "QT_X11_NO_MITSHM=1" \
        -e "MPLBACKEND=Agg" \
        -e "PYTHONUNBUFFERED=1" \
        -v /etc/localtime:/etc/localtime:ro \
        -v /etc/passwd:/etc/passwd:ro \
        -v /etc/group:/etc/group:ro \
        -v "${REPO_ROOT}:/workspace/ZeroFoundry:ro" \
        -v "${work_dir}:/workspace/scene:rw" \
        -v "${plans_dir}:/workspace/plans:ro" \
        "${datasets_args[@]}" \
        "${models_args[@]}" \
        "${limit_args[@]}" \
        "$image" bash /workspace/ZeroFoundry/pipelines/scene2data/runtime/utils/batch_scene_entry.sh >/dev/null

    # docker run -d 成功即视为已创建；入口脚本可能立即退出（如输入缺失），
    # 由 run_scene 读取真实退出码，不能把“已退出”误判为“未启动”。
    [ -n "$(docker ps -aq -f "name=^/${container}$")" ] || die "container '$container' was not created"
    echo "[Container] scene container '$container' created."
}

case "${1:-}" in
    create)
        shift
        create_command "$@"
        ;;
    create-scene)
        shift
        create_scene_command "$@"
        ;;
    enter)
        shift
        enter_command "$@"
        ;;
    stop)
        shift
        stop_command "$@"
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage
        exit 2
        ;;
esac

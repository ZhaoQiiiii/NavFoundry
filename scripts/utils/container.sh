#!/bin/bash
# container.sh — ZeroFoundry 容器生命周期：create / enter / stop。
# create 默认复用同名容器；--recreate 才删除重建（删除前检查是否有采集在运行，
# --force 会在采集仍运行时先停止采集再重建）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(realpath "$SCRIPT_DIR/../..")"
source "$SCRIPT_DIR/../config.sh"

IMAGE_NAME="zero-foundry:latest"
CONTAINER_NAME="${CONTAINER_NAME:-zero-foundry-${SUDO_USER:-$USER}}"
MOUNT_TARGET="/workspace/ZeroFoundry"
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

create 选项:
  --recreate                 删除同名容器后重建（默认复用）
  --force                    与 --recreate 连用：采集仍在运行时先停止采集，再重建
  --image IMAGE              镜像名（默认 zero-foundry:latest）
  --container NAME           容器名（默认 zero-foundry-<user>）
  --datasets-dir DIR         数据集目录（默认 config.sh 的 DATASETS_DIR）
  --visualization-mode MODE  local / off（默认 config.sh）
  --cpus N                   限制 CPU 核数（可选）
  --memory MB                限制内存（MB，可选）

enter 选项:
  --container NAME           容器名
  --login                    docker exec 使用 bash -l（默认）
  --no-login                 使用 bash

stop 选项:
  --container NAME           容器名
  注: stop 不检查采集状态，等价于 docker rm -f

create-attempt 选项（批量采集的一次场景尝试）:
  --container NAME           容器名（必填）
  --attempt-dir DIR          尝试工作目录（挂载为 /workspace/attempt）
  --plans-dir DIR            批次计划目录（只读挂载为 /workspace/plans）
  --batch-id ID              批次 ID（写入容器标签）
  --attempt-id ID            尝试 ID（写入容器标签）
  --scene-key KEY            场景键（写入容器标签）
  --gpu UUID|all             显式 GPU 设备，默认 all
  --image IMAGE              镜像名（默认 zero-foundry:latest）
  --datasets-dir DIR         数据集目录（只读挂载，默认 config.sh 的 DATASETS_DIR）
  --cpus N                   限制 CPU 核数（可选）
  --memory MB                限制内存（MB，可选）
EOF
}

die() {
    echo "container.sh: $*" >&2
    exit 1
}

# 采集守卫：输出 RUNNING / STALE / IDLE / UNKNOWN。
# - collect_session is-running 的 pid + /proc 校验（兼容旧版脚本的 exit 2）→ RUNNING；
# - 进程已退出但仍有非 Idle 的 zero-foundry tmux 窗口 → STALE；
# - docker exec 失败、超时或脚本无法执行时输出 UNKNOWN，由调用方拒绝重建。
collection_state() {
    timeout 5 docker exec "$1" bash -lc '
        bash /workspace/ZeroFoundry/scripts/utils/collect_session.sh is-running >/dev/null 2>&1
        rc=$?
        if [ "$rc" -eq 0 ]; then echo RUNNING; exit 0; fi
        if [ "$rc" -ne 1 ] && [ "$rc" -ne 2 ]; then echo UNKNOWN; exit 0; fi
        if command -v tmux >/dev/null 2>&1 && tmux has-session -t zero-foundry 2>/dev/null; then
            if tmux list-windows -t zero-foundry -F "#{window_name}" 2>/dev/null | grep -qvx "Idle"; then
                echo STALE
                exit 0
            fi
        fi
        echo IDLE
    ' 2>/dev/null
}

create_command() {
    local container="$CONTAINER_NAME"
    local image="$IMAGE_NAME"
    local datasets_dir="${DATASETS_DIR:-}"
    local vis_mode="${VISUALIZATION_MODE:-local}"
    local recreate=0
    local force=0
    local cpus=""
    local memory_mb=""

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --recreate)
                recreate=1
                shift
                ;;
            --force)
                force=1
                shift
                ;;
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
    [ "$force" -eq 1 ] && [ "$recreate" -eq 0 ] && die "--force requires --recreate"
    [ -n "$REAL_HOME" ] || die "cannot resolve home directory for $REAL_USER"

    docker image inspect "$image" >/dev/null 2>&1 || die "image '$image' not found; build it first"

    local datasets_mount=0
    if [ -n "$datasets_dir" ] && [ -d "$datasets_dir" ]; then
        datasets_mount=1
    elif [ -n "$datasets_dir" ]; then
        echo "  -> 警告: 数据集目录不存在: $datasets_dir"
    fi

    if [ -n "$(docker ps -aq -f "name=^/${container}$")" ]; then
        if [ "$recreate" -eq 0 ]; then
            local existing_id image_id
            existing_id="$(docker inspect --format '{{.Image}}' "$container")"
            image_id="$(docker image inspect --format '{{.Id}}' "$image")"
            [ "$existing_id" = "$image_id" ] || \
                die "container '$container' uses image $existing_id, expected $image_id; rerun with --recreate"

            local destinations
            destinations="$(docker inspect --format '{{range .Mounts}}{{.Destination}}{{"\n"}}{{end}}' "$container")"
            grep -qx -- "$MOUNT_TARGET" <<< "$destinations" || \
                die "container '$container' does not mount $MOUNT_TARGET; rerun with --recreate"
            if [ "$datasets_mount" -eq 1 ]; then
                grep -qx -- "$datasets_dir" <<< "$destinations" || \
                    die "container '$container' does not mount $datasets_dir; rerun with --recreate"
            fi

            if [ -n "$(docker ps -q -f "name=^/${container}$")" ]; then
                echo "[Container] '$container' is already running."
                return 0
            fi
            echo "[Container] '$container' exists but is stopped; starting ..."
            docker start "$container" >/dev/null
            return 0
        fi

        if [ -n "$(docker ps -q -f "name=^/${container}$")" ]; then
            local verdict="" guard_rc=0
            verdict="$(collection_state "$container")" || guard_rc=$?
            if [ "$guard_rc" -ne 0 ] || [ -z "$verdict" ]; then
                die "cannot verify collection state (docker exec rc=$guard_rc); refusing to recreate"
            fi
            case "$verdict" in
                IDLE)
                    ;;
                STALE)
                    echo "[Container] stale collection windows found; cleaning ..."
                    docker exec "$container" bash /workspace/ZeroFoundry/scripts/utils/collect_session.sh stop \
                        || die "failed to clean stale collection state"
                    verdict="$(collection_state "$container")" || guard_rc=$?
                    [ "$verdict" = "IDLE" ] || \
                        die "stale collection cleanup did not finish (state=$verdict); refusing to recreate"
                    ;;
                RUNNING)
                    if [ "$force" -eq 1 ]; then
                        echo "[Container] collection is running; --force: stopping before recreate ..."
                        docker exec "$container" bash /workspace/ZeroFoundry/scripts/utils/collect_session.sh stop \
                            || die "failed to stop the running collection"
                        local waited=0
                        while [ "$waited" -lt 60 ]; do
                            verdict="$(collection_state "$container")" || guard_rc=$?
                            [ "$verdict" = "IDLE" ] && break
                            sleep 0.5
                            waited=$((waited + 1))
                        done
                        [ "$verdict" = "IDLE" ] || \
                            die "collection did not stop; check collect_session.sh stop"
                    else
                        die "collection is running; stop it before recreating (collect_session.sh stop) or pass --force"
                    fi
                    ;;
                *)
                    die "cannot verify collection state (state=$verdict); refusing to recreate"
                    ;;
            esac
        fi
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
    local -a limit_args=()
    if [ -n "$cpus" ]; then
        limit_args+=(--cpus "$cpus")
    fi
    if [ -n "$memory_mb" ]; then
        limit_args+=(--memory "${memory_mb}m")
    fi

    docker run -it -d \
        --gpus all \
        --name "$container" \
        --net=host \
        --ipc=host \
        --user "${REAL_UID}:${REAL_GID}" \
        -e "HOME=/home/${REAL_USER}" \
        -e "USER=${REAL_USER}" \
        -e "NVIDIA_DRIVER_CAPABILITIES=all" \
        "${display_args[@]}" \
        -e "QT_X11_NO_MITSHM=1" \
        -e "NO_AT_BRIDGE=1" \
        -e "MPLBACKEND=Agg" \
        -v /etc/localtime:/etc/localtime:ro \
        -v /etc/passwd:/etc/passwd:ro \
        -v /etc/group:/etc/group:ro \
        -v "${REAL_HOME}/.ssh:/home/${REAL_USER}/.ssh:rw" \
        -v "${PROJECT_DIR}:${MOUNT_TARGET}:rw" \
        -v "${PROJECT_DIR}:${PROJECT_DIR}:rw" \
        "${datasets_args[@]}" \
        "${limit_args[@]}" \
        "$image" /bin/bash

    [ "$(docker inspect -f '{{.State.Running}}' "$container")" = "true" ] || die "container '$container' did not start"

    echo "  -> 初始化用户环境..."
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

create_attempt_command() {
    local container=""
    local image="$IMAGE_NAME"
    local attempt_dir=""
    local plans_dir=""
    local batch_id=""
    local attempt_id=""
    local scene_key=""
    local gpu="all"
    local datasets_dir="${DATASETS_DIR:-}"
    local cpus=""
    local memory_mb=""

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --container) container="${2:?missing value for $1}"; shift 2 ;;
            --image) image="${2:?missing value for $1}"; shift 2 ;;
            --attempt-dir) attempt_dir="${2:?missing value for $1}"; shift 2 ;;
            --plans-dir) plans_dir="${2:?missing value for $1}"; shift 2 ;;
            --batch-id) batch_id="${2:?missing value for $1}"; shift 2 ;;
            --attempt-id) attempt_id="${2:?missing value for $1}"; shift 2 ;;
            --scene-key) scene_key="${2:?missing value for $1}"; shift 2 ;;
            --gpu) gpu="${2:?missing value for $1}"; shift 2 ;;
            --datasets-dir) datasets_dir="${2:?missing value for $1}"; shift 2 ;;
            --cpus) cpus="${2:?missing value for $1}"; shift 2 ;;
            --memory) memory_mb="${2:?missing value for $1}"; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown option: $1" ;;
        esac
    done

    [ -n "$container" ] || die "create-attempt requires --container"
    [ -n "$attempt_dir" ] && [ -d "$attempt_dir" ] || die "create-attempt requires an existing --attempt-dir"
    [ -n "$plans_dir" ] && [ -d "$plans_dir" ] || die "create-attempt requires an existing --plans-dir"
    [ -n "$batch_id" ] || die "create-attempt requires --batch-id"
    [ -n "$attempt_id" ] || die "create-attempt requires --attempt-id"
    [ -n "$scene_key" ] || die "create-attempt requires --scene-key"
    attempt_dir="$(realpath "$attempt_dir")"
    plans_dir="$(realpath "$plans_dir")"
    [ -n "$REAL_HOME" ] || die "cannot resolve home directory for $REAL_USER"
    docker image inspect "$image" >/dev/null 2>&1 || die "image '$image' not found; build it first"
    [ -z "$(docker ps -aq -f "name=^/${container}$")" ] || die "container '$container' already exists"

    local -a datasets_args=()
    if [ -n "$datasets_dir" ] && [ -d "$datasets_dir" ]; then
        datasets_args=(-v "${datasets_dir}:${datasets_dir}:ro")
    elif [ -n "$datasets_dir" ]; then
        echo "  -> 警告: 数据集目录不存在: $datasets_dir"
    fi
    local -a limit_args=()
    [ -n "$cpus" ] && limit_args+=(--cpus "$cpus")
    [ -n "$memory_mb" ] && limit_args+=(--memory "${memory_mb}m")

    local gpu_args=("--gpus" "all")
    [ "$gpu" != "all" ] && gpu_args=("--gpus" "device=${gpu}")

    docker run -d \
        --name "$container" \
        --network bridge \
        "${gpu_args[@]}" \
        --user "${REAL_UID}:${REAL_GID}" \
        --label "zero-foundry.batch_id=${batch_id}" \
        --label "zero-foundry.attempt_id=${attempt_id}" \
        --label "zero-foundry.scene_key=${scene_key}" \
        --label "zero-foundry.role=collection-attempt" \
        -e "HOME=/workspace/attempt/home" \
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
        -v "${PROJECT_DIR}:/workspace/ZeroFoundry:ro" \
        -v "${attempt_dir}:/workspace/attempt:rw" \
        -v "${plans_dir}:/workspace/plans:ro" \
        "${datasets_args[@]}" \
        "${limit_args[@]}" \
        "$image" bash /workspace/ZeroFoundry/scripts/batch/attempt_entry.sh >/dev/null

    # docker run -d 成功即视为已创建；入口脚本可能立即退出（如输入缺失），
    # 由 run_attempt 读取真实退出码，不能把“已退出”误判为“未启动”。
    [ -n "$(docker ps -aq -f "name=^/${container}$")" ] || die "container '$container' was not created"
    echo "[Container] attempt container '$container' created."
}

case "${1:-}" in
    create)
        shift
        create_command "$@"
        ;;
    create-attempt)
        shift
        create_attempt_command "$@"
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

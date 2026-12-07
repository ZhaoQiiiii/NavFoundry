#!/bin/bash
# renderer_sidecar.sh — 宿主机渲染器 sidecar supervisor。
#
# 采集容器没有 Docker socket；collect_group.sh 通过控制文件请求渲染器，
# 本脚本在宿主机上启停 robokit sidecar，并把它接入采集容器的 network namespace。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOKIT_RUNTIME="$SCRIPT_DIR/../../vendor/RoboKit/tools/GsplatRender/runtime"

DOCKER_BIN="${DOCKER_BIN:-docker}"
POLL_INTERVAL="${RENDERER_SIDECAR_POLL:-0.2}"

usage() {
    cat <<'EOF'
用法: renderer_sidecar.sh supervise --container NAME --control-dir DIR \
           --status-dir DIR --datasets-dir DIR --renderer-image IMAGE [选项]

选项:
  --gpu UUID|all        GPU 设备（默认 all）
  --ready-timeout SEC   等待渲染器就绪的超时秒数（默认 120）
  --mount-map C=H       容器路径前缀到宿主机路径前缀的映射（可重复）
  -h, --help            显示帮助
EOF
}

die() {
    echo "renderer_sidecar.sh: $*" >&2
    usage >&2
    exit 2
}

CONTAINER=""
CONTROL_DIR=""
STATUS_DIR=""
DATASETS_DIR=""
RENDERER_IMAGE=""
GPU="all"
READY_TIMEOUT="120"
MOUNT_MAPS=()

[ "$#" -gt 0 ] || die "缺少子命令"
case "$1" in
    --help|-h)
        usage
        exit 0
        ;;
    supervise)
        shift
        ;;
    *)
        die "未知子命令: $1"
        ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        --container) CONTAINER="${2:?missing value for $1}"; shift 2 ;;
        --control-dir) CONTROL_DIR="${2:?missing value for $1}"; shift 2 ;;
        --status-dir) STATUS_DIR="${2:?missing value for $1}"; shift 2 ;;
        --datasets-dir) DATASETS_DIR="${2:?missing value for $1}"; shift 2 ;;
        --renderer-image) RENDERER_IMAGE="${2:?missing value for $1}"; shift 2 ;;
        --gpu) GPU="${2:?missing value for $1}"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT="${2:?missing value for $1}"; shift 2 ;;
        --mount-map) MOUNT_MAPS+=("${2:?missing value for $1}"); shift 2 ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "未知参数: $1"
            ;;
    esac
done

[ -n "$CONTAINER" ] || die "缺少 --container"
[ -n "$CONTROL_DIR" ] || die "缺少 --control-dir"
[ -n "$STATUS_DIR" ] || die "缺少 --status-dir"
[ -n "$DATASETS_DIR" ] || die "缺少 --datasets-dir"
[ -n "$RENDERER_IMAGE" ] || die "缺少 --renderer-image"
[[ "$READY_TIMEOUT" =~ ^[0-9]+$ ]] || die "--ready-timeout 必须是整数"

CURRENT_TOKEN=""
CURRENT_NAME=""
CURRENT_LIDAR=0
HOST_LOG_DIR=""
HANDLED_TOKEN=""
GSPLAT_LOG_OFFSET=0
LIDAR_LOG_OFFSET=0

sanitize_name() {
    local value="$1"
    printf '%s' "${value//[^A-Za-z0-9_.-]/-}"
}

sidecar_name() {
    if [ "$CONTAINER" = "zero-foundry" ]; then
        printf 'zero-foundry-robokit\n'
    else
        printf 'zero-foundry-robokit-%s\n' "$(sanitize_name "$CONTAINER")"
    fi
}

translate_path() {
    local path="$1" mapping container_root host_root
    local best_container="" best_host=""
    for mapping in "${MOUNT_MAPS[@]+"${MOUNT_MAPS[@]}"}"; do
        container_root="${mapping%%=*}"
        host_root="${mapping#*=}"
        [ -n "$container_root" ] || continue
        case "$path" in
            "$container_root"|"$container_root"/*)
                if [ "${#container_root}" -gt "${#best_container}" ]; then
                    best_container="$container_root"
                    best_host="$host_root"
                fi
                ;;
        esac
    done
    [ -n "$best_container" ] || return 1
    printf '%s%s\n' "$best_host" "${path#"$best_container"}"
}

container_running() {
    [ "$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = "true" ]
}

container_exit_code() {
    local code
    code="$("$DOCKER_BIN" inspect -f '{{.State.ExitCode}}' "$1" 2>/dev/null)" || code=""
    [ -n "$code" ] || code=1
    printf '%s\n' "$code"
}

remove_sidecar() {
    local name="$1"
    [ -n "$name" ] || return 0
    "$DOCKER_BIN" rm -f "$name" >/dev/null 2>&1 || true
}

write_status() {
    local code="$1"
    mkdir -p "$STATUS_DIR" 2>/dev/null || true
    printf '%s\n' "$code" > "$STATUS_DIR/gsplat.exit"
    if [ "$CURRENT_LIDAR" = "1" ]; then
        printf '%s\n' "$code" > "$STATUS_DIR/lidar.exit"
    fi
}

clear_current() {
    CURRENT_TOKEN=""
    CURRENT_NAME=""
    CURRENT_LIDAR=0
    HOST_LOG_DIR=""
    GSPLAT_LOG_OFFSET=0
    LIDAR_LOG_OFFSET=0
}

# 只匹配上一组日志之后的增量，避免 ready 被同一次 collect_scene 里旧组的 marker 满足。
file_has_new_marker() {
    local file="$1" offset="$2" pattern="$3"
    [ -f "$file" ] || return 1
    tail -c "+$((offset + 1))" "$file" 2>/dev/null | grep -q "$pattern"
}

# entrypoint 自身的错误只在容器 stdout/stderr；删除容器前落到日志里。
dump_sidecar_logs() {
    local name="$1"
    [ -n "$name" ] || return 0
    [ -n "$HOST_LOG_DIR" ] || return 0
    mkdir -p "$HOST_LOG_DIR" 2>/dev/null || return 0
    "$DOCKER_BIN" logs --tail 200 "$name" >> "$HOST_LOG_DIR/gsplat_renderer.log" 2>&1 || true
}

stop_current() {
    [ -n "$CURRENT_NAME" ] || return 0
    remove_sidecar "$CURRENT_NAME"
    clear_current
}

read_request() {
    local file="$1" key value
    REQ_TOKEN=""
    REQ_SCENE=""
    REQ_MASTER=""
    REQ_IP=""
    REQ_LIDAR=""
    REQ_LOG=""
    while IFS='=' read -r key value || [ -n "$key" ]; do
        case "$key" in
            token) REQ_TOKEN="$value" ;;
            scene_dir) REQ_SCENE="$value" ;;
            ros_master_uri) REQ_MASTER="$value" ;;
            ros_ip) REQ_IP="$value" ;;
            lidar) REQ_LIDAR="$value" ;;
            log_dir) REQ_LOG="$value" ;;
        esac
    done < "$file"
}

wait_ready() {
    local deadline=$((SECONDS + READY_TIMEOUT))
    local code
    while [ "$SECONDS" -lt "$deadline" ]; do
        if ! container_running "$CURRENT_NAME"; then
            code="$(container_exit_code "$CURRENT_NAME")"
            echo "renderer_sidecar.sh: sidecar 提前退出 (exit $code)" >&2
            dump_sidecar_logs "$CURRENT_NAME"
            write_status "$code"
            remove_sidecar "$CURRENT_NAME"
            clear_current
            return 1
        fi
        if file_has_new_marker "$HOST_LOG_DIR/gsplat_renderer.log" \
            "$GSPLAT_LOG_OFFSET" '参数检查'; then
            if [ "$CURRENT_LIDAR" != "1" ] \
                || file_has_new_marker "$HOST_LOG_DIR/lidar_render.log" \
                    "$LIDAR_LOG_OFFSET" 'cloud listening'; then
                printf 'token=%s\n' "$CURRENT_TOKEN" > "$CONTROL_DIR/ready.tmp"
                mv "$CONTROL_DIR/ready.tmp" "$CONTROL_DIR/ready"
                return 0
            fi
        fi
        sleep "$POLL_INTERVAL"
    done
    echo "renderer_sidecar.sh: 等待渲染器就绪超时" >&2
    dump_sidecar_logs "$CURRENT_NAME"
    write_status 1
    remove_sidecar "$CURRENT_NAME"
    clear_current
    return 1
}

start_sidecar() {
    local name host_log_dir gpu_arg
    local -a tool_args

    read_request "$CONTROL_DIR/request"
    [ -n "$REQ_TOKEN" ] || { echo "renderer_sidecar.sh: request 缺少 token" >&2; return 1; }

    CURRENT_TOKEN="$REQ_TOKEN"
    CURRENT_LIDAR="$REQ_LIDAR"

    if ! host_log_dir="$(translate_path "$REQ_LOG")"; then
        echo "renderer_sidecar.sh: 无法映射 log_dir: $REQ_LOG" >&2
        write_status 1
        clear_current
        return 1
    fi
    if ! mkdir -p "$host_log_dir" 2>/dev/null; then
        echo "renderer_sidecar.sh: 无法创建日志目录: $host_log_dir" >&2
        write_status 1
        clear_current
        return 1
    fi
    HOST_LOG_DIR="$host_log_dir"
    local probe="$host_log_dir/.renderer-sidecar-probe.$$"
    if ! { : > "$probe"; } 2>/dev/null; then
        echo "renderer_sidecar.sh: 日志目录不可写: $host_log_dir" >&2
        write_status 1
        clear_current
        return 1
    fi
    rm -f "$probe"
    GSPLAT_LOG_OFFSET=0
    LIDAR_LOG_OFFSET=0
    if [ -f "$host_log_dir/gsplat_renderer.log" ]; then
        GSPLAT_LOG_OFFSET="$(stat -L -c %s "$host_log_dir/gsplat_renderer.log" 2>/dev/null || echo 0)"
    fi
    if [ "$CURRENT_LIDAR" = "1" ] && [ -f "$host_log_dir/lidar_render.log" ]; then
        LIDAR_LOG_OFFSET="$(stat -L -c %s "$host_log_dir/lidar_render.log" 2>/dev/null || echo 0)"
    fi

    name="$(sidecar_name)"
    remove_sidecar "$name"

    gpu_arg="$GPU"
    [ "$GPU" != "all" ] && gpu_arg="device=$GPU"

    if [ "$CURRENT_LIDAR" = "1" ]; then
        tool_args=(both "$REQ_SCENE/output/3dgs.ply" "$REQ_SCENE/output/mesh_surface.pcd")
    else
        tool_args=(gsplat "$REQ_SCENE/output/3dgs.ply")
    fi

    CURRENT_NAME="$name"
    if ! "$DOCKER_BIN" run -d --name "$name" \
        --network "container:$CONTAINER" \
        --gpus "$gpu_arg" \
        --user "$(id -u):$(id -g)" \
        -e "HOME=/tmp" \
        -e "NVIDIA_DRIVER_CAPABILITIES=all" \
        -e "PYTHONDONTWRITEBYTECODE=1" \
        -e "ROS_MASTER_URI=$REQ_MASTER" \
        -e "ROS_IP=$REQ_IP" \
        -e "ROBOKIT_LOG_DIR=$REQ_LOG" \
        -v /etc/passwd:/etc/passwd:ro \
        -v /etc/group:/etc/group:ro \
        -v "$DATASETS_DIR:$DATASETS_DIR:ro" \
        -v "$host_log_dir:$REQ_LOG:rw" \
        -v "$ROBOKIT_RUNTIME:/opt/gsplat-render/runtime:ro" \
        --label "zero-foundry.role=renderer-sidecar" \
        --label "zero-foundry.parent=$CONTAINER" \
        "$RENDERER_IMAGE" "${tool_args[@]}" >/dev/null; then
        echo "renderer_sidecar.sh: sidecar 启动失败" >&2
        dump_sidecar_logs "$name"
        write_status 1
        clear_current
        return 1
    fi

    wait_ready
}

cleanup() {
    stop_current
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM
trap 'cleanup; exit 130' INT

while true; do
    mkdir -p "$CONTROL_DIR" "$STATUS_DIR" 2>/dev/null || true

    if [ -f "$CONTROL_DIR/stop" ]; then
        stop_token="$(sed -n 's/^token=//p' "$CONTROL_DIR/stop" 2>/dev/null | head -n1)"
        if [ -n "$stop_token" ]; then
            remove_sidecar "$(sidecar_name)"
            if [ "$stop_token" = "$CURRENT_TOKEN" ]; then
                clear_current
            fi
            if [ "$stop_token" = "$HANDLED_TOKEN" ]; then
                HANDLED_TOKEN=""
            fi
            printf 'token=%s\n' "$stop_token" > "$CONTROL_DIR/stopped.tmp"
            mv "$CONTROL_DIR/stopped.tmp" "$CONTROL_DIR/stopped"
            rm -f "$CONTROL_DIR/stop" "$CONTROL_DIR/request" "$CONTROL_DIR/ready"
        fi
    fi

    if [ -f "$CONTROL_DIR/request" ]; then
        req_token="$(sed -n 's/^token=//p' "$CONTROL_DIR/request" 2>/dev/null | head -n1)"
        if [ -n "$req_token" ] && [ "$req_token" != "$HANDLED_TOKEN" ]; then
            HANDLED_TOKEN="$req_token"
            start_sidecar
        fi
    fi

    if [ -n "$CURRENT_NAME" ] && ! container_running "$CURRENT_NAME"; then
        code="$(container_exit_code "$CURRENT_NAME")"
        echo "renderer_sidecar.sh: sidecar 意外退出 (exit $code)" >&2
        dump_sidecar_logs "$CURRENT_NAME"
        write_status "$code"
        remove_sidecar "$CURRENT_NAME"
        clear_current
    fi

    sleep "$POLL_INTERVAL"
done

#!/bin/bash
# rviz_sidecar.sh — host-network RViz sidecar for service-mode collections.
#
# 采集容器留在私有渲染网络；本脚本在宿主机启动一个 host-network 容器，
# 通过采集容器的 ROS master 连接，并使用宿主机的 X11。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLLECTION_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_REPO_ROOT="$(cd "$COLLECTION_ROOT/../.." && pwd)"

DOCKER_BIN="${DOCKER_BIN:-docker}"
XHOST_BIN="${XHOST_BIN:-xhost}"

usage() {
    cat <<'EOF'
用法:
  rviz_sidecar.sh start --name NAME --ros-master-uri URI --rviz-config FILE [选项]
  rviz_sidecar.sh stop  --name NAME
  rviz_sidecar.sh status --name NAME

start 选项:
  --image IMAGE          RViz 镜像（默认 zero-foundry:scene2data）
  --display DISPLAY      X11 DISPLAY（默认环境变量 DISPLAY）
  --repo-root DIR        仓库根目录（默认自动推导）
  --gpus all|device=UUID GPU 选择（默认 all）
  --timeout SEC          等待 ROS master 的超时秒数（默认 60）

环境变量:
  DOCKER_BIN             docker 可执行文件（测试可注入）
  XHOST_BIN              xhost 可执行文件（测试可注入）
EOF
}

die() {
    echo "rviz_sidecar.sh: $*" >&2
    exit 1
}

container_running() {
    [ "$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = "true" ]
}

start_sidecar() {
    local NAME="$1" URI="$2" CONFIG="$3"
    local IMAGE="${4:-zero-foundry:scene2data}"
    local DISPLAY_ARG="${5:-}"
    local REPO_ROOT="${6:-$DEFAULT_REPO_ROOT}"
    local GPUS="${7:-all}"
    local TIMEOUT="${8:-60}"

    [ -n "$NAME" ] || die "缺少 --name"
    [ -n "$URI" ] || die "缺少 --ros-master-uri"
    [ -n "$CONFIG" ] || die "缺少 --rviz-config"
    [ -n "$DISPLAY_ARG" ] || die "DISPLAY 为空；请设置 DISPLAY 或传入 --display"
    [ -f "$CONFIG" ] || die "RViz 配置不存在: $CONFIG"
    [[ "$TIMEOUT" =~ ^[1-9][0-9]*$ ]] || die "--timeout 必须是正整数"

    local SUPER_DEVEL="$REPO_ROOT/pipelines/scene2data/vendor/SUPER/devel/setup.bash"
    # devel/setup.bash 常是指向容器绝对路径的 symlink；宿主机 -f 会因
    # 目标不可解析而失败，但容器内挂载后可以解析。
    if [ ! -e "$SUPER_DEVEL" ] && [ ! -L "$SUPER_DEVEL" ]; then
        die "SUPER 未编译: $SUPER_DEVEL"
    fi

    local host_port="${URI#*://}"
    host_port="${host_port%%/*}"
    local host="${host_port%%:*}"
    local port="${host_port##*:}"
    [ "$host" != "$host_port" ] || die "ROS master URI 缺少端口: $URI"

    local ros_ip="${RVIZ_ROS_IP:-}"
    if [ -z "$ros_ip" ]; then
        ros_ip="$(ip route get "$host" 2>/dev/null | awk '
            { for (i = 1; i <= NF; i++) if ($i == "src") { print $(i + 1); exit } }')"
    fi
    [ -n "$ros_ip" ] || die "无法确定 ROS_IP；请设置 RVIZ_ROS_IP"

    if command -v "$XHOST_BIN" >/dev/null 2>&1; then
        "$XHOST_BIN" +local: >/dev/null 2>&1 || \
            echo "rviz_sidecar.sh: 警告: xhost +local: 失败" >&2
    else
        echo "rviz_sidecar.sh: 警告: 未找到 xhost，容器可能无法连接 X11" >&2
    fi

    local deadline=$((SECONDS + TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if timeout 1 bash -c "echo >/dev/tcp/$host/$port" 2>/dev/null; then
            break
        fi
        sleep 0.2
    done
    timeout 1 bash -c "echo >/dev/tcp/$host/$port" 2>/dev/null || \
        die "ROS master 未就绪: $URI"

    local container_config
    case "$CONFIG" in
        "$REPO_ROOT"/*)
            container_config="/workspace/ZeroFoundry/${CONFIG#"$REPO_ROOT"/}"
            ;;
        *)
            die "RViz 配置必须位于 repo root 下: $CONFIG"
            ;;
    esac

    "$DOCKER_BIN" rm -f "$NAME" >/dev/null 2>&1 || true

    local -a args=(
        run -d
        --name "$NAME"
        --net=host
        --ipc=host
        --gpus "$GPUS"
        --user "$(id -u):$(id -g)"
        -e HOME=/tmp
        -e "DISPLAY=$DISPLAY_ARG"
        -e "ROS_MASTER_URI=$URI"
        -e "ROS_IP=$ros_ip"
        -e NVIDIA_DRIVER_CAPABILITIES=all
        -e QT_X11_NO_MITSHM=1
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw
        -v "$REPO_ROOT:/workspace/ZeroFoundry:ro"
    )
    if [ -n "${XAUTHORITY:-}" ] && [ -f "${XAUTHORITY:-}" ]; then
        args+=(
            -v "$XAUTHORITY:/tmp/.Xauthority:ro"
            -e XAUTHORITY=/tmp/.Xauthority
        )
    fi
    args+=(
        --entrypoint bash
        "$IMAGE"
        -lc "source /opt/ros/noetic/setup.bash; source /workspace/ZeroFoundry/pipelines/scene2data/vendor/SUPER/devel/setup.bash; exec rviz -d $container_config"
    )

    "$DOCKER_BIN" "${args[@]}" >/dev/null || die "RViz 容器启动失败: $NAME"

    local attempt
    for attempt in $(seq 1 20); do
        if container_running "$NAME"; then
            return 0
        fi
        sleep 0.1
    done
    "$DOCKER_BIN" logs --tail 50 "$NAME" >&2 2>/dev/null || true
    "$DOCKER_BIN" rm -f "$NAME" >/dev/null 2>&1 || true
    die "RViz 容器未运行: $NAME"
}

stop_sidecar() {
    local NAME="$1"
    [ -n "$NAME" ] || die "缺少 --name"
    "$DOCKER_BIN" rm -f "$NAME" >/dev/null 2>&1 || true
    echo "rviz sidecar: stopped"
}

status_sidecar() {
    local NAME="$1"
    [ -n "$NAME" ] || die "缺少 --name"
    if container_running "$NAME"; then
        echo "running"
        return 0
    fi
    echo "absent"
    return 1
}

COMMAND="${1:-}"
[ -n "$COMMAND" ] || { usage >&2; exit 2; }
shift || true

NAME=""
URI=""
CONFIG=""
IMAGE="zero-foundry:scene2data"
DISPLAY_ARG="${DISPLAY:-}"
REPO_ROOT="$DEFAULT_REPO_ROOT"
GPUS="all"
TIMEOUT="60"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --name) NAME="${2:?missing value for $1}"; shift 2 ;;
        --ros-master-uri) URI="${2:?missing value for $1}"; shift 2 ;;
        --rviz-config) CONFIG="${2:?missing value for $1}"; shift 2 ;;
        --image) IMAGE="${2:?missing value for $1}"; shift 2 ;;
        --display) DISPLAY_ARG="${2-}"; shift 2 ;;
        --repo-root) REPO_ROOT="${2:?missing value for $1}"; shift 2 ;;
        --gpus) GPUS="${2:?missing value for $1}"; shift 2 ;;
        --timeout) TIMEOUT="${2:?missing value for $1}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数: $1" ;;
    esac
done

case "$COMMAND" in
    start)
        start_sidecar "$NAME" "$URI" "$CONFIG" "$IMAGE" \
            "$DISPLAY_ARG" "$REPO_ROOT" "$GPUS" "$TIMEOUT"
        ;;
    stop) stop_sidecar "$NAME" ;;
    status) status_sidecar "$NAME" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

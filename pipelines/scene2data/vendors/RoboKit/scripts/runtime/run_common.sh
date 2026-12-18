#!/bin/bash
# Helpers shared by the RoboKit runtime launch scripts.
#
# Not a launcher itself: source it from gsplat.sh / lidar.sh /
# sensorsim.sh.

ROBOKIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE="${IMAGE:-robokit:latest}"
# shellcheck source=../lib/port_alloc.sh
source "$ROBOKIT_ROOT/scripts/lib/port_alloc.sh"

die() {
    echo "错误: $*" >&2
    exit 1
}

info() {
    printf '==> %s\n' "$*"
}

require_docker() {
    command -v docker >/dev/null 2>&1 || die "没有可用的 docker"
    docker info >/dev/null 2>&1 || die "docker daemon 不可用"
}

require_image() {
    docker image inspect "$IMAGE" >/dev/null 2>&1 \
        || die "镜像不存在: $IMAGE；先运行: bash $ROBOKIT_ROOT/scripts/build.sh"
}

# Fills COMMON_ARGS with the flags shared by the GPU containers.
# The caller appends -m/--gpus, --name, --rm and the tool-specific mounts.
common_container_args() {
    COMMON_ARGS=(--net="${ROBOKIT_NETWORK:-host}"
                 -e QT_X11_NO_MITSHM=1 -e NVIDIA_DRIVER_CAPABILITIES=all)
    if [ -n "${ROBOKIT_IPC:-}" ]; then
        COMMON_ARGS+=(--ipc="$ROBOKIT_IPC")
    fi
    if [ -n "${ROBOKIT_USER:-}" ]; then
        COMMON_ARGS+=(--user "$ROBOKIT_USER")
    fi
    if [ -n "${DISPLAY:-}" ]; then
        COMMON_ARGS+=(-e "DISPLAY=$DISPLAY" -v "/tmp/.X11-unix:/tmp/.X11-unix:rw")
    fi
    if [ -n "${ROS_MASTER_URI:-}" ]; then
        COMMON_ARGS+=(-e "ROS_MASTER_URI=$ROS_MASTER_URI")
    fi
}

# Fills LOG_ARGS with the /logs mount when LOG_DIR is set.
log_mount_args() {
    LOG_ARGS=()
    if [ -n "${LOG_DIR:-}" ]; then
        mkdir -p "$LOG_DIR"
        LOG_ARGS=(-e "ROBOKIT_LOG_DIR=/logs" -v "$(realpath "$LOG_DIR"):/logs:rw")
    fi
}

# ------------------------------------------------------------------ backends
#
# SensorSim backend resolution and host-side GPU capability probing.  The
# helpers are shared by the standalone launchers, run.sh and the tests.

# sensor_backend_resolve PREFIX CONFIG [BACKEND] [DEVICE]
# Evals SENSOR_BACKEND/SENSOR_CUDA_DEVICE/SENSOR_NEEDS_GPU (or the LIDAR_
# equivalents) after applying CLI > YAML > default.  Fails on invalid values.
sensor_backend_resolve() {
    local prefix="$1"
    local config="$2"
    local backend="${3:-}"
    local device="${4:-}"
    local -a args=("$config" --prefix "$prefix")
    [ -n "$backend" ] && args+=(--backend "$backend")
    [ -n "$device" ] && args+=(--cuda-device "$device")
    local output
    output="$(python3 "$ROBOKIT_ROOT/scripts/lib/sensor_backend.py"         "${args[@]}")" || die "无法解析后端配置: $config"
    eval "$output"
    export "${prefix}_BACKEND" "${prefix}_CUDA_DEVICE" "${prefix}_NEEDS_GPU"
}

# Probe the image's CUDA device.
# Returns 0 = usable, 10 = CUDA unavailable, 125 = docker GPU injection
# failure, 1 = other probe/image error.
gpu_probe_image() {
    local device="$1"
    local output status
    output="$(docker run --rm --gpus all \
        --entrypoint /opt/sensor-sim/bin/sensor_cuda_probe \
        "$IMAGE" --device "$device" 2>&1)" \
        && return 0
    status=$?
    [ -n "$output" ] && printf '%s\n' "$output" >&2
    case "$status" in
        10) return 10 ;;
        125) return 125 ;;
        *) return 1 ;;
    esac
}

is_gpu_injection_error() {
    printf '%s' "$1" | grep -qiE \
        'could not select device driver|requires the NVIDIA driver|unknown runtime|nvidia-container|failed to create task for container.*(device|GPU)|error gathering device information'
}

# Runs docker with stdout/stderr tee'd to a temp file so an auto GPU start can
# recognise a docker-level GPU injection failure and retry once without GPU.
# FALLBACK_DOCKER_ARGS must hold the full fallback command when allow_retry=1.
run_docker_with_fallback() {
    local allow_retry="$1"
    shift
    local out_file
    out_file="$(mktemp)"
    local status=0
    set +e
    if [ -n "${DOCKER_TEE_LOG:-}" ]; then
        docker run "$@" 2>&1 | tee -a "$DOCKER_TEE_LOG" | tee "$out_file"
        status="${PIPESTATUS[0]}"
    else
        docker run "$@" 2>&1 | tee "$out_file"
        status="${PIPESTATUS[0]}"
    fi
    set -e
    if [ "$status" -eq 125 ] && [ "$allow_retry" -eq 1 ] && \
       is_gpu_injection_error "$(cat "$out_file")"; then
        rm -f "$out_file"
        info "[backend] GPU 注入失败；auto 清理后按无 GPU 重试一次"
        set +e
        docker run "${FALLBACK_DOCKER_ARGS[@]}"
        status=$?
        set -e
        return "$status"
    fi
    rm -f "$out_file"
    return "$status"
}

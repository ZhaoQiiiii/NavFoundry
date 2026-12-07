#!/bin/bash
# renderer_service.sh — 宿主机常驻 robokit 渲染服务容器生命周期。
#
# 服务容器加入私有 Docker network，采集容器通过服务名访问 HTTP 会话 API。
# 控制面不发布宿主机端口，也不挂载 Docker socket。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

DOCKER_BIN="${DOCKER_BIN:-docker}"
DATASETS_DIR="${ZW_RENDERER_DATASETS_DIR:-$DATASETS_DIR}"
SERVICE_CONTAINER="${ZW_RENDERER_SERVICE_CONTAINER:-${RENDERER_SERVICE_CONTAINER:-zero-foundry-robokit-service}}"
RENDERER_NETWORK="${ZW_RENDERER_NETWORK:-${RENDERER_NETWORK:-zero-foundry-render}}"
SERVICE_PORT="${ZW_RENDERER_SERVICE_PORT:-${RENDERER_SERVICE_PORT:-8080}}"
MAX_SESSIONS="${ZW_RENDERER_SERVICE_MAX_SESSIONS:-${RENDERER_SERVICE_MAX_SESSIONS:-2}}"
RENDERER_LOG_DIR="${ZW_RENDERER_LOG_DIR:-${RENDERER_LOG_DIR:-$COLLECTION_ROOT/logs/renderer-service}}"
SERVICE_IMAGE="${CONTAINER_RENDERER_IMAGE:?config.sh 未提供 CONTAINER_RENDERER_IMAGE}"
SERVICE_IMAGE_ID=""
GSPLAT_PARAMS="${ZW_GSPLAT_PARAMS:-$COLLECTION_ROOT/configs/gsplat_params.yaml}"
GSPLAT_PARAMS_SHA=""

usage() {
    cat <<'EOF'
用法: renderer_service.sh ensure|stop|status

ensure  创建 Docker network，并在需要时启动 robokit 服务容器
stop    删除服务容器
status  打印 running 或 absent；running 返回 0，absent 返回 1

环境变量:
  DOCKER_BIN                           docker 可执行文件（测试可注入）
  ZW_RENDERER_SERVICE_CONTAINER        服务容器名（默认 zero-foundry-robokit-service）
  ZW_RENDERER_NETWORK                  私有网络名（默认 zero-foundry-render）
  ZW_RENDERER_SERVICE_PORT             服务端口（默认 8080）
  ZW_RENDERER_SERVICE_MAX_SESSIONS     最大并发会话数（默认 2）
  ZW_RENDERER_LOG_DIR                  服务日志目录
EOF
}

die() {
    echo "renderer_service.sh: $*" >&2
    exit 2
}

container_running() {
    [ "$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$SERVICE_CONTAINER" 2>/dev/null)" = "true" ]
}

service_label() {
    "$DOCKER_BIN" inspect -f "{{index .Config.Labels \"$1\"}}" "$SERVICE_CONTAINER" 2>/dev/null
}

service_config_matches() {
    [ "$(service_label zero-foundry.renderer.datasets-dir)" = "$DATASETS_DIR" ] || return 1
    [ "$(service_label zero-foundry.renderer.network)" = "$RENDERER_NETWORK" ] || return 1
    [ "$(service_label zero-foundry.renderer.max-sessions)" = "$MAX_SESSIONS" ] || return 1
    [ "$(service_label zero-foundry.renderer.service-port)" = "$SERVICE_PORT" ] || return 1
    [ "$(service_label zero-foundry.renderer.log-dir)" = "$RENDERER_LOG_DIR" ] || return 1
    [ "$(service_label zero-foundry.renderer.image-id)" = "$SERVICE_IMAGE_ID" ] || return 1
    [ "$(service_label zero-foundry.renderer.gsplat-params)" = "$GSPLAT_PARAMS_SHA" ] || return 1
    return 0
}

ensure_network() {
    "$DOCKER_BIN" network inspect "$RENDERER_NETWORK" >/dev/null 2>&1 && return 0
    "$DOCKER_BIN" network create "$RENDERER_NETWORK" >/dev/null || \
        die "无法创建 Docker network: $RENDERER_NETWORK"
}

health_check() {
    local attempt
    for attempt in $(seq 1 50); do
        if "$DOCKER_BIN" exec "$SERVICE_CONTAINER" /usr/bin/python3 -c \
            "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${SERVICE_PORT}/healthz', timeout=2)" \
            >/dev/null 2>&1; then
            return 0
        fi
        sleep 0.2
    done
    return 1
}

ensure_service() {
    mkdir -p "$RENDERER_LOG_DIR" || die "无法创建日志目录: $RENDERER_LOG_DIR"
    [ -f "$GSPLAT_PARAMS" ] || die "gsplat 参数文件不存在: $GSPLAT_PARAMS"
    GSPLAT_PARAMS_SHA="$(sha256sum "$GSPLAT_PARAMS" | awk '{print $1}')"
    exec 9>"${TMPDIR:-/tmp}/zero-foundry-renderer-service.lock"
    flock 9

    ensure_network
    SERVICE_IMAGE_ID="$("$DOCKER_BIN" image inspect -f '{{.Id}}' "$SERVICE_IMAGE" 2>/dev/null || true)"

    local config_matches=0
    if container_running; then
        service_config_matches && config_matches=1
        if [ "$config_matches" -eq 1 ] && health_check; then
            echo "renderer service: http://${SERVICE_CONTAINER}:${SERVICE_PORT}"
            return 0
        fi
        if [ "$config_matches" -eq 1 ]; then
            echo "renderer_service.sh: 服务容器无响应，重建" >&2
        else
            echo "renderer_service.sh: 服务容器配置已变化，重建" >&2
        fi
    fi

    "$DOCKER_BIN" rm -f "$SERVICE_CONTAINER" >/dev/null 2>&1 || true

    "$DOCKER_BIN" run -d \
        --name "$SERVICE_CONTAINER" \
        --network "$RENDERER_NETWORK" \
        --gpus all \
        --ipc=host \
        --user "$(id -u):$(id -g)" \
        --label "zero-foundry.renderer.datasets-dir=$DATASETS_DIR" \
        --label "zero-foundry.renderer.network=$RENDERER_NETWORK" \
        --label "zero-foundry.renderer.max-sessions=$MAX_SESSIONS" \
        --label "zero-foundry.renderer.service-port=$SERVICE_PORT" \
        --label "zero-foundry.renderer.log-dir=$RENDERER_LOG_DIR" \
        --label "zero-foundry.renderer.image-id=$SERVICE_IMAGE_ID" \
        --label "zero-foundry.renderer.gsplat-params=$GSPLAT_PARAMS_SHA" \
        -e HOME=/tmp \
        -e PYTHONUNBUFFERED=1 \
        -e PYTHONDONTWRITEBYTECODE=1 \
        -e NVIDIA_DRIVER_CAPABILITIES=all \
        --entrypoint /usr/bin/python3 \
        -v "$DATASETS_DIR:$DATASETS_DIR:ro" \
        -v "$GSPLAT_PARAMS:/opt/gsplat-render/config/params.yaml:ro" \
        -v "$RUNTIME_ROOT/renderer_service:/opt/zerofoundry:ro" \
        -v "$RENDERER_LOG_DIR:/logs:rw" \
        "$SERVICE_IMAGE" \
        /opt/zerofoundry/service.py \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --datasets-dir "$DATASETS_DIR" \
        --log-dir /logs \
        --max-sessions "$MAX_SESSIONS" \
        --session-ttl 300 >/dev/null || die "服务容器启动失败"

    if ! health_check; then
        "$DOCKER_BIN" rm -f "$SERVICE_CONTAINER" >/dev/null 2>&1 || true
        die "服务容器健康检查失败"
    fi
    echo "renderer service: http://${SERVICE_CONTAINER}:${SERVICE_PORT}"
}

stop_service() {
    "$DOCKER_BIN" rm -f "$SERVICE_CONTAINER" >/dev/null 2>&1 || true
    echo "renderer service: stopped"
}

status_service() {
    if container_running; then
        echo "running"
        return 0
    fi
    echo "absent"
    return 1
}

case "${1:-}" in
    ensure) ensure_service ;;
    stop) stop_service ;;
    status) status_service ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

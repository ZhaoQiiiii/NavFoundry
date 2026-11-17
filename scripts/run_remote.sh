#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
ACTION="${1:-status}"
case "$ACTION" in start|stop|status|check) ;; *) echo "用法: run_remote.sh start|stop|status|check" >&2; exit 2 ;; esac
if ! docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null | grep -qx true; then
    echo "错误: 容器 $CONTAINER_NAME 未运行；请先通过采集入口创建容器" >&2
    exit 1
fi
REMOTE_ARGS=()
for key in REMOTE_DISPLAY REMOTE_WIDTH REMOTE_HEIGHT REMOTE_FPS REMOTE_ENCODER REMOTE_HTTPS_PORT REMOTE_ICE_PORT_MIN REMOTE_ICE_PORT_MAX REMOTE_ENV_FILE; do
    REMOTE_ARGS+=(-e "$key=${!key}")
done
# 状态检查绝不调用会重建容器的 container_create.sh
exec docker exec "${REMOTE_ARGS[@]}" "$CONTAINER_NAME" \
    bash /workspace/ZeroFoundry/scripts/utils/remote_desktop.sh "$ACTION"

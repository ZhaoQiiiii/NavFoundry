#!/bin/bash
set -uo pipefail

# 命令行参数优先于配置文件默认值，解析完成后再进行任何容器操作
FORCE=0
usage() {
    echo "用法: run_collect.sh [--force] [--help]"
    echo "  --force    采集仍在运行时先停止旧采集，再重建容器"
    echo "  --help     显示帮助"
}
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "错误: 未知参数 $arg" >&2; usage >&2; exit 2 ;;
    esac
done

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# 初始化 Docker 容器环境
CONTAINER_ARGS=(create --recreate)
[ "$FORCE" -eq 1 ] && CONTAINER_ARGS+=(--force)
bash "$SCRIPT_DIR/utils/container.sh" "${CONTAINER_ARGS[@]}"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 1
fi

# 容器就绪后回车确认，才开始采集
echo ""
if [ -t 0 ]; then
    read -p "Press 'Enter' to collect data." _ || true
else
    echo "非交互环境：跳过确认，直接启动"
fi
echo -e ""

# 采集节点跑在容器内的 tmux 会话里；这里在宿主机弹一个终端接管该会话。
# 会话由 collect_group.sh 创建，必须先等它出现再 attach，不能用固定 sleep。
ATTACH_SESSION="zero-foundry"
ATTACH_TERMINAL_TITLE="ZeroFoundry"

attach_session() {
    if [ "$VISUALIZATION_MODE" != local ]; then
        echo "[attach] 显示模式 $VISUALIZATION_MODE，跳过弹窗；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi
    if [ -z "${DISPLAY:-}" ]; then
        echo "[attach] 无 DISPLAY，跳过弹窗；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi
    if ! command -v gnome-terminal >/dev/null 2>&1; then
        echo "[attach] 未找到 gnome-terminal；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi

    local tries=180
    while [ "$tries" -gt 0 ]; do
        if docker exec "$CONTAINER_NAME" tmux has-session -t "$ATTACH_SESSION" 2>/dev/null; then
            gnome-terminal --title="$ATTACH_TERMINAL_TITLE" -- \
                bash -c "docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
            return 0
        fi
        tries=$((tries - 1))
        sleep 1
    done
    echo "[attach] 3 分钟内未等到 tmux 会话 $ATTACH_SESSION，跳过弹窗"
}

attach_session &
ATTACH_PID=$!

# 在容器内启动采集流程
EXEC_OPTS=(-i)
if [ -t 0 ] && [ -t 1 ]; then EXEC_OPTS+=(-t); fi
SIGNAL_EXIT_CODE=""
interrupt_collection() {
    SIGNAL_EXIT_CODE="$1"
    docker exec "$CONTAINER_NAME" bash /workspace/ZeroFoundry/scripts/utils/collect_session.sh stop
}
trap 'interrupt_collection 130' INT
trap 'interrupt_collection 143' TERM HUP
exec 3<&0
docker exec "${EXEC_OPTS[@]}" "$CONTAINER_NAME" bash -c "
    source /opt/ros/noetic/setup.bash
    source /opt/zero-foundry/bin/activate
    export DATASETS_DIR='$DATASETS_DIR'
    export DATASET_NAME='$DATASET_NAME'
    export TARGET_SCENE_NAME='${TARGET_SCENE_NAME:-}'
    export TARGET_TYPE='$TARGET_TYPE'
    export TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    export EXECUTIONS_NUM=$EXECUTIONS_NUM
    export TARGETS_NUM="${TARGETS_NUM:-}"
    export MAX_SCENES_NUM=$MAX_SCENES_NUM
    export LIDAR_RENDER_ENABLED='${LIDAR_RENDER_ENABLED:-True}'
    cd /workspace/ZeroFoundry && exec bash scripts/utils/collect_session.sh start
" <&3 &
COLLECT_PID=$!
COLLECT_EXIT_CODE=0
while true; do
    wait "$COLLECT_PID"
    COLLECT_EXIT_CODE=$?
    kill -0 "$COLLECT_PID" 2>/dev/null || break
done
exec 3<&-
trap - INT TERM HUP

# 采集结束：关掉会话，宿主机那个 ZeroFoundry 终端随之退出
kill "$ATTACH_PID" 2>/dev/null
docker exec "$CONTAINER_NAME" tmux kill-session -t "$ATTACH_SESSION" 2>/dev/null
exit "${SIGNAL_EXIT_CODE:-$COLLECT_EXIT_CODE}"

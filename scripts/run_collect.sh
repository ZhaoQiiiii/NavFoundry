#!/bin/bash
set -uo pipefail

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# 启动门控：回车确认后才重建容器并开始采集
echo -e "\n======================================================"
echo "准备启动数据采集: dataset=$DATASET_NAME scene=${TARGET_SCENE_NAME:-<all>} type=$TARGET_TYPE"
echo "注意: 会先强制重建容器 $CONTAINER_NAME"
echo -e "======================================================"
if [ -t 0 ]; then
    echo
    read -p "按回车键开始数据采集！" _ || true
else
    echo "非交互环境：跳过确认，直接启动"
fi
echo -e ""

# 初始化 Docker 容器环境
bash "$SCRIPT_DIR/container_create.sh"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 1
fi

# 采集节点跑在容器内的 tmux 会话里；这里在宿主机弹一个终端接管该会话。
# 会话由 collect_group.sh 创建，必须先等它出现再 attach，不能用固定 sleep。
ATTACH_SESSION="diff-foundry"
ATTACH_TERMINAL_TITLE="Diff-Foundry"

attach_session() {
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
docker exec -it "$CONTAINER_NAME" bash -c "
    source /opt/ros/noetic/setup.bash
    source /opt/diffrobot/bin/activate
    export DATASETS_DIR='$DATASETS_DIR'
    export DATASET_NAME='$DATASET_NAME'
    export TARGET_SCENE_NAME='${TARGET_SCENE_NAME:-}'
    export TARGET_TYPE='$TARGET_TYPE'
    export TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    export EXECUTIONS_NUM=$EXECUTIONS_NUM
    export TARGETS_NUM="${TARGETS_NUM:-}"
    export MAX_SCENES_NUM=$MAX_SCENES_NUM
    export UNITY_ENABLED=$UNITY_ENABLED
    cd /workspace/Diff-Foundry && bash scripts/utils/collect_dataset.sh
"

# 采集结束：关掉会话，宿主机那个 Diff-Foundry 终端随之退出
kill "$ATTACH_PID" 2>/dev/null
docker exec "$CONTAINER_NAME" tmux kill-session -t "$ATTACH_SESSION" 2>/dev/null

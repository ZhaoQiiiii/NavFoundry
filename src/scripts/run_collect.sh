#!/bin/bash
set -uo pipefail

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# 初始化 Docker 容器环境
bash "$SCRIPT_DIR/container_create.sh"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 1
fi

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
    cd /workspace/GS-Collection/src && bash scripts/utils/collect_dataset.sh
"

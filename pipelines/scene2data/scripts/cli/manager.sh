#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: run_collect.sh manager [scan|move|all] (默认 all)" >&2
    exit 1
}

case "${1:-all}" in
    scan|move|all)
        CMD="${1:-all}"
        ;;
    -h|--help)
        usage
        ;;
    -*)
        echo "错误: 未知参数 '$1'" >&2
        usage
        ;;
    *)
        echo "错误: 未知子命令 '$1'" >&2
        usage
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

case "$COLLECTION_CONFIG" in
    "$COLLECTION_ROOT"/configs/*) ;;
    *)
        echo "错误: 配置文件必须位于 $COLLECTION_ROOT/configs" >&2
        exit 2
        ;;
esac

# 确保容器存在
if ! docker ps -q -f "name=^/${CONTAINER_NAME}$" | grep -q .; then
    echo "容器 ${CONTAINER_NAME} 未运行, 正在创建..."
    bash "$SCRIPTS_ROOT/host/container.sh" create
fi

# 容器内路径
STAGING="$DATA_OUTPUT_DIR/staging/$DATASET_NAME"
READY="$DATA_OUTPUT_DIR/ready/$DATASET_NAME"
FINISHED="$STAGING/progress/finished_$TARGET_TYPE.txt"
DM="/workspace/ZeroFoundry/pipelines/scene2data/scripts/shared/data_manager.sh"

# 组装容器内命令
DOCKER_CMD=(
    "source /opt/zero-foundry/bin/activate;"
    "export COLLECTION_CONFIG='$COLLECTION_CONFIG';"
    "export DATA_OUTPUT_DIR='$DATA_OUTPUT_DIR';"
    "export DATASET_NAME='$DATASET_NAME';"
    "export TARGET_TYPE='$TARGET_TYPE';"
    "export TASK_GROUPS_NUM=$TASK_GROUPS_NUM;"
    "export EXECUTIONS_NUM=$EXECUTIONS_NUM;"
)

case "$CMD" in
    scan)
        DOCKER_CMD+=("bash $DM scan --dir $STAGING -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE;")
        ;;
    move)
        DOCKER_CMD+=("bash $DM move --source $STAGING --dest $READY --file $FINISHED -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE --dataset-name $DATASET_NAME;")
        ;;
    all)
        DOCKER_CMD+=("bash $DM move --source $STAGING --dest $READY --file $FINISHED -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE --dataset-name $DATASET_NAME;")
        DOCKER_CMD+=(
            "for scene_dir in $READY/*/$TARGET_TYPE; do"
            "  [ -d \"\$scene_dir\" ] || continue;"
            "  bash $DM index --scene_dir \"\$scene_dir\";"
            "done;"
        )
        ;;
esac

docker exec -it "$CONTAINER_NAME" bash -c "${DOCKER_CMD[*]}"

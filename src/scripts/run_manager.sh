#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: run_manager.sh [scan|move|all|check [场景名]] (默认 all)" >&2
    exit 1
}

case "${1:-all}" in
    scan|move|all)
        CMD="${1:-all}"
        ;;
    check)
        CMD="check"
        SCENE_NAME="${2:-}"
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
source "$SCRIPT_DIR/config.sh"

# 确保容器存在
if ! docker ps -q -f name=^/gs-collection$ | grep -q .; then
    echo "容器 gs-collection 未运行, 正在创建..."
    bash "$SCRIPT_DIR/container_create.sh"
fi

# 容器内路径
WS="/workspace/GS-Collection"
STAGING="$WS/staging_data/$DATASET_NAME"
UPLOAD="$WS/upload_data/$DATASET_NAME"
FINISHED="$STAGING/progress/finished_$TARGET_TYPE.txt"
DM="$WS/src/scripts/utils/data_manager.sh"

# 组装容器内命令
DOCKER_CMD=(
    "source /opt/diffrobot/bin/activate;"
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
        DOCKER_CMD+=("bash $DM move --source $STAGING --dest $UPLOAD --file $FINISHED -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE --dataset-name $DATASET_NAME;")
        ;;
    all)
        DOCKER_CMD+=("bash $DM move --source $STAGING --dest $UPLOAD --file $FINISHED -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE --dataset-name $DATASET_NAME;")
        DOCKER_CMD+=(
            "for scene_dir in $UPLOAD/*/$TARGET_TYPE; do"
            "  [ -d \"\$scene_dir\" ] || continue;"
            "  bash $DM enrich --scene_dir \"\$scene_dir\";"
            "done;"
        )
        DOCKER_CMD+=(
            "for scene_dir in $UPLOAD/*/$TARGET_TYPE; do"
            "  [ -d \"\$scene_dir\" ] || continue;"
            "  bash $DM index --scene_dir \"\$scene_dir\";"
            "done;"
        )
        ;;
    check)
        if [ -n "$SCENE_NAME" ]; then
            DOCKER_CMD+=("bash $DM check --scene_path $UPLOAD/$SCENE_NAME/$TARGET_TYPE --max_group $TASK_GROUPS_NUM --max_execution $EXECUTIONS_NUM;")
        else
            DOCKER_CMD+=(
                "for scene_dir in $UPLOAD/*/$TARGET_TYPE; do"
                "  [ -d \"\$scene_dir\" ] || continue;"
                "  bash $DM check --scene_path \"\$scene_dir\" --max_group $TASK_GROUPS_NUM --max_execution $EXECUTIONS_NUM;"
                "done;"
            )
        fi
        ;;
esac

docker exec -it gs-collection bash -c "${DOCKER_CMD[*]}"

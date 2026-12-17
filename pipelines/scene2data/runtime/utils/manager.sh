#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: manager.sh [scan|record|all] (默认 all)" >&2
    exit 1
}

case "${1:-all}" in
    scan|record|all)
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
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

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
    bash "$RUNTIME_ROOT/utils/container.sh" create
fi

# 容器内路径：数据位于 <output>/<dataset>/<scene>/g<group>_t<target>
DATA="$DATA_OUTPUT_DIR/$DATASET_NAME"
DM="/workspace/ZeroFoundry/pipelines/scene2data/runtime/utils/data_manager.sh"

# 组装容器内命令
DOCKER_CMD=(
    "source /opt/zero-foundry/bin/activate;"
    "export COLLECTION_CONFIG='$COLLECTION_CONFIG';"
    "export DATA_OUTPUT_DIR='$DATA_OUTPUT_DIR';"
    "export DATASET_NAME='$DATASET_NAME';"
    "export TARGET_TYPE='$TARGET_TYPE';"
    "export TASK_GROUPS_NUM=$TASK_GROUPS_NUM;"
)

# 只为组数达标的场景生成 records.json，与旧的交付语义一致
RECORD_SCENES=(
    "for scene_dir in $DATA/*; do"
    "  [ -d \"\$scene_dir\" ] || continue;"
    "  count=0;"
    "  for group in \"\$scene_dir\"/[0-9]*/; do [ -d \"\$group\" ] && count=\$((count + 1)); done;"
    "  [ \"\$count\" -ge $TASK_GROUPS_NUM ] || continue;"
    "  bash $DM record --scene_dir \"\$scene_dir\";"
    "done"
)

case "$CMD" in
    scan)
        DOCKER_CMD+=("bash $DM scan --dir $DATA -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE;")
        ;;
    record)
        DOCKER_CMD+=("${RECORD_SCENES[@]}")
        ;;
    all)
        DOCKER_CMD+=("bash $DM scan --dir $DATA -t $TASK_GROUPS_NUM --target-type $TARGET_TYPE;")
        DOCKER_CMD+=("${RECORD_SCENES[@]}")
        ;;
esac

docker exec -it "$CONTAINER_NAME" bash -c "${DOCKER_CMD[*]}"

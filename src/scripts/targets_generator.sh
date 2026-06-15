#!/bin/bash
# 目标点生成调度脚本
# 用法: bash targets_generator.sh <mode> <args...>

# 导航目标点
# - bash targets_generator.sh nav <task_groups_num> <targets_num> <scene_dir> <scene_plans_dir> <start_id>

# 探索目标点 (预留)
# - bash targets_generator.sh explore <args...>                                                

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../tools/targets_generator"

MODE="$1"
shift

case "$MODE" in
    nav)
        TASK_GROUPS_NUM="$1"
        TARGETS_NUM="$2"
        SCENE_DIR="$3"
        SCENE_PLANS_DIR="$4"
        START_ID="$5"

        python3 "$TOOLS_DIR/nav_targets_generator.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    explore)
        # 探索目标点 (预留)
        echo "explore 模式尚未实现！"
        exit 1
        ;;
    *)
        echo "未知模式: '$MODE' (支持: nav | explore)"
        exit 1
        ;;
esac

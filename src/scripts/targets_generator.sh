#!/bin/bash
# 目标点生成调度脚本
# 用法: bash targets_generator.sh <task_groups_num> <targets_num> <scene_dir> <scene_plans_dir> <start_id>

# 示例:
# - bash targets_generator.sh nav      <args...>    # 导航目标点
# - bash targets_generator.sh explore  <args...>    # 探索目标点 (预留)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../tools/targets_generator"

TASK_GROUPS_NUM="$1"
TARGETS_NUM="$2"
SCENE_DIR="$3"
SCENE_PLANS_DIR="$4"
START_ID="$5"

python3 "$TOOLS_DIR/nav_targets_generator.py" "$TASK_GROUPS_NUM" "$TARGETS_NUM" "$SCENE_DIR" "$SCENE_PLANS_DIR" "$START_ID"

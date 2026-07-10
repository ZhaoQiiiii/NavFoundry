#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../../tools/targets_generator"

MODE="$1"
TASK_GROUPS_NUM="$2"
TARGETS_NUM="$3"
SCENE_DIR="$4"
SCENE_PLANS_DIR="$5"
START_ID="$6"

case "$MODE" in
    object)
        python3 "$TOOLS_DIR/object_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    point)
        python3 "$TOOLS_DIR/point_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    tracking)
        python3 "$TOOLS_DIR/tracking_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    traverse)
        python3 "$TOOLS_DIR/traverse_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    orbit)
        python3 "$TOOLS_DIR/orbit_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    roaming)
        python3 "$TOOLS_DIR/roaming_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    aerobatic|aero)
        python3 "$TOOLS_DIR/aerobatic_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    pattern)
        python3 "$TOOLS_DIR/pattern_target.py" \
            --groups-num "$TASK_GROUPS_NUM" \
            --targets-num "$TARGETS_NUM" \
            --scene-path "$SCENE_DIR" \
            --tasks-path "$SCENE_PLANS_DIR" \
            --start-id "$START_ID"
        ;;
    *)
        echo "未知模式: '$MODE'"
        echo "支持: object | point | tracking | traverse | orbit | roaming | aerobatic(aero) | pattern"
        exit 1
        ;;
esac

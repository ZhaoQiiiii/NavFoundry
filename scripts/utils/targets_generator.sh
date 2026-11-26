#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../../runtime/tools/targets_generator"

MODE="$1"
TASK_GROUPS_NUM="$2"
TARGETS_NUM="$3"
SCENE_DIR="$4"
SCENE_PLANS_DIR="$5"
START_ID="$6"

python3 "$TOOLS_DIR/main.py" \
    --mode "$MODE" \
    --groups-num "$TASK_GROUPS_NUM" \
    --targets-num "$TARGETS_NUM" \
    --scene-path "$SCENE_DIR" \
    --tasks-path "$SCENE_PLANS_DIR" \
    --start-id "$START_ID"

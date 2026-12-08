#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
TOOLS_DIR="$TOOLS_ROOT/targets_generator"

TASK_GROUPS_NUM="$1"
TARGETS_NUM="$2"
SCENE_DIR="$3"
SCENE_PLANS_DIR="$4"
START_ID="$5"

EXCLUDE_ARGS=()
if [ -n "${TARGET_FAILURE_FILE:-}" ] && [ -s "$TARGET_FAILURE_FILE" ]; then
    EXCLUDE_ARGS=(--exclude-file "$TARGET_FAILURE_FILE")
fi

python3 "$TOOLS_DIR/main.py" \
    --groups-num "$TASK_GROUPS_NUM" \
    --targets-num "$TARGETS_NUM" \
    --scene-path "$SCENE_DIR" \
    --tasks-path "$SCENE_PLANS_DIR" \
    --start-id "$START_ID" \
    "${EXCLUDE_ARGS[@]}"

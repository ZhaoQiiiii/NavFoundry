#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi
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

START_ARGS=()
if [ -n "${TARGET_START_POSE:-}" ]; then
    read -r START_X START_Y START_Z START_YAW <<< "$TARGET_START_POSE"
    START_ARGS=(--start-pos "$START_X" "$START_Y" "$START_Z" \
                --start-yaw "$START_YAW")
fi

python3 "$TOOLS_DIR/main.py" \
    --groups-num "$TASK_GROUPS_NUM" \
    --targets-num "$TARGETS_NUM" \
    --scene-path "$SCENE_DIR" \
    --tasks-path "$SCENE_PLANS_DIR" \
    --start-id "$START_ID" \
    "${EXCLUDE_ARGS[@]}" \
    "${START_ARGS[@]}"

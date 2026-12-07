#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

SUPER_MESSAGE_PATH="$REPO_ROOT/pipelines/scene2data/vendor/SUPER/devel/lib/python3/dist-packages"
if [ -d "$SUPER_MESSAGE_PATH" ]; then
    export PYTHONPATH="$SUPER_MESSAGE_PATH${PYTHONPATH:+:$PYTHONPATH}"
fi

KEEP_ALIVE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --keep-alive)
            KEEP_ALIVE=true
            shift
            ;;
        *)
            break
            ;;
    esac
done

normalize_capture_flag() {
    case "${1:-True}" in
        1|true|True|TRUE|yes|Yes|YES|on|On|ON) printf '1' ;;
        *) printf '0' ;;
    esac
}
RECORD_COLOR="$(normalize_capture_flag "${ZW_RECORD_COLOR:-${RECORD_COLOR:-True}}")"
RECORD_DEPTH="$(normalize_capture_flag "${ZW_RECORD_DEPTH:-${RECORD_DEPTH:-True}}")"
if [ "$RECORD_COLOR" = "0" ] && [ "$RECORD_DEPTH" = "0" ]; then
    echo "错误: 彩色图和深度图不能同时关闭" >&2
    exit 2
fi
export ZW_RECORD_COLOR="$RECORD_COLOR"
export ZW_RECORD_DEPTH="$RECORD_DEPTH"
export ZW_CAPTURE_FPS="${ZW_CAPTURE_FPS:-${CAPTURE_FPS:-30}}"

SAVE_DIR="${1:-./temp/collect_data}"
mkdir -p "$SAVE_DIR"

LAST_NUM=0
for dir in "$SAVE_DIR"/*; do
    if [[ -d "$dir" ]]; then
        dir_num=${dir##*/}
        if [[ $dir_num =~ ^[0-9]+$ ]]; then
            if (( dir_num > LAST_NUM )); then
                LAST_NUM=$dir_num
            fi
        fi
    fi
done

NEW_NUM=$((LAST_NUM + 1))
OUTPUT_DIR="$SAVE_DIR/$NEW_NUM"
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "  无人机位置和图像记录脚本"
echo "=========================================="
echo "记录编号: $NEW_NUM"
echo "输出目录: $OUTPUT_DIR"
echo "等待目标点触发..."
echo "=========================================="

KEEP_ALIVE_FLAG=""
if [ "$KEEP_ALIVE" = true ]; then
    KEEP_ALIVE_FLAG="--keep-alive"
    echo "连续记录模式 (--keep-alive)"
fi

if [ -z "${ZW_WAM_RECORD:-}" ]; then
    if [ "${WAM_EXPORT_ENABLED:-False}" = "True" ]; then
        ZW_WAM_RECORD=1
    else
        ZW_WAM_RECORD=0
    fi
fi
export ZW_WAM_RECORD

if [ "$ZW_WAM_RECORD" = "1" ]; then
    export ZW_WAM_RECORD_METADATA="$("python3" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

config_path = os.environ.get("COLLECTION_CONFIG", "")
digest = ""
if config_path and Path(config_path).is_file():
    digest = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()

v_cmd_raw = os.environ.get("WAM_V_CMD_MPS", "")
v_cmd = None if v_cmd_raw in ("", "null") else float(v_cmd_raw)
phases = [
    int(part) for part in os.environ.get("WAM_EXPORT_PHASES", "1,2").split(",")
    if part.strip()
]
camera_raw = os.environ.get("ZW_WAM_CAMERA_JSON", "")
if camera_raw:
    try:
        camera = json.loads(camera_raw)
    except ValueError:
        camera = {"source": "invalid", "raw": camera_raw}
else:
    camera = {"source": "unconfigured"}

payload = {
    "record_identity": {
        "dataset": os.environ.get("DATASET_NAME", ""),
        "scene": os.environ.get("ZW_WAM_SCENE_NAME")
                 or os.environ.get("TARGET_SCENE_NAME", ""),
        "group_id": os.environ.get("ZW_WAM_GROUP_ID", ""),
        "cycle": os.environ.get("ZW_WAM_CYCLE", ""),
        "target_index": os.environ.get("ZW_WAM_TARGET_INDEX", ""),
        "target_type": os.environ.get("TARGET_TYPE", ""),
        "task_file": os.environ.get("TASK_FILE", ""),
    },
    "simulator": os.environ.get("ZW_WAM_SIMULATOR", "perfect_drone"),
    "renderer": os.environ.get("ZW_WAM_RENDERER", "gsplat"),
    "expert": os.environ.get("ZW_WAM_EXPERT", "super"),
    "config": {"path": config_path, "sha256": digest},
    "world_axes": {"x": "forward", "y": "left", "z": "up"},
    "body_axes": {"x": "forward", "y": "left", "z": "up"},
    "camera": camera,
    "clock": {"unit": "ns", "source": "ros"},
    "state_source": "odom:/super/sim/lidar_slam/odom",
    "goal_strategy": "task_goal_with_adjustments",
    "v_cmd_mps": v_cmd,
    "phases": phases,
}
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
)"
fi

python3 "$COLLECTION_ROOT/tools/data_collection/data_saver.py" \
    $KEEP_ALIVE_FLAG "$OUTPUT_DIR"
SAVER_RC=$?

FRAMES=0
RGB_FRAMES=0
DEPTH_FRAMES=0
HEIGHT=0
WIDTH=0
SAMPLE_VALID=0
if SUMMARY_OUTPUT="$(python3 \
    "$COLLECTION_ROOT/tools/data_collection/sample_summary.py" \
    --shell "$OUTPUT_DIR" 2>/dev/null)"; then
    eval "$SUMMARY_OUTPUT"
fi

WAM_RECORDING="$OUTPUT_DIR/recording.json"
WAM_CLOSED=0
if [ -f "$WAM_RECORDING" ] && grep -q '"closed": true' "$WAM_RECORDING"; then
    WAM_CLOSED=1
fi

STATUS="ok"
if [ "$SAVER_RC" -ne 0 ] || [ "$SAMPLE_VALID" != "1" ] || [ "$FRAMES" -lt 1 ]; then
    STATUS="failed"
fi
if [ "$RECORD_COLOR" = "1" ] && [ "$RGB_FRAMES" != "$FRAMES" ]; then
    STATUS="failed"
fi
if [ "$RECORD_DEPTH" = "1" ] && [ "$DEPTH_FRAMES" != "$FRAMES" ]; then
    STATUS="failed"
fi
if [ "$ZW_WAM_RECORD" = "1" ] && [ "$WAM_CLOSED" -ne 1 ]; then
    STATUS="failed"
fi

EXIT_CODE="$SAVER_RC"
if [ "$STATUS" = "failed" ] && [ "$EXIT_CODE" -eq 0 ]; then
    EXIT_CODE=2
fi

cat > "$OUTPUT_DIR/README.txt" << EOL
记录编号: $NEW_NUM
记录时间: $(date)
帧数: $FRAMES
彩色帧数: $RGB_FRAMES
深度帧数: $DEPTH_FRAMES
WAM recording: $ZW_WAM_RECORD (closed=$WAM_CLOSED)
EOL

JSON_DIR=$(printf '%s' "$OUTPUT_DIR" | sed 's/\\/\\\\/g; s/"/\\"/g')
RESULT_TMP="$OUTPUT_DIR/saver_result.json.tmp"
printf '{"status":"%s","output_dir":"%s","frames":%d,"rgb_frames":%d,"depth_frames":%d,"record_color":%d,"record_depth":%d,"wam_recording":%d,"wam_recording_closed":%d,"exit_code":%d}\n' \
    "$STATUS" "$JSON_DIR" "$FRAMES" "$RGB_FRAMES" "$DEPTH_FRAMES" \
    "$RECORD_COLOR" "$RECORD_DEPTH" "$ZW_WAM_RECORD" "$WAM_CLOSED" \
    "$EXIT_CODE" > "$RESULT_TMP"
mv "$RESULT_TMP" "$OUTPUT_DIR/saver_result.json"

echo "=========================================="
echo "位置和图像记录已完成!"
echo "记录编号: $NEW_NUM"
echo "数据目录: $OUTPUT_DIR"
echo "帧数: $FRAMES"
echo "彩色帧数: $RGB_FRAMES"
echo "深度帧数: $DEPTH_FRAMES"
echo "状态: $STATUS (exit $EXIT_CODE)"
echo "=========================================="

exit "$EXIT_CODE"

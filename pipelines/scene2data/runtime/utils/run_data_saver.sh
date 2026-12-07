#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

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

SAVE_DIR="${1:-./temp/collect_data}" # 设置数据保存路径（可通过参数传入）
mkdir -p "$SAVE_DIR"

LAST_NUM=0
for dir in "$SAVE_DIR"/*; do # 查找现有记录的最大编号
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

IMAGE_DIR="$OUTPUT_DIR/images"
mkdir -p "$IMAGE_DIR"

DATA_FILE="$OUTPUT_DIR/data.csv"


echo "=========================================="
echo "  无人机位置和图像记录脚本"
echo "=========================================="
echo "记录编号: $NEW_NUM"
echo "输出目录: $OUTPUT_DIR"
echo "图像保存: $IMAGE_DIR"
echo "数据文件: $DATA_FILE"
echo "等待目标点触发..."
echo "=========================================="


echo "启动位置和图像记录器..."
echo "等待接收目标点触发信号..."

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
    $KEEP_ALIVE_FLAG "$OUTPUT_DIR" "$IMAGE_DIR" "$DATA_FILE"
SAVER_RC=$?

WAM_RECORDING="$OUTPUT_DIR/recording.json"
WAM_CLOSED=0
if [ -f "$WAM_RECORDING" ] && grep -q '"closed": true' "$WAM_RECORDING"; then
    WAM_CLOSED=1
fi
if [ "$ZW_WAM_RECORD" = "1" ] && [ "$WAM_CLOSED" -ne 1 ]; then
    echo "警告: WAM recording 未关闭: $WAM_RECORDING" >&2
fi

DEPTH_DIR="$(dirname "$IMAGE_DIR")/depth_images"
VIDEO_FILE="$(dirname "$IMAGE_DIR")/videos/camera0.mp4"
IMAGE_COUNT=$(find "$IMAGE_DIR/front" -maxdepth 1 -type f -name '*.jpg' 2>/dev/null | wc -l)
DEPTH_COUNT=$(find "$DEPTH_DIR/front" -maxdepth 1 -type f -name '*.png' 2>/dev/null | wc -l)
DATA_ROWS=0
[ -f "$DATA_FILE" ] && DATA_ROWS=$(( $(wc -l < "$DATA_FILE") - 1 ))
VIDEO_BYTES=0
[ -f "$VIDEO_FILE" ] && VIDEO_BYTES=$(stat -c %s "$VIDEO_FILE" 2>/dev/null || echo 0)

STATUS="ok"
EXIT_CODE="$SAVER_RC"
if [ "$SAVER_RC" -ne 0 ] || [ "$IMAGE_COUNT" -lt 1 ] || [ "$DEPTH_COUNT" -lt 1 ] || \
   [ "$DATA_ROWS" -lt 1 ] || [ "$VIDEO_BYTES" -le 0 ]; then
    STATUS="failed"
    if [ "$EXIT_CODE" -eq 0 ]; then
        EXIT_CODE=2
    fi
fi

JSON_DIR=$(printf '%s' "$OUTPUT_DIR" | sed 's/\\/\\\\/g; s/"/\\"/g')
printf '{"status":"%s","output_dir":"%s","images":%d,"depth_images":%d,"data_rows":%d,"video_bytes":%d,"exit_code":%d,"wam_recording":%d,"wam_recording_closed":%d}\n' \
    "$STATUS" "$JSON_DIR" "$IMAGE_COUNT" "$DEPTH_COUNT" "$DATA_ROWS" "$VIDEO_BYTES" "$SAVER_RC" "$ZW_WAM_RECORD" "$WAM_CLOSED" \
    > "$OUTPUT_DIR/saver_result.json"


echo "=========================================="
echo "位置和图像记录已完成!"
echo "记录编号: $NEW_NUM"
echo "数据目录: $OUTPUT_DIR"
echo "图像数量: $IMAGE_COUNT"
echo "深度图像数量: $DEPTH_COUNT"
echo "记录行数: $DATA_ROWS"
echo "视频大小: $VIDEO_BYTES"
echo "状态: $STATUS (exit $EXIT_CODE)"
echo "=========================================="

cat > "$OUTPUT_DIR/README.txt" << EOL
记录编号: $NEW_NUM
记录时间: $(date)
EOL

echo "已创建README文件: $OUTPUT_DIR/README.txt"

exit "$EXIT_CODE"

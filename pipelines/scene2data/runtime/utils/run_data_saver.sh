#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

normalize_capture_flag() {
    case "${1:-True}" in
        1|true|True|TRUE|yes|Yes|YES|on|On|ON) printf '1' ;;
        *) printf '0' ;;
    esac
}
RECORD_COLOR="$(normalize_capture_flag "${RECORD_COLOR:-True}")"
RECORD_DEPTH="$(normalize_capture_flag "${RECORD_DEPTH:-True}")"
if [ "$RECORD_DEPTH" != "1" ]; then
    echo "错误: RECORD_DEPTH 必须为 True/true/1（深度是必需数据）" >&2
    exit 2
fi
export RECORD_COLOR="$RECORD_COLOR"
export RECORD_DEPTH="$RECORD_DEPTH"
export CAPTURE_FPS="${CAPTURE_FPS:-30}"
export DEPTH_WIDTH="${DEPTH_WIDTH:-640}"
export DEPTH_HEIGHT="${DEPTH_HEIGHT:-480}"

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

python3 "$COLLECTION_ROOT/tools/data_collection/data_saver.py" "$OUTPUT_DIR"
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

STATUS="ok"
if [ "$SAVER_RC" -ne 0 ] || [ "$SAMPLE_VALID" != "1" ] || [ "$FRAMES" -lt 1 ]; then
    STATUS="failed"
fi
if [ "$RECORD_COLOR" = "1" ] && [ "$RGB_FRAMES" != "$FRAMES" ]; then
    STATUS="failed"
fi
if [ "$DEPTH_FRAMES" != "$FRAMES" ]; then
    STATUS="failed"
fi

EXIT_CODE="$SAVER_RC"
if [ "$STATUS" = "failed" ] && [ "$EXIT_CODE" -eq 0 ]; then
    EXIT_CODE=2
fi

# 显式导出给 record 写入器：普通 shell 局部变量不会进入 os.environ。
export RECORD_STATUS="$STATUS"
export RECORD_FRAMES="$FRAMES"
export RECORD_RGB_FRAMES="$RGB_FRAMES"
export RECORD_DEPTH_FRAMES="$DEPTH_FRAMES"
export RECORD_COLOR_FLAG="$RECORD_COLOR"
export RECORD_DEPTH_FLAG="$RECORD_DEPTH"
export RECORD_EXIT_CODE="$EXIT_CODE"
export COLLECTION_GROUP_ID="${COLLECTION_GROUP_ID:-}"
export COLLECTION_TARGET_INDEX="${COLLECTION_TARGET_INDEX:-}"
export COLLECTION_RENDERER="${COLLECTION_RENDERER:-gsplat}"
export COLLECTION_SIMULATOR="${COLLECTION_SIMULATOR:-perfect_drone}"
export V_CMD_MPS="${V_CMD_MPS:-}"

python3 - "$OUTPUT_DIR" <<'PY'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

output_dir = Path(sys.argv[1])
target_raw = os.environ.get("COLLECTION_TARGET_INDEX", "")
if not target_raw.isdigit() or int(target_raw) < 1:
    raise SystemExit(
        "invalid COLLECTION_TARGET_INDEX: %s" % target_raw)
target_index = int(target_raw)

config_path = os.environ.get("COLLECTION_CONFIG", "")
digest = ""
if config_path and Path(config_path).is_file():
    digest = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()

v_cmd_raw = os.environ.get("V_CMD_MPS", "")
v_cmd_mps = None if v_cmd_raw in ("", "null") else float(v_cmd_raw)
meta_path = output_dir / "meta.json"
meta = {}
if meta_path.is_file():
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
dataset = os.environ.get("DATASET_NAME", "")
scene = os.environ.get("TARGET_SCENE_NAME", "")
parts = [part for part in (dataset, scene) if part]
coordinate_domain = meta.get("coordinate_domain") or (
    "scene:" + ("/".join(parts) if parts else output_dir.name))
files = {}
for name in ("depth.npy", "trajectory.npz", "timestamps.npy",
             "meta.json", "rgb.npy"):
    path = output_dir / name
    if path.is_file():
        files[name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

group_raw = os.environ.get("COLLECTION_GROUP_ID", "")
if group_raw.isdigit():
    group = int(group_raw)
    sequence_id = "g%03d_t%03d" % (group, target_index)
else:
    sequence_id = "target_%03d" % target_index

payload = {
    "schema": "zero-foundry/sequence",
    "status": os.environ["RECORD_STATUS"],
    "producer": "scene2data",
    "sequence_id": sequence_id,
    "coordinate_domain": coordinate_domain,
    "dataset": dataset,
    "scene": scene,
    "group_id": group_raw,
    "target_index": target_index,
    "target_type": os.environ.get("TARGET_TYPE", ""),
    "v_cmd_mps": v_cmd_mps,
    "config": {"path": config_path, "sha256": digest},
    "renderer": os.environ.get("COLLECTION_RENDERER", "gsplat"),
    "simulator": os.environ.get("COLLECTION_SIMULATOR", "perfect_drone"),
    "created_at_ns": time.time_ns(),
    "frames": int(os.environ["RECORD_FRAMES"]),
    "rgb_frames": int(os.environ["RECORD_RGB_FRAMES"]),
    "depth_frames": int(os.environ["RECORD_DEPTH_FRAMES"]),
    "record_color": os.environ["RECORD_COLOR_FLAG"] == "1",
    "record_depth": os.environ["RECORD_DEPTH_FLAG"] == "1",
    "exit_code": int(os.environ["RECORD_EXIT_CODE"]),
    "files": files,
}

tmp = output_dir / "record.json.tmp"
with tmp.open("w", encoding="utf-8") as handle:
    json.dump(payload, handle, sort_keys=True, allow_nan=False, indent=2)
    handle.write("\n")
os.replace(tmp, output_dir / "record.json")
PY
RECORD_RC=$?
if [ "$RECORD_RC" -ne 0 ]; then
    echo "错误: 写入 record.json 失败" >&2
    exit 3
fi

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

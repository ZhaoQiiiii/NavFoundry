#!/bin/bash
# 独立的 WAM 训练包导出/重试入口。采集结束后也会自动调用。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_FILE=""
SOURCE=""
OUTPUT=""

usage() {
    cat >&2 <<'EOF'
用法: build_wam_dataset.sh --source <archived_root> [--config <yaml>] [--output <export_dir>]

  --source   已归档的采集记录根目录（包含已发布的 recording.json）
  --config   scene2data YAML；默认 $COLLECTION_CONFIG
  --output   训练包根目录；默认 <data_output_dir>/wam
EOF
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --config) CONFIG_FILE="${2:?missing value for --config}"; shift 2 ;;
        --source) SOURCE="${2:?missing value for --source}"; shift 2 ;;
        --output) OUTPUT="${2:?missing value for --output}"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "错误: 未知参数 $1" >&2; usage ;;
    esac
done

[ -n "$SOURCE" ] || usage

if [ -n "$CONFIG_FILE" ]; then
    CONFIG_FILE="$(realpath "$CONFIG_FILE" 2>/dev/null)" || {
        echo "错误: 配置文件不存在: $CONFIG_FILE" >&2
        exit 2
    }
    export COLLECTION_CONFIG="$CONFIG_FILE"
fi

source "$SCRIPT_DIR/../../config.sh"

SOURCE="$(realpath "$SOURCE" 2>/dev/null)" || {
    echo "错误: source 目录不存在: $SOURCE" >&2
    exit 2
}
if [ ! -d "$SOURCE" ]; then
    echo "错误: source 不是目录: $SOURCE" >&2
    exit 2
fi

if [ -z "$OUTPUT" ]; then
    if [ -n "${WAM_EXPORT_OUTPUT_DIR:-}" ]; then
        OUTPUT="$WAM_EXPORT_OUTPUT_DIR"
    else
        OUTPUT="$DATA_OUTPUT_DIR/wam"
    fi
fi
mkdir -p "$OUTPUT"

if [ "${WAM_EXPORT_ENABLED:-True}" != "True" ]; then
    printf '{"raw_collection_status":"ok","export_status":"disabled","phase1_samples":0,"phase2_samples":0,"reasons":{} }\n'
    exit 0
fi

WAM_CONFIG_JSON="$("$COLLECTION_PYTHON_BIN" - <<'PY'
import json
import os

v_cmd_raw = os.environ.get("WAM_V_CMD_MPS", "")
v_cmd = None if v_cmd_raw in ("", "null") else float(v_cmd_raw)
pitch_raw = os.environ.get("WAM_CAMERA_PITCH_DEG", "")
pitch = None if pitch_raw in ("", "null") else float(pitch_raw)
phases = [
    int(part) for part in os.environ.get("WAM_EXPORT_PHASES", "1,2").split(",")
    if part.strip()
]
print(json.dumps({
    "phases": phases, "v_cmd_mps": v_cmd, "camera_pitch_deg": pitch,
}))
PY
)" || exit 2

PYTHONPATH="$TOOLS_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$COLLECTION_PYTHON_BIN" -m wam_dataset.build \
    --source "$SOURCE" --output "$OUTPUT" --config-json "$WAM_CONFIG_JSON"
exit $?

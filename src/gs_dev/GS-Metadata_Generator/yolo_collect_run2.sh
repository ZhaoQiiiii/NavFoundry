#!/bin/bash

# Paths
COLMAP_DIR="$1"
OUTPUT_DIR="$2"
LOGS_DIR="$3"

IMAGES_DIR="$COLMAP_DIR/images"  # 使用 Friendly-Splat 时必须指定为 colmap/images
OUTPUT_JSON="$OUTPUT_DIR/yolo_labels.json"

# YOLO Models
# YOLO_MODEL="yoloe-26n-seg-pf.pt"
# YOLO_MODEL="yoloe-26s-seg-pf.pt"
# YOLO_MODEL="yoloe-26m-seg-pf.pt"
# YOLO_MODEL="yoloe-26l-seg-pf.pt"
YOLO_MODEL="yoloe-26x-seg-pf.pt"

# Log
LOG_DIR="$LOGS_DIR/yolo_collect"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


# Launch
echo -e "🚀 Launching YOLO Labels Collection..."

python yolo_collect2.py \
    --images-dir "$IMAGES_DIR" \
    --yolo-model "$YOLO_MODEL" \
    --output-json "$OUTPUT_JSON" \
    --conf 0.5

echo -e "\n✨ Done! All labels mapping saved to: $OUTPUT_JSON"
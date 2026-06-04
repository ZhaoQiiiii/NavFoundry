#!/bin/bash

# Dataset & Output Paths
DATASET_DIR="$1"
OUTPUTS_DIR="$2"

IMAGES_DIR="$DATASET_DIR/colmap/images"  # 使用 Friendly-Splat 时必须指定为 colmap/images
OUTPUT_TXT="$OUTPUTS_DIR/yolo_labels.txt"

# YOLO Models Paths
# YOLO_MODEL="$HOME/projects/GSSIMV1/src/GS-Metadata_Generator/yoloe-26n-seg-pf.pt"
# YOLO_MODEL="$HOME/projects/GSSIMV1/src/GS-Metadata_Generator/yoloe-26s-seg-pf.pt"
# YOLO_MODEL="$HOME/projects/GSSIMV1/src/GS-Metadata_Generator/yoloe-26m-seg-pf.pt"
# YOLO_MODEL="$HOME/projects/GSSIMV1/src/GS-Metadata_Generator/yoloe-26l-seg-pf.pt"
YOLO_MODEL="$HOME/projects/GSSIMV1/src/GS-Metadata_Generator/yoloe-26x-seg-pf.pt"

# Logs
LOGS_DIR=$DATASET_DIR/logs/yolo_collect
mkdir -p "$LOGS_DIR"
LOG_FILE="$LOGS_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


# Launch
echo -e "🚀 Launching YOLO Label Collection..."

python yolo_collect.py \
    --images-dir "$IMAGES_DIR" \
    --yolo-model "$YOLO_MODEL" \
    --output-txt "$OUTPUT_TXT" \
    --conf 0.5

echo -e "\n✨ Done! All labels saved to: $OUTPUT_TXT"
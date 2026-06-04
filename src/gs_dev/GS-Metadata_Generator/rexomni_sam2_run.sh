#!/bin/bash

# Dataset & Outputs Paths
COLMAP_DIR="$1"
OUTPUT_DIR="$2"
LOGS_DIR="$3"

IMAGES_DIR="$COLMAP_DIR/images"  # 使用 Friendly-Splat 时必须指定为 colmap/images
VIS_DIR="$COLMAP_DIR/sam/vis"
SUB_MASKS_DIR="$COLMAP_DIR/sam/sub"
MERGED_MASKS_DIR="$COLMAP_DIR/sam/mask"


# Rex-Omni & SAM2 Models Paths
REX_OMNI_DIR="$HOME/repos/Rex-Omni"
REX_MODEL="IDEA-Research/Rex-Omni"
SAM2_MODEL="$HOME/repos/sam2/checkpoints/sam2.1_hiera_large.pt" 
SAM2_CONFIG="configs/sam2.1/sam2.1_hiera_l.yaml"


# Categories for Rex-Omni
YOLO_LABELS_JSON="$OUTPUT_DIR/yolo_labels.json"
if [ ! -f "$YOLO_LABELS_JSON" ]; then
    echo "错误: 找不到标签文件 $YOLO_LABELS_JSON"
    exit 1
fi


# Logs
LOG_DIR="$LOGS_DIR/rexomni_sam2"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


# Launch
echo -e "🚀 Launching Rex-Omni & SAM2 workflow..."

cd "$REX_OMNI_DIR" || exit 1
python applications/rexomni_sam2.py \
    --images-dir "$IMAGES_DIR" \
    --labels-json "$YOLO_LABELS_JSON" \
    --rex-model "$REX_MODEL" \
    --sam2-checkpoint "$SAM2_MODEL" \
    --sam2-config "$SAM2_CONFIG" \
    --backend transformers \
    --vis-dir "$VIS_DIR" \
    --masks-dir "$SUB_MASKS_DIR" \
    --merged-masks-dir "$MERGED_MASKS_DIR"

echo -e "\n✨ Done! All outputs saved to: $OUTPUT_DIR"
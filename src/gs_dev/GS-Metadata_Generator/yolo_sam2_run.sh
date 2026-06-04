#!/bin/bash

# Paths
COLMAP_DIR="$1"
OUTPUT_DIR="$2"
YOLO_MODEL="$3"
SAM2_MODEL="$4"
SAM2_CONFIG="$5"

IMAGES_DIR="$COLMAP_DIR/images"  # 使用 Friendly-Splat 时必须指定为 colmap/images
VIS_DIR="$COLMAP_DIR/sam/vis"
SUB_MASKS_DIR="$COLMAP_DIR/sam/sub"
MERGED_MASKS_DIR="$COLMAP_DIR/sam/mask"


# # YOLO & SAM2 Model
# YOLO_MODEL="yoloe-26x-seg-pf.pt"
# SAM2_MODEL="$HOME/repos/sam2/checkpoints/sam2.1_hiera_large.pt" 
# SAM2_CONFIG="configs/sam2.1/sam2.1_hiera_l.yaml"


# Log
# LOG_DIR=$LOGS_DIR/yolo_sam2
# mkdir -p "$LOG_DIR"
# LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
# exec > >(tee -a "$LOG_FILE") 2>&1


echo -e "🚀 Launching YOLO & SAM2 workflow..."

python yolo_sam2.py \
    --images-dir "$IMAGES_DIR" \
    --yolo-model "$YOLO_MODEL" \
    --sam2-checkpoint "$SAM2_MODEL" \
    --sam2-config "$SAM2_CONFIG" \
    --vis-dir "$VIS_DIR" \
    --masks-dir "$SUB_MASKS_DIR" \
    --merged-masks-dir "$MERGED_MASKS_DIR" \
    --conf 0.5

echo -e "\n✨ Done! All outputs saved to: $OUTPUTS_DIR"
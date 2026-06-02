#!/bin/bash

# Paths
DATASET_DIR="$1"
MASK_MODE="$2"
COLMAP_DIR="$DATASET_DIR/colmap"
MASK_DIR="$COLMAP_DIR/sam/mask"
SUB_MASK_DIR="$COLMAP_DIR/sam/sub"
LOGS_DIR="$DATASET_DIR/logs"


# CropFormer
CROPFORMER_DIR="../FriendlySplat/Entity/Entityv2/CropFormer"
# YOLO_MODEL_MATCHING="yoloe-26n-seg-pf.pt"
# YOLO_MODEL_MATCHING="yoloe-26s-seg-pf.pt"
# YOLO_MODEL_MATCHING="yoloe-26m-seg-pf.pt"
# YOLO_MODEL_MATCHING="yoloe-26l-seg-pf.pt"
YOLO_MODEL_MATCHING="yoloe-26x-seg-pf.pt"


# YOLO_SAM2
YOLO_MODEL="yoloe-26x-seg-pf.pt"
SAM2_MODEL="$HOME/repos/sam2/checkpoints/sam2.1_hiera_large.pt" 
SAM2_CONFIG="configs/sam2.1/sam2.1_hiera_l.yaml"


# Logs
LOG_DIR=$LOGS_DIR/masks_generator
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


if [ "$MASK_MODE" != "CropFormer" ] && [ "$MASK_MODE" != "YOLO_SAM2" ]; then
    echo -e "MASK_MODE 无效: $MASK_MODE. 请设置为 "CropFormer" 或 "YOLO_SAM2"."
    exit 1
fi



if [ "$MASK_MODE" == "CropFormer" ]; then
    echo -e "[生成 Masks (CropFormer)]"

    if [ -d "$MASK_DIR" ] && [ "$(ls -A "$MASK_DIR" 2>/dev/null)" ]; then
        echo -e "  -> Masks ($MASK_DIR) 已存在，跳过 CropFormer 分割"
    else
        echo -e "  -> 进行 CropFormer 分割..."
        pushd "$CROPFORMER_DIR" > /dev/null
        export PYTHONPATH=$PYTHONPATH:.
        bash run_segmentation.sh "$COLMAP_DIR"
        popd > /dev/null
    fi

    if [ -d "$SUB_MASK_DIR" ] && [ "$(ls -A "$SUB_MASK_DIR" 2>/dev/null)" ]; then
        echo -e "  -> Sub Masks ($SUB_MASK_DIR) 已存在，跳过 YOLO 匹配"
    else
        echo -e "  -> 进行 YOLO 匹配..."
        python3 cropformer_yolo_matching.py \
            --images-dir "$COLMAP_DIR/images" \
            --yolo-model "$YOLO_MODEL_MATCHING" \
            --masks-dir "$MASK_DIR" \
            --output-sub-dir "$SUB_MASK_DIR"
    fi

elif [ "$MASK_MODE" == "YOLO_SAM2" ]; then
    echo -e "[生成 Masks (YOLO & SAM2)]"

    if [ -d "$MASK_DIR" ] && [ "$(ls -A "$MASK_DIR" 2>/dev/null)" ] && \
       [ -d "$SUB_MASK_DIR" ] && [ "$(ls -A "$SUB_MASK_DIR" 2>/dev/null)" ]; then
        echo -e "  -> Masks ($MASK_DIR) 和 Sub Masks ($SUB_MASK_DIR) 均已存在，跳过 YOLO & SAM2 工作流"
    else
        echo -e "  -> 进行 YOLO & SAM2 工作流..."
        bash yolo_sam2_run.sh "$COLMAP_DIR" "$MASK_DIR" "$YOLO_MODEL" "$SAM2_MODEL" "$SAM2_CONFIG"
    fi
fi

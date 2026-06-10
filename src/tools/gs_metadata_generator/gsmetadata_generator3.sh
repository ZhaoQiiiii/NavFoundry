#!/bin/bash

DATASET_DIR="$HOME/projects/GSSIMV1/datasets/360_v2/room"

COLMAP_DIR="$DATASET_DIR/colmap"
OUTPUT_DIR="$DATASET_DIR/output"
LOGS_DIR="$DATASET_DIR/logs"

SAM_MASKS_DIR="$COLMAP_DIR/sam"
SUB_MASKS_DIR="$SAM_MASKS_DIR/sub"


# echo -e "\n=========================================================="
# echo -e "1. 训练 3DGS 模型 (HLOC + MoGe + Training Tricks)"
# echo -e "=========================================================="
# bash friendly_splat_training.sh "$COLMAP_DIR" "$OUTPUT_DIR" "$LOGS_DIR"


# echo -e "=========================================================="
# echo -e "2. 收集 Labels Text (YOLO Prompt-Free) "
# echo -e "=========================================================="
# bash yolo_collect_run2.sh "$COLMAP_DIR" "$OUTPUT_DIR" "$LOGS_DIR"


# echo -e "=========================================================="
# echo -e "3. 生成 Masks (Rex-Omni & SAM2) "
# echo -e "=========================================================="
# bash rexomni_sam2_run.sh "$COLMAP_DIR" "$OUTPUT_DIR" "$LOGS_DIR"


# echo -e "\n=========================================================="
# echo -e "4. 推理 3DGS 模型 (TSDF-Fusion + InstaScene)"
# echo -e "=========================================================="
# bash friendly_splat_inference.sh "$COLMAP_DIR" "$OUTPUT_DIR" "$LOGS_DIR"


echo -e "\n=========================================================="
echo -e "5. 提取 Labels JSON"
echo -e "=========================================================="
python extract_gsjson.py \
    --dataset_dir $DATASET_DIR \
    --sub_masks_dir $SUB_MASKS_DIR \
    --output_dir $OUTPUT_DIR


echo -e "\n=========================================================="
echo -e "6. 可视化 3DGS & 3D BBox"
echo -e "=========================================================="    
bash view_scene.sh "$DATASET_DIR"
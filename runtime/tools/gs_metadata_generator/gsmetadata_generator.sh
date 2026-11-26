#!/bin/bash

# Dataset Dir
# - Dir Format: DATASET_DIR/raw_images/xxx.jpg
# DATASET_DIR="$HOME/projects/GSSIMV1/datasets/360_v2/room"
DATASET_DIR="$HOME/projects/GSSIMV1/datasets/360_v2/roomv1"

# Mask Mode
# - CropFormer：适用于通用场景自由分割，可以提供较为准确的 Masks，但是无法对特殊场景中的特定物体进行定向分割
# - YOLO_SAM2：适用于特定物体定向分割，通过微调 YOLO 模型可以精确生成指定物体的 Masks，但是对通用场景的自由分割效果不如 CropFormer
MASK_MODE="CropFormer"


# echo -e "\n======================================================================="
# echo -e "1. 训练 3DGS 模型 (HLOC + MoGe + 3DGS Training Tricks)"
# echo -e "======================================================================="
# bash friendly_splat_training.sh "$DATASET_DIR"


echo -e "\n======================================================================="
echo -e "2. 生成 Masks (CropFormer / YOLO & SAM2)"
echo -e "======================================================================="
bash masks_generator.sh "$DATASET_DIR" "$MASK_MODE"


echo -e "\n======================================================================="
echo -e "3. 推理 3DGS 模型 (TSDF-Fusion + InstaScene)"
echo -e "======================================================================="
bash friendly_splat_inference.sh "$DATASET_DIR"


echo -e "\n======================================================================="
echo -e "4. 提取 Labels JSON (Rule-based)"
echo -e "======================================================================="
bash extract_gsjson_run.sh "$DATASET_DIR"


echo -e "\n======================================================================="
echo -e "5. 可视化 3DGS & 3D BBox"
echo -e "======================================================================="    
bash view_scene.sh "$DATASET_DIR"
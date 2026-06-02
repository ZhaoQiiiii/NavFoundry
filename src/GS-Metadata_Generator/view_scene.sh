#!/bin/bash

DATASET_DIR="$1"
PLY_FILE="$DATASET_DIR/aligned_output/ply/aligned_splats_step030000.ply"
SPLAT_FILE="$DATASET_DIR/aligned_output/ply/aligned_splats_step030000.splat"
LABELS_JSON_FILE="$DATASET_DIR/output/labels.json"
# LABELS_JSON_FILE="$DATASET_DIR/output/labels_knn.json"

# 将 PLY 转换为 SPLAT
python3 convert_splat.py $PLY_FILE $SPLAT_FILE

# 启动可视化服务器
python3 run_server.py \
  --ply $SPLAT_FILE \
  --json $LABELS_JSON_FILE \
  --port 9000
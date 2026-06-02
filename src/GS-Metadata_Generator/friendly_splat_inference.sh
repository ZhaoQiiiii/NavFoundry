#!/bin/bash

cd ../FriendlySplat

# Paths
DATASET_DIR="$1"
COLMAP_DIR="$DATASET_DIR/colmap"
OUTPUT_DIR="$DATASET_DIR/output"
LOGS_DIR="$DATASET_DIR/logs"


# Logs
LOG_DIR=$LOGS_DIR/fs_inference
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


echo -e "[STEP1: 提取 Mesh]"
python tools/mesh/tsdf_mesh_from_ply.py \
    --ply_path $OUTPUT_DIR/ply/splats_step030000.ply \
    --data_dir $COLMAP_DIR \
    --output_dir $OUTPUT_DIR/mesh \
    --device cuda:0 \
    --voxel_length 0.02 \
    --sdf_trunc 0.06 \
    --render_factor 2 \
    --interval 2 \
    --post_process_clusters 1

echo -e "\n[STEP2: 聚类 3DGS 点云]"
python tools/segment/instascene_gauscluster.py \
  --ply-paths $OUTPUT_DIR/ply/splats_step030000.ply \
  --data-dir $COLMAP_DIR \
  --device cuda \
  --use-gpu-dbscan
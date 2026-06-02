#!/bin/bash

cd ../FriendlySplat

# Paths
DATASET_DIR="$1"

RAW_IMAGES_DIR="$DATASET_DIR/raw_images"
COLMAP_DIR="$DATASET_DIR/colmap"
OUTPUT_DIR="$DATASET_DIR/output"
LOGS_DIR="$DATASET_DIR/logs"


# Logs
LOG_DIR=$LOGS_DIR/fs_training
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1


echo -e "[STEP1: 生成 COLMAP Data]"
python tools/sfm/run_hloc_sfm.py \
  --input-image-dir $RAW_IMAGES_DIR \
  --output-dir $COLMAP_DIR \
  --camera-model OPENCV \
  --matching-method sequential \
  --feature-type superpoint_aachen \
  --matcher-type superpoint+lightglue \
  --retrieval-type megaloc \
  --use-single-camera-mode True \
  --overwrite
  
# --matching-method sequential \
# --matching-method exhaustive \


echo -e "\n[STEP2: 生成 Depth & Normal Priors]"
python tools/geometry_prior/moge_infer.py \
  --data-dir $COLMAP_DIR \
  --factor 1 \
  --model-id Ruicheng/moge-2-vitl-normal \
  --out-normal-dir moge_normal \
  --out-depth-dir moge_depth \
  --align-depth-with-colmap \
  --save-depth \
  --remove-depth-edge \
  --verbose


# echo -e "\n[STEP3: 训练 3DGS Model]"
python friendly_splat/train_app.py \
  --io.data-dir $COLMAP_DIR \
  --io.result-dir $OUTPUT_DIR \
  --io.device cuda:0 \
  --io.export-splats \
  --io.export-format ply \
  --io.save-ckpt \
  --data.depth-dir-name moge_depth \
  --data.normal-dir-name moge_normal \
  --data.data-factor 1 \
  --data.preload none \
  --postprocess.use-bilateral-grid \
  --optim.visible-adam \
  --strategy.impl improved \
  --strategy.densification-budget 1000000 \
  --viewer.disable-viewer

# echo -e "\n[STEP3: 训练 3DGS Model]"
# python friendly_splat/train_app.py \
#   --io.data-dir $COLMAP_DIR \
#   --io.result-dir $OUTPUT_DIR \
#   --io.device cuda:0 \
#   --io.export-splats \
#   --io.export-format ply \
#   --io.save-ckpt \
#   --data.depth-dir-name moge_depth \
#   --data.normal-dir-name moge_normal \
#   --data.data-factor 1 \
#   --data.preload none \
#   --postprocess.use-bilateral-grid \
#   --optim.visible-adam \
#   --optim.antialiased \
#   --strategy.impl improved \
#   --strategy.densification-budget 1500000 \
#   --strategy.prune-opa 0.01 \
#   --reg.flat-reg-weight 0.001 \
#   --reg.scale-ratio-reg-weight 0.01 \
#   --reg.opacity-reg-weight 0.01 \
#   --pose.pose-opt \
#   --gns.gns-enable \
#   --gns.final-budget 800000 \
#   --viewer.disable-viewer

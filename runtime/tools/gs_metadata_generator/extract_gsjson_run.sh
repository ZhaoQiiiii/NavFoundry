#!/bin/bash

# Paths
DATASET_DIR="$1"
COLMAP_DIR="$DATASET_DIR/colmap"
OUTPUT_DIR="$DATASET_DIR/output"
LOGS_DIR="$DATASET_DIR/logs"

# Log
LOG_DIR=$LOGS_DIR/extract_gsjson
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$LOG_FILE") 2>&1

# Launch
python3 extract_gsjson.py --colmap_dir "$COLMAP_DIR" --output_dir "$OUTPUT_DIR"
# python3 extract_gsjson.py --colmap_dir "$COLMAP_DIR" --output_dir "$OUTPUT_DIR" --use_knn
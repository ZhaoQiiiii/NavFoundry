#!/bin/bash

DEFAULT_DIR=""
DATASET_DIR="${1:-$DEFAULT_DIR}"
MAX_JOBS="${2:-4}"

if [ -z "$DATASET_DIR" ]; then
    echo "用法: bash decompress.sh <数据集目录> [并行数]"
    echo "  并行数默认: 4"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: 目录不存在: $DATASET_DIR"
    exit 1
fi

RUNNING=0

for SCENE_DIR in "$DATASET_DIR"/*/; do
    [ -d "$SCENE_DIR" ] || continue

    SCENE_NAME=$(basename "$SCENE_DIR")
    COMPRESSED_FILE="$SCENE_DIR/3dgs_compressed.ply"
    PLY_FILE="$SCENE_DIR/3dgs.ply"

    if [ ! -f "$COMPRESSED_FILE" ]; then
        echo "[$SCENE_NAME] 解压: 跳过 (无 3dgs_compressed.ply)"
        continue
    fi

    if [ -f "$PLY_FILE" ]; then
        echo "[$SCENE_NAME] 解压: 跳过 (已处理)"
        continue
    fi

    # 控制并发数
    while [ $RUNNING -ge $MAX_JOBS ]; do
        wait -n 2>/dev/null || true
        RUNNING=$((RUNNING - 1))
    done

    (
        if docker run --rm \
            --gpus all \
            -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
            --user "$(id -u):$(id -g)" \
            -v "$(realpath "$SCENE_DIR"):/workspace" \
            splat-transform \
            /workspace/3dgs_compressed.ply \
            /workspace/3dgs.ply &>/dev/null; then
            echo "[$SCENE_NAME] 解压: 完成 ($(ls -lh "$PLY_FILE" | awk '{print $5}'))"
        else
            echo "[$SCENE_NAME] 解压: 失败"
            rm -f "$PLY_FILE"
        fi
    ) &

    RUNNING=$((RUNNING + 1))
done

wait

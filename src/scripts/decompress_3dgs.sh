#!/bin/bash
# 遍历数据集目录，并发解压 3dgs_compressed.ply -> 3dgs.ply
# 用法: bash decompress_3dgs.sh <数据集目录> [并行数]

DEFAULT_DIR=""
DATASET_DIR="${1:-$DEFAULT_DIR}"
MAX_JOBS="${2:-4}"

if [ -z "$DATASET_DIR" ]; then
    echo "用法: bash decompress_3dgs.sh <数据集目录> [并行数]"
    echo "  并行数默认: 4"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: 目录不存在: $DATASET_DIR"
    exit 1
fi

if ! docker image inspect splat-transform &>/dev/null; then
    echo "错误: splat-transform 镜像不存在，请先构建！"
    exit 1
fi

RUNNING=0

for SCENE_DIR in "$DATASET_DIR"/*/; do
    [ -d "$SCENE_DIR" ] || continue

    SCENE_NAME=$(basename "$SCENE_DIR")
    COMPRESSED_FILE="$SCENE_DIR/3dgs_compressed.ply"
    PLY_FILE="$SCENE_DIR/3dgs.ply"

    if [ ! -f "$COMPRESSED_FILE" ]; then
        echo "[跳过] $SCENE_NAME — 无 3dgs_compressed.ply"
        continue
    fi

    if [ -f "$PLY_FILE" ]; then
        echo "[跳过] $SCENE_NAME — 3dgs.ply 已存在"
        continue
    fi

    # 控制并发数
    while [ $RUNNING -ge $MAX_JOBS ]; do
        wait -n 2>/dev/null || true
        RUNNING=$((RUNNING - 1))
    done

    (
        echo "[解压] $SCENE_NAME ... "
        if docker run --rm \
            --user "$(id -u):$(id -g)" \
            -v "$(realpath "$SCENE_DIR"):/workspace" \
            splat-transform \
            /workspace/3dgs_compressed.ply \
            /workspace/3dgs.ply &>/dev/null; then
            echo "[完成] $SCENE_NAME ($(ls -lh "$PLY_FILE" | awk '{print $5}'))"
        else
            echo "[失败] $SCENE_NAME"
            rm -f "$PLY_FILE"
        fi
    ) &

    RUNNING=$((RUNNING + 1))
done

wait

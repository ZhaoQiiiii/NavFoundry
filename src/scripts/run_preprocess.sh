#!/bin/bash
set -uo pipefail

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# --clean: 先删除本脚本产生的中间/结果文件, 再继续执行预处理
if [ "${1:-}" = "--clean" ]; then
    DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
    if [ ! -d "$DATASET_DIR" ]; then
        echo "错误: 数据集目录不存在: $DATASET_DIR"
        exit 1
    fi
    echo "清理数据集: $DATASET_NAME"
    removed=0
    for scene_dir in "$DATASET_DIR"/*/; do
        [ -d "$scene_dir" ] || continue
        for f in 3dgs_denoised.ply 3dgs.voxel.json 3dgs.voxel.bin 3dgs.occ 3dgs_inflated.occ; do
            if [ -f "$scene_dir/$f" ]; then
                rm -f "$scene_dir/$f"
                removed=$((removed + 1))
            fi
        done
    done
    echo "清理完成: 共删除 $removed 个文件"
    echo
fi

# 运行预处理脚本
export DATASETS_DIR DATASET_NAME SCENE_TYPE MAX_JOBS OCC_RESOLUTION INFLATE_RADIUS DENOISE_MAX_SIZE
bash "$SCRIPT_DIR/utils/preprocess.sh"

#!/bin/bash
set -uo pipefail

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> 配置项 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

# 数据集名称
DATASET_NAME="InteriorGS_0001_0200"
# DATASET_NAME="InteriorGS_0201_0400"
# DATASET_NAME="InteriorGS_0401_0600"
# DATASET_NAME="InteriorGS_0601_0800"
# DATASET_NAME="InteriorGS_0801_1000"

# 前处理参数
SCENE_TYPE="surface"   # 场景类型 (surface | indoor | outdoor)
MAX_JOBS=4             # 体素化并发数
OCC_RESOLUTION=0.1     # 体素分辨率 (m)
INFLATE_RADIUS=0.3     # 膨胀图膨胀半径 (m) — gcopter 与 targets_generator 共用的唯一膨胀参数
DENOISE_MAX_SIZE=3.0   # 高斯最大尺寸上限 (m)

# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< 配置项 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --clean: 先删除本脚本产生的中间/结果文件, 再继续执行预处理
if [ "${1:-}" = "--clean" ]; then
    DATASET_DIR="$SCRIPT_DIR/../../datasets/$DATASET_NAME"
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
export DATASET_NAME SCENE_TYPE MAX_JOBS OCC_RESOLUTION INFLATE_RADIUS DENOISE_MAX_SIZE
bash "$SCRIPT_DIR/utils/preprocess.sh"

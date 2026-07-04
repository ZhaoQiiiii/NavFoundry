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
SCENE_TYPE="surface"   # 场景类型: surface (仅表面,不 fill,无人机规划推荐) / indoor (external-fill 密封) / outdoor (floor-fill)
MAX_JOBS=4             # 体素化并发数
OCC_RESOLUTION=0.1     # 体素分辨率 (m)
DENOISE_MAX_SIZE=3.0   # 高斯最大尺寸上限 (m)

# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< 配置项 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 运行预处理脚本
export DATASET_NAME SCENE_TYPE MAX_JOBS OCC_RESOLUTION DENOISE_MAX_SIZE
bash "$SCRIPT_DIR/scripts/preprocess.sh"

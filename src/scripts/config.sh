#!/bin/bash

# ==================
# Base Params
# ==================

export DATASETS_DIR="/media/wzq/diffrobot1321/Datasets"
export DATASET_NAME="InteriorGS"
export TARGET_SCENE_NAME="0001_839920"

# export DATASETS_DIR="/home/wzq/workspace/GS-Collection/datasets"
# export DATASET_NAME="InteriorGS"
# exprot TARGET_SCENE_NAME=""  # 采集所有场景


# ==================
# Scene Generation
# ==================

# export xxxxx



# ==================
# Scene Preprocess
# ==================

export DENOISE_MAX_SIZE=3.0           # 高斯最大尺寸上限 (m)
export DENOISE_MIN_OPACITY=0.1        # 高斯最小透明度阈值
export DENOISE_SOR_NEIGHBORS=20       # SOR 去噪邻域点数
export DENOISE_SOR_STD_RATIO=2.0      # SOR 去噪标准差倍数



# ==================
# Scene Collection
# ==================

# export TARGET_TYPE="point"
export TARGET_TYPE="object"
# export TARGET_TYPE="orbit"
# export TARGET_TYPE="pattern"
# export TARGET_TYPE="roaming"
# export TARGET_TYPE="tracking"
# export TARGET_TYPE="traverse"
# export TARGET_TYPE="aerobatic"
# export TARGET_TYPE="bypass"

export TASK_GROUPS_NUM=10             # 任务组数量
export EXECUTIONS_NUM=3               # 每个任务组的执行次数
export TARGETS_NUM=5                  # 每次执行时的目标点数量 (仅对 point, object 生效)
export MAX_SCENES_NUM=10              # 单次运行最大处理场景数
export UNITY_ENABLED="False"          # Unity 第三人称可视化 (True / False)
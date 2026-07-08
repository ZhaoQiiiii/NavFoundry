#!/bin/bash

# base
export DATASETS_DIR="/media/wzq/diffrobot132/Datasets"
export DATASET_NAME="InteriorGS"
# export TARGET_SCENE_NAME="0001_839920"
export TARGET_SCENE_NAME="0002_839955"


# run_generate.sh
# export xxxxx


# run_preprocess.sh
export SCENE_TYPE="surface"      # 场景类型 (surface | indoor | outdoor)
export MAX_JOBS=4                # 体素化并发数
export OCC_RESOLUTION=0.1        # 体素分辨率 (m)
export INFLATE_RADIUS=0.3        # 膨胀半径 (m)
export DENOISE_MAX_SIZE=3.0      # 高斯最大尺寸上限 (m)


# run_collect.sh
export TARGET_TYPE="navigation"  # 采集类型 (navigation | orbit | pattern | roaming | tracking | traverse | aerobatic | bypass)
export TASK_GROUPS_NUM=3         # 任务组数量
export EXECUTIONS_NUM=1          # 每人任务组的执行次数
export TARGETS_NUM=3             # 每次执行时的目标点数量
export MAX_SCENES_NUM=10         # 单次运行最大处理场景数
export UNITY_ENABLED="False"     # Unity 第三人称可视化 (True / False)
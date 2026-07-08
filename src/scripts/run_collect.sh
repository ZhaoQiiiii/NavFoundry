#!/bin/bash

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> 配置项 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

# 数据集目录
DATASETS_DIR="/media/wzq/diffrobot132/Datasets"
DATASET_NAME="InteriorGS"
# DATASET_NAME="InteriorGS_0001_0200"
# DATASET_NAME="InteriorGS_0201_0400"
# DATASET_NAME="InteriorGS_0401_0600"
# DATASET_NAME="InteriorGS_0601_0800"
# DATASET_NAME="InteriorGS_0801_1000"


# 采集类型
TARGET_TYPE="navigation" 

# Note:
# - hybird: 混合采集类型 (包含所有轨迹类型)
# - navigation (nav): 导航轨迹
# - roaming: 漫游轨迹数据
# - orbit: 环绕轨迹
# - tracking: 跟踪轨迹
# - traverse: 穿越轨迹
# - aerobatic (aero): 特技飞行轨迹
# - pattern: 特定形状轨迹


# 采集参数
TASK_GROUPS_NUM=3 # 任务组数量
EXECUTIONS_NUM=1 # 每个任务组的执行次数
TARGETS_NUM=3 # 每次执行时的目标点数量
MAX_SCENES_NUM=10 # 单次运行程序时最大处理场景数

# Note1: 
# - 轨迹段数 = 任务组数量 * 每个任务组的执行次数 * 每次执行时的目标点数量
# - 这里 "任务组数量" 是指用户一共想要采集的任务组总数，而不是单次运行程序想要采集的任务组数量！
# - 本采集环境会自动检测当前场景已经采集的任务组数量，并在此基础上继续采集，直到达到用户设置的 "任务组数量" 为止！

# - 例如: 
# - 用户设置 "任务组数量" 为 10，如果程序检测当前场景已采集 4 个任务组，
# - 那么程序则会继续采集剩余的 6 个任务组，直到采集满 10 个任务组为止！


# Note2: 
# - 请提前确定好一条轨迹的文件大小，然后确保有足够的硬盘空间！
# - 硬盘如果爆了无法开机，可以进入 Recovery Mode 删除数据！
# - 或者也可以设置 "最大处理场景数量" 参数，防止采集数据过多导致硬盘爆掉！


# Unity 可视化 (第三人称视角)
UNITY_ENABLED="False" # True / False

# 部署流程：
# - 将 UNITY_ENABLED 设置为 True
# - 启动 Unity Project，生成并渲染当前场景对应的 3DGS 资产，然后运行 Project

# 注意: 
# - Unity Project 中渲染的 3DGS 资产需要根据当前采集的场景自行调整，程序不会自动切换

# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< 配置项 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


# 初始化 Docker 容器环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/container_create.sh"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 1
fi

# 在容器内启动采集流程
docker exec -it gs-collection bash -c "
    source /opt/ros/noetic/setup.bash
    source /opt/diffrobot/bin/activate
    export DATASETS_DIR='$DATASETS_DIR'
    export DATASET_NAME='$DATASET_NAME'
    export TARGET_TYPE='$TARGET_TYPE'
    export TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    export EXECUTIONS_NUM=$EXECUTIONS_NUM
    export TARGETS_NUM=$TARGETS_NUM
    export MAX_SCENES_NUM=$MAX_SCENES_NUM
    export UNITY_ENABLED=$UNITY_ENABLED
    cd /workspace/GS-Collection/src && bash scripts/utils/collect_dataset.sh
"

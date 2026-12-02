#!/bin/bash

# ------------------------------------------------------------------------
# Base Params
# ------------------------------------------------------------------------

# 容器名
export CONTAINER_NAME="zero-foundry-${SUDO_USER:-$USER}"

# 可视化：local 显示 RViz，off 不启动 RViz
export VISUALIZATION_MODE="${VISUALIZATION_MODE:-local}"
case "$VISUALIZATION_MODE" in
    local|off) ;;
    *) echo "错误: VISUALIZATION_MODE 必须是 local/off" >&2; return 1 ;;
esac

# 数据集根目录
export DATASETS_DIR="/home/wzq/workspace/ZeroFoundry/scenes"
# export DATASETS_DIR="/media/wzq/diffrobot1321/Datasets"
# export DATASETS_DIR="/home/wzq/workspace/ZeroFoundry/datasets"

# 数据集名称
export DATASET_NAME="InteriorGS"
# export DATASET_NAME="Marble"

# 目标场景名称
export TARGET_SCENE_NAME=""  # 注: 为空则预处理/采集所有场景
# export TARGET_SCENE_NAME="0001_839920"
# export TARGET_SCENE_NAME="0002_839955"
# export TARGET_SCENE_NAME="0406_840148"
# export TARGET_SCENE_NAME="0676_841500"



# ------------------------------------------------------------------------
# Scene Generation
# ------------------------------------------------------------------------

# export xxxxx



# ------------------------------------------------------------------------
# Scene Preprocess
# ------------------------------------------------------------------------

# 高斯滤波参数
export DENOISE_MAX_SIZE=3.0           # 高斯最大尺寸上限 (m)
export DENOISE_MIN_OPACITY=0.1        # 高斯最小透明度阈值
export DENOISE_SOR_NEIGHBORS=20       # SOR 去噪邻域点数
export DENOISE_SOR_STD_RATIO=2.0      # SOR 去噪标准差倍数



# ------------------------------------------------------------------------
# Scene Collection
# ------------------------------------------------------------------------

# 全局采集参数
export MAX_SCENES_NUM=10               # 单次运行最大处理场景数

# LiDAR 点云来源
#   True  = RoboKit LidarRender 容器发布点云（perfect_drone 只发 odom/TF）
#   False = perfect_drone 内置 marsim_render 发布点云
export LIDAR_RENDER_ENABLED="${LIDAR_RENDER_ENABLED:-True}"

# 目标点类型
# export TARGET_TYPE="point"
export TARGET_TYPE="object"

# export TARGET_TYPE="pattern"
# export TARGET_TYPE="orbit"
# export TARGET_TYPE="roaming"
# export TARGET_TYPE="tracking"
# export TARGET_TYPE="traverse"
# export TARGET_TYPE="aerobatic"
# export TARGET_TYPE="bypass"

# 离散任务：任务组中的各个目标点相互独立，分别完成不同任务
point_params()     { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3 TARGETS_NUM=5; }
object_params()    { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3 TARGETS_NUM=5; }

# 连续任务: 任务组中的各个目标点相互耦合，共同完成一个任务
pattern_params()   { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
orbit_params()     { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
roaming_params()   { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
tracking_params()  { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
traverse_params()  { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
aerobatic_params() { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }
bypass_params()    { export TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3; }

PARAMS_FUNC="${TARGET_TYPE}_params"
if declare -F "$PARAMS_FUNC" > /dev/null; then
    "$PARAMS_FUNC"
else
    echo "任务类型不存在: $TARGET_TYPE"
    exit 1
fi

# 参数整数校验
for v in TASK_GROUPS_NUM EXECUTIONS_NUM MAX_SCENES_NUM; do
    [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "错误: $v 非正整数: ${!v}" >&2; exit 1; }
done
[[ -z "${TARGETS_NUM:-}" || "${TARGETS_NUM}" =~ ^[0-9]+$ ]] || { echo "错误: TARGETS_NUM 非正整数: $TARGETS_NUM" >&2; exit 1; }

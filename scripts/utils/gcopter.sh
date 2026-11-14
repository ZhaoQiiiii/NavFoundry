#!/bin/bash

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TEMP_DIR="$PROJECT_ROOT/temp"

# 读取参数
COLLECT_MODE=${1:-"discrete"}
YAW_MODE=${2:-"LOOK_FORWARD"}

# 从 task.txt 读取初始位置
TASK_FILE="$TEMP_DIR/task.txt"
if [ ! -f "$TASK_FILE" ]; then
    echo "错误: task.txt 不存在 ($TASK_FILE)"
    exit 1
fi

DATA_OFFSET=1
FIRST_LINE=$(head -n 1 "$TASK_FILE")
if [[ "$FIRST_LINE" == "#C"* ]]; then
    DATA_OFFSET=2
fi

INIT_LINE=$(sed -n "${DATA_OFFSET}p" "$TASK_FILE")
INIT_X=$(echo "$INIT_LINE" | awk '{print $1}')
INIT_Y=$(echo "$INIT_LINE" | awk '{print $2}')
INIT_Z=$(echo "$INIT_LINE" | awk '{print $3}')
INIT_YAW=$(echo "$INIT_LINE" | awk '{print $6}')

echo "初始姿态: x=$INIT_X, y=$INIT_Y, z=$INIT_Z, yaw=$INIT_YAW"
echo "Yaw 模式: YAW_MODE=$YAW_MODE"

# 连续任务: 从 offset.txt 读取统一扰动, 起点同步平移
OFFSET_FILE="${OFFSET_FILE:-$TEMP_DIR/offset.txt}"
if [ "$COLLECT_MODE" = "continuous" ] && [ -f "$OFFSET_FILE" ]; then
    OFF_X=$(awk '{print $1}' "$OFFSET_FILE")
    OFF_Y=$(awk '{print $2}' "$OFFSET_FILE")
    OFF_Z=$(awk '{print $3}' "$OFFSET_FILE")
    INIT_X=$(python3 -c "print(round($INIT_X + $OFF_X, 3))")
    INIT_Y=$(python3 -c "print(round($INIT_Y + $OFF_Y, 3))")
    INIT_Z=$(python3 -c "print(round($INIT_Z + $OFF_Z, 3))")
    echo "统一偏移: ($OFF_X, $OFF_Y, $OFF_Z), 扰动后起点=($INIT_X, $INIT_Y, $INIT_Z)"
fi

# 读取场景目录
SCENE_DIR=$(head -n 1 "$TEMP_DIR/scene.txt" 2>/dev/null || echo "")
echo "场景目录: $SCENE_DIR"
sleep 1

# 读取 occ 文件
OCC_FILE="$SCENE_DIR/output/3dgs_inflated.occ"
if [ ! -f "$OCC_FILE" ]; then
    echo "错误: 膨胀占据图不存在 ($OCC_FILE)"
    echo "请先运行 run_preprocess.sh 生成"
    exit 1
fi
echo "膨胀占据图: $OCC_FILE"

# 加载 workspace
PLANNER_DEVEL="$PROJECT_ROOT/src/planner/GCOPTER/devel/setup.bash"
if [ -f "$PLANNER_DEVEL" ]; then
    source "$PLANNER_DEVEL"
else
    echo "错误: Gcopter 未编译！"
    exit 1
fi

echo "正在启动 Gcopter..."
roslaunch gcopter run_in_collect.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z \
    init_yaw:=$INIT_YAW \
    yaw_mode:=$YAW_MODE \
    inflate_radius:=0.0 \
    occ_file:=$OCC_FILE

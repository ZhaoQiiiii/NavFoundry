#!/bin/bash
# 启动 SUPER 规划器（fsm_node）与 perfect_drone 仿真器（含 marsim LiDAR）。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
TEMP_DIR="${TEMP_DIR:-$COLLECTION_ROOT/temp}"
SUPER_WS="$REPO_ROOT/pipelines/scene2data/vendor/SUPER"

COLLECT_MODE=${1:-"discrete"}

# ---- 初始位姿：temp/task.txt ----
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

# 连续任务：统一偏移同时作用于起点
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

# ---- 场景与 PCD ----
SCENE_DIR=$(head -n 1 "$TEMP_DIR/scene.txt" 2>/dev/null || echo "")
echo "场景目录: $SCENE_DIR"
PCD_FILE="$SCENE_DIR/output/mesh_surface.pcd"
if [ ! -s "$PCD_FILE" ]; then
    echo "错误: 场景导航 PCD 不存在 ($PCD_FILE)"
    echo "请先运行 collect.sh 或 pipelines/scene2data/runtime/utils/preprocess.sh 生成 mesh_surface.pcd"
    exit 1
fi
echo "场景 PCD: $PCD_FILE"

# ---- 生成本轮配置 ----
CONFIG_FILE="$TEMP_DIR/collect.yaml"
MAX_VEL="${MAX_VEL:-3.0}"
echo "飞行速度上限: $MAX_VEL m/s"
if ! python3 "$SUPER_WS/src/super_planner/config/gen_collect_config.py" \
    --out "$CONFIG_FILE" --pcd "$PCD_FILE" \
    --init-x "$INIT_X" --init-y "$INIT_Y" --init-z "$INIT_Z" --init-yaw "$INIT_YAW" \
    --max-vel "$MAX_VEL"; then
    echo "错误: 生成运行配置失败"
    exit 1
fi
if [ "${SUPER_DIAGNOSTIC_LOG:-0}" = "1" ]; then
    sed -i -E 's/^([[:space:]]*print_optimizer_log:[[:space:]]*)false/\1true/' "$CONFIG_FILE"
fi
if [ -n "${SUPER_PLANNING_HORIZON:-}" ]; then
    sed -i -E "s/^([[:space:]]*planning_horizon:[[:space:]]*)[0-9.]+/\1${SUPER_PLANNING_HORIZON}/" "$CONFIG_FILE"
    sed -i -E "s/^([[:space:]]*sensing_horizon:[[:space:]]*)[0-9.]+/\1${SUPER_PLANNING_HORIZON}/" "$CONFIG_FILE"
fi
sed -i -E "s/^sensing_rate:[[:space:]]*[0-9.]+/sensing_rate: ${CAPTURE_FPS:-30}/" "$CONFIG_FILE"

# ---- 环境 ----
SUPER_DEVEL="$SUPER_WS/devel/setup.bash"
if [ ! -f "$SUPER_DEVEL" ]; then
    echo "错误: SUPER 未编译 ($SUPER_DEVEL 不存在)"
    exit 1
fi

set +u
source /opt/ros/noetic/setup.bash
source "$SUPER_DEVEL"
set -u

# ---- 启动两个节点 ----
FSM_PID=""
SIM_PID=""
cleanup() {
    if [ -n "$FSM_PID" ]; then kill "$FSM_PID" 2>/dev/null; fi
    if [ -n "$SIM_PID" ]; then kill "$SIM_PID" 2>/dev/null; fi
}
trap cleanup INT TERM HUP EXIT

rosrun super_planner fsm_node __name:=super_fsm _config_path:="$CONFIG_FILE" \
    /super/goal_pos:=/goal_pos /super/goal_yaw:=/goal_yaw &
FSM_PID=$!

# LiDAR 点云来源：LidarRender 接管时传一个不存在的 PCD，MarsimRender 不会就绪，
# perfect_drone 只发 odom/TF，避免与 LidarRender 抢发 /super/sim/cloud_registered。
PERFECT_DRONE_PCD_ARGS=("_pcd_path:=$PCD_FILE")
if [ "$LIDAR_RENDER_ENABLED" = "True" ]; then
    echo "LiDAR 点云: RoboKit LidarRender（perfect_drone 仅 odom/TF）"
    PERFECT_DRONE_PCD_ARGS=("_pcd_path:=/nonexistent/lidar-render-takes-over.pcd")
else
    echo "LiDAR 点云: perfect_drone 内置 marsim_render"
fi

rosrun perfect_drone_sim perfect_drone _config_path:="$CONFIG_FILE" "${PERFECT_DRONE_PCD_ARGS[@]}" &
SIM_PID=$!

wait -n

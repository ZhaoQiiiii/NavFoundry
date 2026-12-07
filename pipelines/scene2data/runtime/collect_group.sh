#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"
export LIDAR_RENDER_ENABLED="${ZW_LIDAR_RENDER_ENABLED:-$LIDAR_RENDER_ENABLED}"
export VISUALIZATION_MODE="${ZW_VISUALIZATION_MODE:-$VISUALIZATION_MODE}"
export RECORD_COLOR="${ZW_RECORD_COLOR:-$RECORD_COLOR}"
export RECORD_DEPTH="${ZW_RECORD_DEPTH:-$RECORD_DEPTH}"
export CAPTURE_FPS="${ZW_CAPTURE_FPS:-$CAPTURE_FPS}"
export ZW_RECORD_COLOR="$RECORD_COLOR"
export ZW_RECORD_DEPTH="$RECORD_DEPTH"
export ZW_CAPTURE_FPS="$CAPTURE_FPS"
PROJECT_ROOT="$COLLECTION_ROOT"
TEMP_DIR="${ZW_TEMP_DIR:-$PROJECT_ROOT/temp}"
COLLECT_MODE="${1:-discrete}"  # 任务类型
YAW_MODE="${2:-LOOK_FORWARD}"  # Yaw 模式

max_timeout="${ZW_GROUP_TIMEOUT:-60}"  # 超时时间 (s)
SESSION_NAME="zero-foundry" # tmux 会话名

LOG_DIR="${LOG_DIR:-$TEMP_DIR/logs}" # 日志目录
mkdir -p "$LOG_DIR"

# 渲染器状态目录放在 TEMP_DIR 的兄弟目录，避免 collect_scene 清空 temp 时删掉 bridge 状态。
RENDERER_DIR="${ZW_RENDERER_DIR:-$(dirname "$TEMP_DIR")/renderer}"
RENDERER_STATUS_DIR="$RENDERER_DIR/status"
rm -rf "$RENDERER_STATUS_DIR"
mkdir -p "$RENDERER_STATUS_DIR"

RENDERER_SERVICE_URL="${ZW_RENDERER_SERVICE_URL:-http://zero-foundry-robokit-service:8080}"
RENDERER_SESSION_FILE="$RENDERER_DIR/session.json"
RENDERER_SESSION_ID=""
RENDERER_SERVICE_HOST=""
RENDERER_HEARTBEAT_PID=""
export RENDERER_SERVICE_URL

SAVE_DONE_FILE="/tmp/save_done"
PUB_GOAL_DONE_FILE="/tmp/pub_goal_done"
PUB_YAW_DONE_FILE="/tmp/pub_yaw_done"
DATA_SAVER_READY_FILE="/tmp/data_saver_ready"
export PUB_YAW_DONE_FILE

rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE

# 实验生命周期事件：只在 ZW_NAV_EVAL_DIR 开启时写 lifecycle.jsonl。
# wall time 与系统 monotonic 同时记录，便于和容器内 ROS 事件对齐。
lifecycle_event() {
    local event="$1"
    shift
    [ -n "${ZW_NAV_EVAL_DIR:-}" ] && [ -n "${ZW_NAV_RUN_DIR:-}" ] || return 0
    python3 - "$ZW_NAV_RUN_DIR/lifecycle.jsonl" "$event" "$ZW_NAV_RUN_ID" \
        "${LIFECYCLE_SOURCE:-collect_group}" "$*" <<'PY'
import json
import re
import sys
import time

path, event, run_id, source, details_text = sys.argv[1:6]
match = re.search(r"_g(\d+)_c(\d+)_", run_id or "")
details = {}
if details_text:
    if details_text.startswith("{"):
        try:
            details = json.loads(details_text)
        except ValueError:
            details = {"text": details_text}
    else:
        details = {"text": details_text}
payload = {
    "schema": "zero-foundry/navigation-lifecycle-v1",
    "run_id": run_id,
    "group_id": match.group(1) if match else "",
    "cycle": int(match.group(2)) if match else 0,
    "event": event,
    "stamp": time.time(),
    "monotonic": time.monotonic(),
    "ros_stamp": None,
    "source": source,
    "details": details,
}
with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
PY
}

# 只读取明确日志标记；没有明确标记时写 unknown，不把进程存活当作地图已加载。
wait_lifecycle_marker() {
    local component="$1"
    local pattern="$2"
    local file="$3"
    local limit="${4:-300}"
    [ -n "${ZW_NAV_EVAL_DIR:-}" ] || return 0
    local count=0
    while [ "$count" -lt "$limit" ]; do
        if [ -f "$file" ] && grep -q "$pattern" "$file" 2>/dev/null; then
            lifecycle_event map_load_ready \
                "component=$component;marker=$pattern;precision=log_marker"
            return 0
        fi
        sleep 0.1
        count=$((count + 1))
    done
    lifecycle_event map_load_unknown "component=$component;marker=$pattern"
}

# 只记录发现到的相关 topic；不预设不存在的 topic 名称。
start_nav_bag() {
    [ "${NAV_EVAL_ENABLED:-0}" = "1" ] || return 0
    [ "${ZW_NAV_BAG:-0}" = "1" ] || return 0
    (
        local topics_file="$ZW_NAV_RUN_DIR/ros_topics.txt"
        local selected_file="$ZW_NAV_RUN_DIR/bag_topics.txt"
        local count=0
        while [ "$count" -lt 100 ]; do
            if timeout 5 rostopic list > "$topics_file" 2>/dev/null && [ -s "$topics_file" ]; then
                break
            fi
            sleep 0.1
            count=$((count + 1))
        done
        grep -E 'odom|cloud|goal|traj|pos_cmd|planner|/tf|imu|scan' "$topics_file" 2>/dev/null \
            | grep -vE '/vis/|/unk$|/path$|/backup|/exp_|/ciri|/fov$|/astar|/replan|/traj_with_vel' \
            | sort -u > "$selected_file" || true
        if [ -s "$selected_file" ]; then
            rosbag record --lz4 -O "$ZW_NAV_RUN_DIR/nav.bag" $(cat "$selected_file") \
                > "$ZW_NAV_RUN_DIR/rosbag.log" 2>&1 &
            echo $! > "$ZW_NAV_RUN_DIR/rosbag.pid"
            lifecycle_event bag_start "topics=$(tr '\n' ' ' < "$selected_file")"
        else
            lifecycle_event bag_skipped "reason=no_discovered_topics"
        fi
    ) &
}

stop_nav_bag() {
    [ -n "${ZW_NAV_RUN_DIR:-}" ] || return 0
    if [ -f "$ZW_NAV_RUN_DIR/rosbag.pid" ]; then
        local pid
        pid=$(cat "$ZW_NAV_RUN_DIR/rosbag.pid" 2>/dev/null || true)
        if [ -n "$pid" ]; then
            kill -INT "$pid" 2>/dev/null || true
            sleep 0.5
            kill -TERM "$pid" 2>/dev/null || true
        fi
        lifecycle_event bag_stop "pid=${pid:-}"
    fi
}

# 在 tmux 会话中创建新窗口并发送命令
launch_tmux_window() {
    local WINDOW_NAME="$1"
    local COMMANDS="$2"

    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        tmux new-session -d -s "$SESSION_NAME" -n "$WINDOW_NAME"
        # 保持宿主机终端标题为 ZeroFoundry，不被 tmux 改写
        tmux set-option -t "$SESSION_NAME" set-titles off 2>/dev/null
    else
        tmux new-window -d -t "$SESSION_NAME" -n "$WINDOW_NAME"
    fi

    sleep 0.5

    # tmux server 可能早于本组创建，显式同步显示与实际 ROS Master 环境
    local env_key
    for env_key in DISPLAY XAUTHORITY VISUALIZATION_MODE ROS_MASTER_URI ROS_IP LIDAR_RENDER_ENABLED \
                   ZW_LIDAR_RENDER_ENABLED ZW_VISUALIZATION_MODE \
                   RECORD_COLOR RECORD_DEPTH CAPTURE_FPS ZW_RECORD_COLOR ZW_RECORD_DEPTH ZW_CAPTURE_FPS \
                   ZW_NAV_EVAL_DIR ZW_NAV_RUN_DIR ZW_NAV_RUN_ID \
                   WAM_EXPORT_ENABLED WAM_EXPORT_PHASES WAM_V_CMD_MPS WAM_CAMERA_PITCH_DEG WAM_EXPORT_OUTPUT_DIR \
                   ZW_WAM_RECORD ZW_WAM_RECORD_METADATA ZW_WAM_SCENE_NAME \
                   ZW_WAM_GROUP_ID ZW_WAM_CYCLE ZW_WAM_TARGET_INDEX \
                   ZW_WAM_SIMULATOR ZW_WAM_RENDERER ZW_WAM_EXPERT ZW_WAM_CAMERA_JSON COLLECTION_CONFIG; do
        if [[ -v "$env_key" ]]; then
            tmux set-environment -t "$SESSION_NAME" "$env_key" "${!env_key}"
        fi
    done
    # 新窗口在 set-environment 前已创建，其 shell 需要显式 export
    local exports=""
    for env_key in DISPLAY XAUTHORITY VISUALIZATION_MODE ROS_MASTER_URI ROS_IP LIDAR_RENDER_ENABLED \
                   ZW_LIDAR_RENDER_ENABLED ZW_VISUALIZATION_MODE \
                   RECORD_COLOR RECORD_DEPTH CAPTURE_FPS ZW_RECORD_COLOR ZW_RECORD_DEPTH ZW_CAPTURE_FPS \
                   ZW_NAV_EVAL_DIR ZW_NAV_RUN_DIR ZW_NAV_RUN_ID \
                   WAM_EXPORT_ENABLED WAM_EXPORT_PHASES WAM_V_CMD_MPS WAM_CAMERA_PITCH_DEG WAM_EXPORT_OUTPUT_DIR \
                   ZW_WAM_RECORD ZW_WAM_RECORD_METADATA ZW_WAM_SCENE_NAME \
                   ZW_WAM_GROUP_ID ZW_WAM_CYCLE ZW_WAM_TARGET_INDEX \
                   ZW_WAM_SIMULATOR ZW_WAM_RENDERER ZW_WAM_EXPERT ZW_WAM_CAMERA_JSON COLLECTION_CONFIG; do
        if [[ -v "$env_key" ]]; then
            printf -v exports '%sexport %s=%q; ' "$exports" "$env_key" "${!env_key}"
        fi
    done

    local FLAT="${COMMANDS//$'\n'/ }"$'\n'
    tmux send-keys -l -t "${SESSION_NAME}:${WINDOW_NAME}" "${exports}${FLAT%$'\n'}"
    tmux send-keys -t "${SESSION_NAME}:${WINDOW_NAME}" Enter
}


# 关闭所有节点窗口，只保留一个占位窗口。
# 宿主机 attach 的终端挂在会话上，直接 kill-session 会让它随每组结束而退出。
reset_session_to_idle() {
    tmux has-session -t "$SESSION_NAME" 2>/dev/null || return 0

    local idle_id
    idle_id=$(tmux new-window -d -t "$SESSION_NAME" -n "Idle" -P -F '#{window_id}' 2>/dev/null) || return 0

    local wid
    for wid in $(tmux list-windows -t "$SESSION_NAME" -F '#{window_id}' 2>/dev/null); do
        [ "$wid" = "$idle_id" ] || tmux kill-window -t "$wid" 2>/dev/null
    done
    tmux send-keys -t "$idle_id" "clear; echo '===== 本组已结束，等待下一组 ====='" C-m
}

CLEANED_UP=false
NAV_EVAL_ENABLED=0

# SUPER 存活检测：rosnode list 可能瞬时失败（master 忙、节点重启中），单次结果不足以
# 判定节点死亡。连续 SUPERVISOR_LIVENESS_LIMIT 次检测不到才认为真的崩溃。
SUPER_LIVENESS_LIMIT=5
super_liveness_failures=0

# 返回 0: 存活；1: 本次未检测到（未达上限）；2: 连续失败达到上限，判定崩溃
super_liveness_state() {
    local listing
    listing=$(rosnode list 2>&1)
    if [ $? -eq 0 ] && grep -q "super_fsm" <<<"$listing" && grep -q "perfect_tracking" <<<"$listing"; then
        super_liveness_failures=0
        return 0
    fi
    super_liveness_failures=$((super_liveness_failures + 1))
    echo "[$(date)] SUPER 节点检测失败 (${super_liveness_failures}/${SUPER_LIVENESS_LIMIT}): $(echo "$listing" | head -n 1)" >&2
    if [ $super_liveness_failures -ge $SUPER_LIVENESS_LIMIT ]; then
        return 2
    fi
    return 1
}

# 从 service URL 提取容器名；bridge 只连接服务，不关心端口。
renderer_service_host() {
    local host="${RENDERER_SERVICE_URL#*://}"
    host="${host%%/*}"
    printf '%s\n' "${host%%:*}"
}

# 创建常驻渲染服务 session，启动采集容器内的 ROS bridge，并等待就绪。
start_renderer_service_session() {
    local lidar_arg="" bridge_cmd="" tries
    [ "$LIDAR_RENDER_ENABLED" = "True" ] && lidar_arg="--lidar"
    RENDERER_SERVICE_HOST="$(renderer_service_host)"

    # bridge 连采集容器自己的 ROS master，先等 roscore 就绪。
    tries=300
    while [ "$tries" -gt 0 ]; do
        timeout 1 bash -c "echo >/dev/tcp/127.0.0.1/${ROS_MASTER_PORT}" 2>/dev/null && break
        tries=$((tries - 1)); sleep 0.1
    done

    if ! python3 "$RUNTIME_ROOT/renderer_service/client.py" create \
        --server "$RENDERER_SERVICE_URL" \
        --scene-dir "$SCENE_DIR" \
        ${lidar_arg:+$lidar_arg} > "$RENDERER_SESSION_FILE"; then
        echo "[$(date)] 错误: 渲染服务 session 创建失败" >&2
        exit 5
    fi

    eval "$(python3 - "$RENDERER_SESSION_FILE" <<'PY'
import json
import shlex
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    data = json.load(handle)
ports = data.get("ports", {})
gsplat = ports.get("gsplat", {})
lidar = ports.get("lidar", {})
values = {
    "RENDERER_SESSION_ID": data.get("session_id", ""),
    "GSPLAT_POSE_PORT": gsplat.get("pose", ""),
    "GSPLAT_FRAME_PORT": gsplat.get("frame", ""),
    "LIDAR_POSE_PORT": lidar.get("pose", ""),
    "LIDAR_CLOUD_PORT": lidar.get("cloud", ""),
}
for name, value in values.items():
    print("%s=%s" % (name, shlex.quote(str(value))))
PY
)"

    if [ -z "$RENDERER_SESSION_ID" ] || [ -z "$GSPLAT_POSE_PORT" ] \
        || [ -z "$GSPLAT_FRAME_PORT" ]; then
        echo "[$(date)] 错误: 渲染服务返回的 session 数据不完整" >&2
        exit 5
    fi

    # 采集组可能运行超过 session TTL；心跳独立于状态轮询。
    (
        while true; do
            python3 "$RUNTIME_ROOT/renderer_service/client.py" heartbeat \
                --server "$RENDERER_SERVICE_URL" \
                --session "$RENDERER_SESSION_ID" >/dev/null 2>&1 || exit 0
            sleep 60
        done
    ) &
    RENDERER_HEARTBEAT_PID=$!

    bridge_cmd="bash $RUNTIME_ROOT/utils/renderer_bridge.sh --host \"$RENDERER_SERVICE_HOST\" --scene-dir \"$SCENE_DIR\" --gsplat-pose-port $GSPLAT_POSE_PORT --gsplat-frame-port $GSPLAT_FRAME_PORT --status-dir \"$RENDERER_STATUS_DIR\""
    if [ -n "$LIDAR_POSE_PORT" ] && [ -n "$LIDAR_CLOUD_PORT" ]; then
        bridge_cmd="$bridge_cmd --lidar-pose-port $LIDAR_POSE_PORT --lidar-cloud-port $LIDAR_CLOUD_PORT"
    fi
    launch_tmux_window "Render-Bridge" \
        "echo '=== Renderer Bridge 启动 (\$(date)) ===';
         $bridge_cmd;
         echo '=== Renderer Bridge 结束 (\$(date)) ===';"

    if ! python3 "$RUNTIME_ROOT/renderer_service/client.py" wait \
        --server "$RENDERER_SERVICE_URL" \
        --session "$RENDERER_SESSION_ID" \
        --timeout "${ZW_RENDERER_READY_TIMEOUT:-1200}"; then
        echo "[$(date)] 错误: 渲染服务 session 未就绪" >&2
        exit 5
    fi
}

# 关闭 service session、本地 bridge 和心跳。
stop_renderer_service_session() {
    if [ -n "${RENDERER_HEARTBEAT_PID:-}" ]; then
        kill "$RENDERER_HEARTBEAT_PID" 2>/dev/null || true
        wait "$RENDERER_HEARTBEAT_PID" 2>/dev/null || true
        RENDERER_HEARTBEAT_PID=""
    fi
    if [ -n "${RENDERER_SESSION_ID:-}" ]; then
        python3 "$RUNTIME_ROOT/renderer_service/client.py" close \
            --server "$RENDERER_SERVICE_URL" \
            --session "$RENDERER_SESSION_ID" >/dev/null 2>&1 || true
    fi
    tmux kill-window -t "${SESSION_NAME}:Render-Bridge" 2>/dev/null || true
    rm -f "$RENDERER_SESSION_FILE"
    RENDERER_SESSION_ID=""
}

# service 模式下 bridge 退出或 session 失败都算渲染失败。
renderer_service_failure_state() {
    local code output
    if [ -f "$RENDERER_STATUS_DIR/bridge.exit" ]; then
        code=$(cat "$RENDERER_STATUS_DIR/bridge.exit" 2>/dev/null)
        RENDERER_FAILURE="bridge"
        RENDERER_FAILURE_CODE="${code:-unknown}"
        echo "[$(date)] 渲染 bridge 意外退出（exit $RENDERER_FAILURE_CODE）" >&2
        return 0
    fi
    [ -n "${RENDERER_SESSION_ID:-}" ] || return 1
    if ! output=$(python3 "$RUNTIME_ROOT/renderer_service/client.py" status \
        --server "$RENDERER_SERVICE_URL" \
        --session "$RENDERER_SESSION_ID" 2>&1); then
        RENDERER_FAILURE="service"
        RENDERER_FAILURE_CODE="$output"
        echo "[$(date)] 渲染服务 session 不可用: $output" >&2
        return 0
    fi
    return 1
}

# 等待本次采集创建的 WAM recording 全部关闭，避免窗口被提前清理。
wait_wam_recordings_closed() {
    local timeout="${1:-10}"
    local deadline=$((SECONDS + timeout))
    while [ "$SECONDS" -lt "$deadline" ]; do
        local pending=0
        local recording
        for recording in "$TEMP_DIR"/collect_data/*/recording.json; do
            [ -f "$recording" ] || continue
            if ! grep -q '"closed": true' "$recording" 2>/dev/null; then
                pending=1
                break
            fi
        done
        [ "$pending" -eq 0 ] && return 0
        sleep 0.1
    done
    echo "[$(date)] 警告: 仍有 WAM recording 未关闭" >&2
    return 1
}

# 清理函数
cleanup() {
    if [ "$CLEANED_UP" = true ]; then return; fi
    CLEANED_UP=true

    lifecycle_event cleanup_begin
    stop_renderer_service_session
    echo -e "[$(date)] 正在关闭所有程序和 tmux 会话..."

    # 0. 实验记录器先落盘（所有退出路径都保留轨迹）
    if [ "$NAV_EVAL_ENABLED" = 1 ] && [ -n "${ZW_NAV_RUN_DIR:-}" ]; then
        touch "$ZW_NAV_RUN_DIR/recorder_stop" 2>/dev/null || true
        for _ in $(seq 1 50); do
            [ -f "$ZW_NAV_RUN_DIR/recorder_stopped" ] && break
            sleep 0.1
        done
        pkill -TERM -f "record_run.py --out $ZW_NAV_RUN_DIR" 2>/dev/null || true
    fi
    stop_nav_bag

    # 1. 先通知 data_saver.py 安全退出
    DATA_SAVER_PID=$(pgrep -f "data_saver.py" 2>/dev/null || true)
    if [ -n "$DATA_SAVER_PID" ]; then
        echo "[$(date)] 正在通知 data_saver 安全退出..."
        kill -TERM $DATA_SAVER_PID 2>/dev/null || true

        for _ in $(seq 1 30); do
            if ! kill -0 $DATA_SAVER_PID 2>/dev/null; then
                echo "[$(date)] data_saver 已安全退出！"
                break
            fi
            sleep 0.1
        done

        if kill -0 $DATA_SAVER_PID 2>/dev/null; then
            echo "[$(date)] data_saver 未响应 SIGTERM，强制终止"
            kill -KILL $DATA_SAVER_PID 2>/dev/null || true
        fi
    fi

    if [ "${ZW_WAM_RECORD:-0}" = "1" ]; then
        wait_wam_recordings_closed 10 || true
    fi

    # 2. 关闭所有节点窗口，保留会话（宿主机终端仍在 attach）
    reset_session_to_idle

    rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE \
          /tmp/program_start_dirs.txt /tmp/current_all_dirs.txt
    echo -e "[$(date)] 所有程序已终止！"
    sleep 1
    lifecycle_event cleanup_done
}

trap 'echo -e "\n[$(date)] collect_group.sh 收到中断信号！"; cleanup; exit 130' SIGINT
trap 'cleanup; exit' EXIT


# 检查 tmux 是否可用
if ! command -v tmux &>/dev/null; then
    echo "[$(date)] 错误: 需要安装 tmux，请执行 apt-get install tmux"
    exit 1
fi

# 清空可能残留的旧窗口（保留会话，宿主机终端不需要重新 attach）
reset_session_to_idle
lifecycle_event group_start "mode=$COLLECT_MODE;yaw_mode=$YAW_MODE;group_timeout=$max_timeout"

# 记录程序启动前 collect_data 目录中的文件夹列表
PROGRAM_START_DIRS="/tmp/program_start_dirs.txt"
if [ -d "$TEMP_DIR/collect_data" ]; then
    find "$TEMP_DIR/collect_data" -maxdepth 1 -type d ! -path "$TEMP_DIR/collect_data" | sort > "$PROGRAM_START_DIRS"
else
    touch "$PROGRAM_START_DIRS"
fi
echo "[$(date)] 已记录程序启动前的文件夹状态！"


# 读取 scene.txt 和 task.txt 文件配置
if [ ! -f "$TEMP_DIR/task.txt" ]; then
    echo "[$(date)] 错误: task.txt 文件不存在: $TEMP_DIR/task.txt"
    exit 1
fi
SCENE_DIR=$(head -n 1 "$TEMP_DIR/scene.txt")
SCENE_NAME=$(basename "$SCENE_DIR")
export ZW_WAM_SCENE_NAME="${ZW_WAM_SCENE_NAME:-$SCENE_NAME}"
export ZW_WAM_SIMULATOR="${ZW_WAM_SIMULATOR:-perfect_drone}"
export ZW_WAM_RENDERER="${ZW_WAM_RENDERER:-gsplat}"
export ZW_WAM_EXPERT="${ZW_WAM_EXPERT:-super}"
if [ -z "${ZW_WAM_RECORD:-}" ]; then
    if [ "${WAM_EXPORT_ENABLED:-True}" = "True" ]; then
        export ZW_WAM_RECORD=1
    else
        export ZW_WAM_RECORD=0
    fi
fi

# 检测 task.txt 是否有 #C 头行
HAS_FACE_CENTER=false
FACE_CENTER_ARGS=""
DATA_OFFSET=1
FIRST_LINE=$(head -n 1 "$TEMP_DIR/task.txt")
if [[ "$FIRST_LINE" == "#C"* ]]; then
    HAS_FACE_CENTER=true
    CX=$(echo "$FIRST_LINE" | awk '{print $2}')
    CY=$(echo "$FIRST_LINE" | awk '{print $3}')
    CZ=$(echo "$FIRST_LINE" | awk '{print $4}')
    FACE_CENTER_ARGS="--face-center $CX $CY $CZ"
    DATA_OFFSET=2
fi

TASK_COUNT=$(wc -l < "$TEMP_DIR/task.txt") # 总行数 (含 #C)

# 扰动文件 offset.txt：批量模式复用冻结计划中的偏移，交互模式按本组任务生成
export OFFSET_FILE="$TEMP_DIR/offset.txt"
if [ -n "${ZW_PLAN_DIR:-}" ] && [ -f "$ZW_PLAN_DIR/offset.txt" ]; then
    cp "$ZW_PLAN_DIR/offset.txt" "$OFFSET_FILE"
else
    $RUNTIME_ROOT/utils/offset.sh "$TEMP_DIR/task.txt"
fi

declare -a TASK_CONFIGS
line_num=$((DATA_OFFSET + 1))
for ((i=1; i<=TASK_COUNT-DATA_OFFSET; i++)); do # 从 DATA_OFFSET+1 行开始 = 目标点
    TASK_CONFIGS[$i]=$(sed -n "${line_num}p" "$TEMP_DIR/task.txt")
    ((line_num++))
done

echo "[$(date)] 任务配置读取完成！"
echo "[$(date)] 开始启动核心程序！"

ROS_MASTER_PORT="${ROS_MASTER_PORT:-11311}"  
while timeout 1 bash -c "echo >/dev/tcp/127.0.0.1/${ROS_MASTER_PORT}" 2>/dev/null; do
    echo "[$(date)] 端口 ${ROS_MASTER_PORT} 已被占用，尝试 ${ROS_MASTER_PORT}+1 ..."
    ROS_MASTER_PORT=$((ROS_MASTER_PORT + 1))
done

export ROS_MASTER_URI="http://localhost:${ROS_MASTER_PORT}"
export ROS_IP="${ZW_ROS_IP:-127.0.0.1}"

echo "[$(date)] ROS Core (http://127.0.0.1:${ROS_MASTER_PORT})"
launch_tmux_window "ROS-Core" \
    "echo '=== ROS Core 启动 (\$(date)) ===';
     . /opt/ros/noetic/setup.bash;
     export ROS_MASTER_URI=http://localhost:${ROS_MASTER_PORT};
     roscore -p ${ROS_MASTER_PORT};
     echo '=== ROS Core 结束 (\$(date)) ===';"

# 实验记录器在 SUPER/目标发布前订阅就绪；普通采集未设置 ZW_NAV_EVAL_DIR 时不启动
if [ -n "${ZW_NAV_EVAL_DIR:-}" ] && [ -n "${ZW_NAV_RUN_DIR:-}" ]; then
    NAV_EVAL_ENABLED=1
    mkdir -p "$ZW_NAV_RUN_DIR"
    rm -f "$ZW_NAV_RUN_DIR/recorder_ready" "$ZW_NAV_RUN_DIR/recorder_stop" "$ZW_NAV_RUN_DIR/recorder_stopped"
    echo "[$(date)] 启动导航实验记录器"
    launch_tmux_window "Nav-Eval" \
        "echo '=== 导航记录器启动 (\$(date)) ===';
         python3 $TOOLS_ROOT/navigation_eval/record_run.py \
             --out \"$ZW_NAV_RUN_DIR\" --task \"${TASK_FILE:-}\" --offset \"${OFFSET_FILE:-}\" \
             --run-id \"${ZW_NAV_RUN_ID:-}\" 2>&1 | tee -a \"$ZW_NAV_RUN_DIR/recorder.log\";
         rc=\$?; echo \$rc > \"$ZW_NAV_RUN_DIR/recorder.exit\";
         echo '=== 导航记录器结束 (\$(date)) rc='\$rc' ===';"
    recorder_tries=200
    while [ "$recorder_tries" -gt 0 ] && [ ! -f "$ZW_NAV_RUN_DIR/recorder_ready" ]; do
        sleep 0.1
        recorder_tries=$((recorder_tries - 1))
    done
    if [ -f "$ZW_NAV_RUN_DIR/recorder_ready" ]; then
        echo "[$(date)] 导航实验记录器已就绪"
    else
        echo "[$(date)] 警告: 导航实验记录器未就绪，继续采集" >&2
    fi
fi

lifecycle_event map_load_begin "component=super"
echo "[$(date)] 启动 SUPER"
launch_tmux_window "SUPER" \
    "echo '=== SUPER 启动 (\$(date)) ===';
     script -q -c 'bash $RUNTIME_ROOT/utils/run_super.sh $COLLECT_MODE 2>&1' /dev/null | tee -a $LOG_DIR/super.log;
     echo '=== SUPER 结束 (\$(date)) ===';"

lifecycle_event map_load_begin "component=gsplat"
if [ "$LIDAR_RENDER_ENABLED" = "True" ]; then
lifecycle_event map_load_begin "component=lidar"
fi
echo "[$(date)] 启动 SensorSim"
start_renderer_service_session

wait_lifecycle_marker super "ROG-Map] Init" "$LOG_DIR/super.log"
start_nav_bag

echo "[$(date)] 开始执行循环任务！"
task_stuck=false

DATA_SAVER_TITLE="Data Saver"
GOAL_SENDER_TITLE="Goal Sender"


# --- 连续任务 --- 
if [ "$COLLECT_MODE" = "continuous" ]; then

    lifecycle_event data_saver_start "cycle=continuous"
    export ZW_WAM_GROUP_ID="${GROUP_ID:-continuous}"
    export ZW_WAM_CYCLE="continuous"
    export ZW_WAM_TARGET_INDEX=""
    echo "[$(date)] 启动 Data Saver"
    launch_tmux_window "$DATA_SAVER_TITLE" \
        "echo '=== $DATA_SAVER_TITLE 启动 (\$(date)) ===';
         { $RUNTIME_ROOT/utils/run_data_saver.sh --keep-alive $TEMP_DIR/collect_data && touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/data_saver.log;
         echo '=== $DATA_SAVER_TITLE 完成 (\$(date)) ===';
         sleep 1;"
    sleep 0.5

    lifecycle_event goal_sender_start "cycle=continuous"
    echo "[$(date)] 启动 Goal Sender"
    launch_tmux_window "$GOAL_SENDER_TITLE" \
        "echo '=== $GOAL_SENDER_TITLE 启动 (\$(date)) ===';
         tail -n +$((DATA_OFFSET + 1)) $TASK_FILE | $RUNTIME_ROOT/utils/run_goal_sender.sh --multi $FACE_CENTER_ARGS && touch $PUB_GOAL_DONE_FILE;
         echo '=== $GOAL_SENDER_TITLE 完成 (\$(date)) ===';
         sleep 2;"
    sleep 0.5

    timeout_counter=0
    task_stuck=false
    super_liveness_failures=0

    # 等待 Goal Sender 完成
    while [ ! -f $PUB_GOAL_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))
        echo -e "[$(date)] $GOAL_SENDER_TITLE ⏳ (${timeout_counter}/${max_timeout}s)"

        super_liveness_state
        if [ $? -eq 2 ]; then
            echo "[$(date)] SUPER 规划器/仿真器已崩溃或未注册，提前终止！"
            task_stuck=true
            break
        fi
        if renderer_service_failure_state; then
            exit 5
        fi

        if [ $timeout_counter -ge $max_timeout ]; then
            echo "[$(date)] 警告：运行超过 ${max_timeout} 秒，判定为卡住状态！"
            task_stuck=true
            break
        fi
    done

    if [ "$task_stuck" = true ]; then
        lifecycle_event group_timeout "cycle=continuous;elapsed=${timeout_counter}"
        echo "[$(date)] 因 timeout/crash 终止！"
        DATA_SAVER_PID=$(pgrep -f "data_saver.py" 2>/dev/null || true)
        [ -n "$DATA_SAVER_PID" ] && kill -TERM $DATA_SAVER_PID 2>/dev/null || true
        exit 1
    fi

    # Goal Sender 完成 → 等本组记录周期收尾，再通知 Data Saver 关闭
    lifecycle_event goal_sender_done "cycle=continuous"
    echo "[$(date)] Goal Sender 已完成，等待本组记录周期收尾..."
    for _ in $(seq 1 100); do
        compgen -G "$TEMP_DIR/collect_data/*/cycle_done" >/dev/null 2>&1 && break
        sleep 0.1
    done
    DATA_SAVER_PID=$(pgrep -f "data_saver.py" 2>/dev/null || true)
    if [ -n "$DATA_SAVER_PID" ]; then
        kill -TERM $DATA_SAVER_PID 2>/dev/null || true
        for _ in $(seq 1 30); do
            if ! kill -0 $DATA_SAVER_PID 2>/dev/null; then
                echo "[$(date)] Data Saver 已安全退出！"
                break
            fi
            sleep 0.5
        done
    fi

    SAVER_RESULT=$(find "$TEMP_DIR/collect_data" -maxdepth 2 -name saver_result.json 2>/dev/null | head -n 1)
    if [ -z "$SAVER_RESULT" ] || ! grep -q '"status":"ok"' "$SAVER_RESULT"; then
        lifecycle_event data_saver_failed "cycle=continuous;saver_result=${SAVER_RESULT:-none}"
        echo "[$(date)] Data Saver 未成功完成记录，任务组判失败！"
        rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE
        exit 1
    fi

    lifecycle_event data_saver_done "cycle=continuous"
    touch $SAVE_DONE_FILE 2>/dev/null || true
    rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE

    renderer_service_failure_state && exit 5
    echo "[$(date)] 当前任务组已采集完成！"
    exit 0

# --- 离散任务 ---
elif [ $TASK_COUNT -gt 1 ]; then

  for cycle in $(seq 1 $((TASK_COUNT-1))); do

    rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE
    TASK_CONFIG=(${TASK_CONFIGS[$cycle]})

    GOAL_PARAMS=(${TASK_CONFIG[@]})
    LAST_PARAM="${TASK_CONFIG[${#TASK_CONFIG[@]}-1]}"

    TARGET_X=${GOAL_PARAMS[0]}
    TARGET_Y=${GOAL_PARAMS[1]}
    TARGET_Z=${GOAL_PARAMS[2]}
    TARGET_YAW=$LAST_PARAM

    echo
    echo -e "[$(date)] 第 $cycle 轮"

    # 启动 Goal Sender
    lifecycle_event goal_sender_start "cycle=$cycle"
    echo -e "[$(date)] 启动 $GOAL_SENDER_TITLE (第 $cycle 轮)"
    CYCLE_WIN1="Pub-${cycle}"

    PUB_COMMAND="ZW_NAV_TARGET_INDEX=$cycle $RUNTIME_ROOT/utils/run_goal_sender.sh ${TASK_CONFIG[@]} $FACE_CENTER_ARGS && \
    echo '[$(date)] 已到达目标点' && \
    touch $PUB_GOAL_DONE_FILE"

    launch_tmux_window "$CYCLE_WIN1" \
        "echo '=== $GOAL_SENDER_TITLE (轮次 $cycle) 启动 (\$(date)) ===';
         { $PUB_COMMAND; } 2>&1 | tee -a $LOG_DIR/goal_sender.log;
         echo '=== $GOAL_SENDER_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 2;"
    sleep 0.5

    # 启动 Data Saver
    lifecycle_event data_saver_start "cycle=$cycle"
    export ZW_WAM_GROUP_ID="$GROUP_ID"
    export ZW_WAM_CYCLE="$cycle"
    export ZW_WAM_TARGET_INDEX="$cycle"
    echo -e "[$(date)] 启动 $DATA_SAVER_TITLE (第 $cycle 轮)"
    CYCLE_WIN2="Save-${cycle}"
    launch_tmux_window "$CYCLE_WIN2" \
        "echo '=== $DATA_SAVER_TITLE (轮次 $cycle) 等待旋转完成 (\$(date)) ===';
         while [ ! -f $PUB_YAW_DONE_FILE ]; do sleep 0.5; done;
         echo '=== 旋转完成，开始记录数据 (\$(date)) ===';
         { $RUNTIME_ROOT/utils/run_data_saver.sh $TEMP_DIR/collect_data && touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/data_saver.log;
         echo '=== $DATA_SAVER_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 1;"
    sleep 0.5

    timeout_counter=0
    task_stuck=false
    super_liveness_failures=0
    save_done_logged=0
    pub_done_logged=0


    # 检查 Goal Sender 和 Data Saver 终端是否运行完成
    while [ ! -f $SAVE_DONE_FILE ] || [ ! -f $PUB_GOAL_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))

        save_status="⏳"
        pub_status="⏳"
        if [ -f $SAVE_DONE_FILE ]; then
            save_status="✓"
            if [ "$save_done_logged" = 0 ]; then
                lifecycle_event data_saver_done "cycle=$cycle;elapsed=${timeout_counter}"
                save_done_logged=1
            fi
        fi
        if [ -f $PUB_GOAL_DONE_FILE ]; then
            pub_status="✓"
            if [ "$pub_done_logged" = 0 ]; then
                lifecycle_event goal_sender_done "cycle=$cycle;elapsed=${timeout_counter}"
                pub_done_logged=1
            fi
        fi
        echo -e "[$(date)] $GOAL_SENDER_TITLE $pub_status | $DATA_SAVER_TITLE $save_status (${timeout_counter}/${max_timeout}s)"

        # 检查规划器节点是否正常运行
        super_liveness_state
        if [ $? -eq 2 ]; then
            echo "[$(date)] SUPER 规划器/仿真器已崩溃或未注册，提前终止当前轮次"
            exit 3
        fi
        if renderer_service_failure_state; then
            exit 5
        fi

        if [ $timeout_counter -ge $max_timeout ]; then
            lifecycle_event group_timeout "cycle=$cycle;elapsed=${timeout_counter}"
            echo "[$(date)] 警告：第 $cycle 轮任务运行超过 ${max_timeout} 秒，判定为卡住状态"
            echo "[$(date)] 开始清理程序启动后创建的所有文件夹..."

            # 强制关闭卡住的 tmux 窗口
            tmux kill-window -t "${SESSION_NAME}:${CYCLE_WIN1}" 2>/dev/null
            tmux kill-window -t "${SESSION_NAME}:${CYCLE_WIN2}" 2>/dev/null

            # 删除程序启动后创建的所有文件夹
            if [ -d "$TEMP_DIR/collect_data" ] && [ -f "$PROGRAM_START_DIRS" ]; then
                CURRENT_ALL_DIRS="/tmp/current_all_dirs.txt"
                find "$TEMP_DIR/collect_data" -maxdepth 1 -type d ! -path "$TEMP_DIR/collect_data" | sort > "$CURRENT_ALL_DIRS"

                PROGRAM_NEW_DIRS=$(comm -13 "$PROGRAM_START_DIRS" "$CURRENT_ALL_DIRS")

                deleted_count=0
                if [ -n "$PROGRAM_NEW_DIRS" ]; then
                    echo "[$(date)] 程序启动后创建的所有文件夹："
                    echo "$PROGRAM_NEW_DIRS"

                    while IFS= read -r dir; do
                        if [ -d "$dir" ] && [[ "$dir" =~ /temp/collect_data/[0-9]+$ ]]; then
                            echo "[$(date)] 删除程序启动后创建的文件夹: $dir"
                            rm -rf "$dir"
                            deleted_count=$((deleted_count + 1))
                        else
                            echo "[$(date)] 跳过非数字命名的文件夹: $dir"
                        fi
                    done <<< "$PROGRAM_NEW_DIRS"
                else
                    echo "[$(date)] 程序启动后未创建新的文件夹，无需删除"
                fi
                echo "[$(date)] 已删除 $deleted_count 个程序启动后创建的文件夹"

                rm -f "$CURRENT_ALL_DIRS"
            else
                echo "[$(date)] 警告: collect_data 目录不存在或程序启动记录文件丢失"
            fi


            # 清理标记文件
            rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE

            echo "[$(date)] 由于第 $cycle 轮任务卡住，准备退出循环！"
            task_stuck=true
            break
        fi
    done

    # 如果任务卡住 (运行超时) 则跳出循环
    if [ "$task_stuck" = true ]; then
        echo "[$(date)] 任务循环由于超时而提前终止 (在第 $cycle 轮)！"
        exit 1
    fi

    # 正常完成时对文件进行清理
    if [ -f $SAVE_DONE_FILE ] && [ -f $PUB_GOAL_DONE_FILE ]; then
        lifecycle_event cycle_done "cycle=$cycle"
        rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE
        echo "[$(date)] 第 $cycle 轮完成，等待 2 秒后启动下一轮..."
        sleep 2
    fi
  done
fi

renderer_service_failure_state && exit 5
echo "[$(date)] 当前任务组已采集完成！"
exit 0

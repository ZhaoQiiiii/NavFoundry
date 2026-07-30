#!/bin/bash

SRC_DIR="$1" # 项目源码目录
if [ -z "$SRC_DIR" ]; then
    SRC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
fi
COLLECT_MODE="${2:-discrete}"  # 任务类型 (discrete | continuous)

max_timeout=60  # 超时时间 (s)
SESSION_NAME="collect_group" # tmux 会话名

LOG_DIR="${LOG_DIR:-$SRC_DIR/temp/logs}" # 日志目录
mkdir -p "$LOG_DIR"

SAVE_DONE_FILE="/tmp/save_done"
PUB_GOAL_DONE_FILE="/tmp/pub_goal_done"
PUB_YAW_DONE_FILE="/tmp/pub_yaw_done"
DATA_SAVER_READY_FILE="/tmp/data_saver_ready"
export PUB_YAW_DONE_FILE

rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE

# 在 tmux 会话中创建新窗口并发送命令
launch_tmux_window() {
    local WINDOW_NAME="$1"
    local COMMANDS="$2"

    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        tmux new-session -d -s "$SESSION_NAME" -n "$WINDOW_NAME"
    else
        tmux new-window -d -t "$SESSION_NAME" -n "$WINDOW_NAME"
    fi

    sleep 0.5

    local FLAT="${COMMANDS//$'\n'/ }"$'\n'
    tmux send-keys -t "${SESSION_NAME}:${WINDOW_NAME}" "$FLAT"
}


CLEANED_UP=false

# 清理函数
cleanup() {
    if [ "$CLEANED_UP" = true ]; then return; fi
    CLEANED_UP=true

    echo -e "[$(date)] 正在关闭所有程序和 tmux 会话..."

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

    # 2. 关闭 tmux 会话
    tmux kill-session -t "$SESSION_NAME" 2>/dev/null

    rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE $PUB_YAW_DONE_FILE $DATA_SAVER_READY_FILE \
          /tmp/program_start_dirs.txt /tmp/current_all_dirs.txt
    echo -e "[$(date)] 所有程序已终止！\n"
    sleep 1
}

trap 'echo -e "\n[$(date)] collect_group.sh 收到中断信号！"; cleanup; exit 130' SIGINT
trap 'cleanup; exit' EXIT


# 检查 tmux 是否可用
if ! command -v tmux &>/dev/null; then
    echo "[$(date)] 错误: 需要安装 tmux，请执行 apt-get install tmux"
    exit 1
fi

# 清理可能残留的旧会话
tmux kill-session -t "$SESSION_NAME" 2>/dev/null

# 记录程序启动前 collect_data 目录中的文件夹列表
PROGRAM_START_DIRS="/tmp/program_start_dirs.txt"
if [ -d "$SRC_DIR/temp/collect_data" ]; then
    find "$SRC_DIR/temp/collect_data" -maxdepth 1 -type d ! -path "$SRC_DIR/temp/collect_data" | sort > "$PROGRAM_START_DIRS"
else
    touch "$PROGRAM_START_DIRS"
fi
echo "[$(date)] 已记录程序启动前的文件夹状态！"


# 读取 scene.txt 和 task.txt 文件配置
SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt")

# 检测 task.txt 是否有 #C 头行 (orbit 模式的物体中心坐标)
HAS_FACE_CENTER=false
FACE_CENTER_ARGS=""
DATA_OFFSET=1
FIRST_LINE=$(head -n 1 "$SRC_DIR/temp/task.txt")
if [[ "$FIRST_LINE" == "#C"* ]]; then
    HAS_FACE_CENTER=true
    CX=$(echo "$FIRST_LINE" | awk '{print $2}')
    CY=$(echo "$FIRST_LINE" | awk '{print $3}')
    CZ=$(echo "$FIRST_LINE" | awk '{print $4}')
    FACE_CENTER_ARGS="--face-center $CX $CY $CZ"
    DATA_OFFSET=2
    echo "[$(date)] 检测到 orbit 模式 face_center: ($CX, $CY, $CZ)"
fi

TASK_COUNT=$(wc -l < "$SRC_DIR/temp/task.txt") # 总行数 (含 #C)
INIT_LINE=$(sed -n "${DATA_OFFSET}p" "$SRC_DIR/temp/task.txt") # 初始位置 + 姿态
INIT_X=$(echo "$INIT_LINE" | awk '{print $1}')
INIT_Y=$(echo "$INIT_LINE" | awk '{print $2}')
INIT_Z=$(echo "$INIT_LINE" | awk '{print $3}')
INIT_YAW=$(echo "$INIT_LINE" | awk '{print $6}')

declare -a TASK_CONFIGS
line_num=$((DATA_OFFSET + 1))
for ((i=1; i<=TASK_COUNT-DATA_OFFSET; i++)); do # 从 DATA_OFFSET+1 行开始 = 目标点
    TASK_CONFIGS[$i]=$(sed -n "${line_num}p" "$SRC_DIR/temp/task.txt")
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
export ROS_IP="127.0.0.1"

echo "[$(date)] 启动 ROS Core (端口: ${ROS_MASTER_PORT})..."
launch_tmux_window "ROS-Core" \
    "echo '=== ROS Core 启动 (\$(date)) ===';
     . /opt/ros/noetic/setup.bash;
     export ROS_MASTER_URI=http://localhost:${ROS_MASTER_PORT};
     roscore -p ${ROS_MASTER_PORT};
     echo '=== ROS Core 结束 (\$(date)) ===';"

if [ "$COLLECT_MODE" = "discrete" ]; then
    echo "[$(date)] 启动 Gcopter..."
    launch_tmux_window "GCOPTER" \
        "echo '=== Gcopter 启动 (\$(date)) ===';
         script -q -c 'bash $SRC_DIR/scripts/utils/gcopter.sh $INIT_X $INIT_Y $INIT_Z $INIT_YAW 2>&1' /dev/null | tee -a $LOG_DIR/gcopter.log;
         echo '=== Gcopter 结束 (\$(date)) ===';"
else
    echo "[$(date)] 启动 EGO-Planner..."
    launch_tmux_window "EGO-Planner" \
        "echo '=== EGO-Planner 启动 (\$(date)) ===';
         script -q -c 'bash $SRC_DIR/scripts/utils/ego_planner.sh $INIT_X $INIT_Y $INIT_Z $INIT_YAW 2>&1' /dev/null | tee -a $LOG_DIR/ego_planner.log;
         echo '=== EGO-Planner 结束 (\$(date)) ===';"
fi

if [ "${UNITY_ENABLED:-false}" = "true" ]; then
echo "[$(date)] 启动 TCP..."
launch_tmux_window "TCP" \
    "echo '=== TCP 启动 (\$(date)) ===';
     bash $SRC_DIR/scripts/utils/tcp.sh 2>&1;
     echo '=== TCP 结束 (\$(date)) ===';"
fi

echo "[$(date)] 启动 Gsplat Renderer..."
launch_tmux_window "Gsplat-Renderer" \
    "echo '=== Gsplat Renderer 启动 (\$(date)) ===';
     bash $SRC_DIR/scripts/utils/gsplat_renderer.sh $SCENE_DIR 2>&1 | tee -a $LOG_DIR/gsplat_renderer.log;
     echo '=== Gsplat Renderer 结束 (\$(date)) ===';"

echo "[$(date)] 启动 GSPC Publisher..."
launch_tmux_window "GSPC-Publiser" \
    "echo '=== GSPC Publisher 启动 (\$(date)) ===';
     bash $SRC_DIR/scripts/utils/gspc_publisher.sh $SCENE_DIR "$SCENE_DIR/output/3dgs_denoised.ply" 2>&1 | tee -a $LOG_DIR/gspc_publisher.log;
     echo '=== GSPC Publisher 结束 (\$(date)) ===';"

echo "[$(date)] 启动 Rviz..."
launch_tmux_window "Rviz" \
    "echo '=== Rviz 启动 (\$(date)) ===';
     bash $SRC_DIR/scripts/utils/rviz.sh $COLLECT_MODE;
     echo '=== Rviz 结束 (\$(date)) ===';"


echo "[$(date)] 开始执行循环任务！"
task_stuck=false

DATA_SAVER_TITLE="Data Saver"
GOAL_SENDER_TITLE="Goal Sender"


# --- 连续任务 --- 
if [ "$COLLECT_MODE" = "continuous" ]; then

    echo "[$(date)] 启动 Data Saver..."
    launch_tmux_window "$DATA_SAVER_TITLE" \
        "echo '=== $DATA_SAVER_TITLE 启动 (\$(date)) ===';
         { $SRC_DIR/scripts/utils/data_saver.sh --keep-alive $SRC_DIR/temp/collect_data && touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/data_saver.log;
         echo '=== $DATA_SAVER_TITLE 完成 (\$(date)) ===';
         sleep 1;"
    sleep 0.5

    echo "[$(date)] 启动 Goal Sender..."
    launch_tmux_window "$GOAL_SENDER_TITLE" \
        "echo '=== $GOAL_SENDER_TITLE 启动 (\$(date)) ===';
         tail -n +$((DATA_OFFSET + 1)) $TASK_FILE | $SRC_DIR/scripts/utils/goal_sender.sh --multi $FACE_CENTER_ARGS && touch $PUB_GOAL_DONE_FILE;
         echo '=== $GOAL_SENDER_TITLE 完成 (\$(date)) ===';
         sleep 2;"
    sleep 0.5

    timeout_counter=0
    task_stuck=false

    # 等待 Goal Sender 完成
    while [ ! -f $PUB_GOAL_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))
        echo -e "连续模式状态: $GOAL_SENDER_TITLE ⏳ (${timeout_counter}/${max_timeout}s)"

        if ! rosnode list 2>/dev/null | grep -q "ego_planner_node"; then
            echo "[$(date)] EGO-Planner 节点已崩溃或未注册，提前终止！"
            task_stuck=true
            break
        fi

        if [ $timeout_counter -ge $max_timeout ]; then
            echo "[$(date)] 警告：运行超过 ${max_timeout} 秒，判定为卡住状态！"
            task_stuck=true
            break
        fi
    done

    if [ "$task_stuck" = true ]; then
        echo "[$(date)] 因 timeout/crash 终止！"
        DATA_SAVER_PID=$(pgrep -f "data_saver.py" 2>/dev/null || true)
        [ -n "$DATA_SAVER_PID" ] && kill -TERM $DATA_SAVER_PID 2>/dev/null || true
        exit 1
    fi

    # Goal Sender 完成 → 通知 Data Saver 关闭
    echo "[$(date)] Goal Sender 已完成，通知 Data Saver 关闭..."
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

    touch $SAVE_DONE_FILE 2>/dev/null || true
    rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE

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
    echo -e "[$(date)] 启动 $GOAL_SENDER_TITLE (第 $cycle 轮)..."
    CYCLE_WIN1="Pub-${cycle}"

    PUB_COMMAND="$SRC_DIR/scripts/utils/goal_sender.sh ${TASK_CONFIG[@]} $FACE_CENTER_ARGS && \
    echo '[$(date)] 已到达目标点' && \
    touch $PUB_GOAL_DONE_FILE"

    launch_tmux_window "$CYCLE_WIN1" \
        "echo '=== $GOAL_SENDER_TITLE (轮次 $cycle) 启动 (\$(date)) ===';
         { $PUB_COMMAND; } 2>&1 | tee -a $LOG_DIR/goal_sender.log;
         echo '=== $GOAL_SENDER_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 2;"
    sleep 0.5

    # 启动 Data Saver
    echo -e "[$(date)] 启动 $DATA_SAVER_TITLE (第 $cycle 轮)..."
    CYCLE_WIN2="Save-${cycle}"
    launch_tmux_window "$CYCLE_WIN2" \
        "echo '=== $DATA_SAVER_TITLE (轮次 $cycle) 等待旋转完成 (\$(date)) ===';
         while [ ! -f $PUB_YAW_DONE_FILE ]; do sleep 0.5; done;
         echo '=== 旋转完成，开始记录数据 (\$(date)) ===';
         { $SRC_DIR/scripts/utils/data_saver.sh $SRC_DIR/temp/collect_data && touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/data_saver.log;
         echo '=== $DATA_SAVER_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 1;"
    sleep 0.5

    timeout_counter=0
    task_stuck=false


    # 检查 Goal Sender 和 Data Saver 终端是否运行完成
    while [ ! -f $SAVE_DONE_FILE ] || [ ! -f $PUB_GOAL_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))

        save_status="⏳"
        pub_status="⏳"
        if [ -f $SAVE_DONE_FILE ]; then
            save_status="✓"
        fi
        if [ -f $PUB_GOAL_DONE_FILE ]; then
            pub_status="✓"
        fi
        echo -e "第 $cycle 轮状态: $GOAL_SENDER_TITLE $pub_status | $DATA_SAVER_TITLE $save_status (${timeout_counter}/${max_timeout}s)"

        # 检查规划器节点是否正常运行
        if [ "$COLLECT_MODE" = "discrete" ]; then
            if ! rosnode list 2>/dev/null | grep -q "gcopter_node"; then
                echo "[$(date)] GCOPTER 节点已崩溃或未注册，提前终止当前轮次"
                exit 3
            fi
        else
            if ! rosnode list 2>/dev/null | grep -q "ego_planner_node"; then
                echo "[$(date)] EGO-Planner 节点已崩溃或未注册，提前终止当前轮次"
                exit 3
            fi
        fi

        if [ $timeout_counter -ge $max_timeout ]; then
            echo "[$(date)] 警告：第 $cycle 轮任务运行超过 ${max_timeout} 秒，判定为卡住状态"
            echo "[$(date)] 开始清理程序启动后创建的所有文件夹..."

            # 强制关闭卡住的 tmux 窗口
            tmux kill-window -t "${SESSION_NAME}:${CYCLE_WIN1}" 2>/dev/null
            tmux kill-window -t "${SESSION_NAME}:${CYCLE_WIN2}" 2>/dev/null

            # 删除程序启动后创建的所有文件夹
            if [ -d "$SRC_DIR/temp/collect_data" ] && [ -f "$PROGRAM_START_DIRS" ]; then
                CURRENT_ALL_DIRS="/tmp/current_all_dirs.txt"
                find "$SRC_DIR/temp/collect_data" -maxdepth 1 -type d ! -path "$SRC_DIR/temp/collect_data" | sort > "$CURRENT_ALL_DIRS"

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
        rm -f $SAVE_DONE_FILE $PUB_GOAL_DONE_FILE
        echo "[$(date)] 第 $cycle 轮完成，等待 2 秒后启动下一轮..."
        sleep 2
    fi
  done
fi

echo "[$(date)] 当前任务组已采集完成！"
exit 0

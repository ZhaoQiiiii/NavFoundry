#!/bin/bash

# 项目源码目录
SRC_DIR="$1"
if [ -z "$SRC_DIR" ]; then
    SRC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi

# max_timeout=30  # 超时时间 (s)
max_timeout=600  # 超时时间 (s)

# tmux 会话名
SESSION_NAME="collect_group"

# 日志目录（优先使用外部导出的 LOG_DIR，否则使用默认路径）
LOG_DIR="${LOG_DIR:-$SRC_DIR/temp/logs}"
mkdir -p "$LOG_DIR"

SAVE_DONE_FILE="/tmp/save_perching_done"
PUB_COMMAND_DONE_FILE="/tmp/pub_command_done"

rm -f /tmp/save_*_done /tmp/pub_command_done

# ------------------------------------------------------------------
# 在 tmux 会话中创建新窗口并发送命令
#   用法: launch_tmux_window <窗口名> <命令字符串>
#   原理:
#     1. 创建 tmux 窗口，使用默认 shell（交互式 bash，自动 source .bashrc → ROS 环境）
#     2. 等 shell 初始化完成后，用 send-keys 发送命令文本
#     3. 命令末尾嵌入真正的换行符（0x0A）充当 Enter，不依赖 tmux 键名（C-m / Enter）
# ------------------------------------------------------------------
launch_tmux_window() {
    local WINDOW_NAME="$1"
    local COMMANDS="$2"

    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        tmux new-session -d -s "$SESSION_NAME" -n "$WINDOW_NAME"
    else
        tmux new-window -d -t "$SESSION_NAME" -n "$WINDOW_NAME"
    fi

    # 等待交互式 shell 初始化完成（source .bashrc、显示提示符）
    sleep 0.5

    # 压缩格式化换行为空格 + 末尾追加一个真正换行符作为 Enter 执行
    local FLAT="${COMMANDS//$'\n'/ }"$'\n'
    tmux send-keys -t "${SESSION_NAME}:${WINDOW_NAME}" "$FLAT"
}

# ------------------------------------------------------------------
# 清理函数：关闭整个 tmux 会话，所有窗口一并回收
# ------------------------------------------------------------------
cleanup() {
    echo -e "\n正在关闭所有程序和 tmux 会话..."

    tmux kill-session -t "$SESSION_NAME" 2>/dev/null

    rm -f /tmp/save_*_done /tmp/pub_command_done \
          /tmp/program_start_dirs.txt /tmp/current_all_dirs.txt
    echo -e "所有程序已终止！\n"
    sleep 1
}

trap 'echo -e "\n[$(date)] collect_group.sh: 收到中断信号！"; cleanup; exit 130' SIGINT
trap 'cleanup; exit' EXIT


# 检查 tmux 是否可用
if ! command -v tmux &>/dev/null; then
    echo "错误: 需要安装 tmux，请执行 apt-get install tmux"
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
echo "已记录程序启动前的文件夹状态"


# 读取 scene.txt 文件配置
SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt")
echo -e "从 scene.txt 读取到场景路径: $SCENE_DIR"

# 读取 task.txt 文件配置
TASK_COUNT=$(head -n 1 "$SRC_DIR/temp/task.txt") # 第一行
echo -e "从 task.txt 读取到任务数量: $TASK_COUNT"

EGO_PARAMS=$(sed -n "2p" "$SRC_DIR/temp/task.txt") # 第二行
echo -e "读取到 ego_planner.sh 参数: $EGO_PARAMS"

YAW_PARAM=$(echo $EGO_PARAMS | awk '{print $NF}') # 第二行最后一个字段
echo -e "读取到 pub_yaw.sh 参数: $YAW_PARAM"


declare -a TASK_CONFIGS
line_num=3
for ((i=1; i<=TASK_COUNT-1; i++)); do # 第三行到最后一行
    TASK_CONFIGS[$i]=$(sed -n "${line_num}p" "$SRC_DIR/temp/task.txt")
    ((line_num++))
done


echo "任务配置读取完成..."
echo "启动核心程序..."

echo "启动 EGO-Planner..."
launch_tmux_window "EGO" \
    "echo '=== EGO-Planner 启动 (\$(date)) ===';
     $SRC_DIR/scripts/ego_planner.sh $EGO_PARAMS 2>&1 | tee -a $LOG_DIR/ego_planner.log;
     echo '=== EGO-Planner 结束 (\$(date)) ===';"
sleep 1

if [ "${UNITY_ENABLED:-false}" = "true" ]; then
echo "启动 TCP..."
launch_tmux_window "TCP" \
    "echo '=== TCP 启动 (\$(date)) ===';
     $SRC_DIR/scripts/tcp.sh 2>&1 | tee -a $LOG_DIR/tcp.log;
     echo '=== TCP 结束 (\$(date)) ===';"
sleep 1
fi

echo "启动 Gsplat Renderer..."
launch_tmux_window "Gsplat-Renderer" \
    "echo '=== Gsplat Renderer 启动 (\$(date)) ===';
     $SRC_DIR/scripts/gsplat_renderer.sh $SCENE_DIR 2>&1 | tee -a $LOG_DIR/gsplat_renderer.log;
     echo '=== Gsplat Renderer 结束 (\$(date)) ===';"
sleep 1

echo "启动 GSPC Publisher..."
launch_tmux_window "GSPC-Publiser" \
    "echo '=== GSPC Publisher 启动 (\$(date)) ===';
     $SRC_DIR/scripts/gspc_publisher.sh $SCENE_DIR 2>&1 | tee -a $LOG_DIR/gspc_publisher.log;
     echo '=== GSPC Publisher 结束 (\$(date)) ===';"
sleep 1

echo "启动 Rviz..."
launch_tmux_window "Rviz" \
    "echo '=== Rviz 启动 (\$(date)) ===';
     cd $SRC_DIR/ros_ws/EGO-Planner && source devel/setup.bash && roslaunch ego_planner rviz.launch;
     echo '=== Rviz 结束 (\$(date)) ===';"
sleep 1


# echo "启动 Yaw..."
# launch_tmux_window "Yaw" \
#     "echo '=== pub_yaw 启动 (\$(date)) ===';
#      ./scripts/pub_yaw.sh $YAW_PARAM 2>&1 | tee -a $LOG_DIR/pub_yaw.log;"
# sleep 1


# echo "启动 Perching..."
# launch_tmux_window "Perching" \
#     "echo '=== perching 启动 (\$(date)) ===';
#      ./scripts/perching.sh 2>&1 | tee -a $LOG_DIR/perching.log;"
# sleep 1


echo "开始执行循环任务..."
cycle=0
task_stuck=false

if [ $TASK_COUNT -gt 1 ]; then
  for cycle in $(seq 1 $((TASK_COUNT-1))); do # 从 task.txt 第三行开始读取配置

    TASK_CONFIG=(${TASK_CONFIGS[$cycle]}) # 读取 TASK_CONFIGS 当前行
    TASK_TYPE=${TASK_CONFIG[0]}

    # 设置 Save 和 Pub 参数
    if [ "$TASK_TYPE" = "1" ]; then
      SCRIPT_NAME="data_saver.sh"
      SCRIPT_TITLE="Data Saver"

      GOAL_PARAMS=(${TASK_CONFIG[@]:1})
      LAST_PARAM="${TASK_CONFIG[${#TASK_CONFIG[@]}-1]}"

      TARGET_X=${GOAL_PARAMS[1]}
      TARGET_Y=${GOAL_PARAMS[2]}
      TARGET_Z=${GOAL_PARAMS[3]}
      TARGET_YAW=$LAST_PARAM

      PUB_TITLE="Goal Sender"

      PUB_COMMAND="$SRC_DIR/scripts/goal_sender.sh ${TASK_CONFIG[@]:1} && \
      echo '已到达目标点' && \
      touch $PUB_COMMAND_DONE_FILE"

    elif [ "$TASK_TYPE" = "2" ]; then
      SCRIPT_NAME="save_perching.sh"
      SCRIPT_TITLE="Save Perching"

      PARAMS=(${TASK_CONFIG[@]:1})
      FIRST_PARAM=$((${PARAMS[0]} - 1))

      TARGET_X=${PARAMS[1]}
      TARGET_Y=${PARAMS[2]}
      TARGET_Z=${PARAMS[3]}
      TARGET_YAW=0.0
      PUB_COMMAND="$SRC_DIR/scripts/pub_perching.sh $FIRST_PARAM ${PARAMS[@]:1};
                  echo '等待到达perching目标位置...'; touch $PUB_COMMAND_DONE_FILE"
      PUB_TITLE="Pub Perching"

    elif [ "$TASK_TYPE" = "3" ]; then
      SCRIPT_NAME="save_yaw.sh"
      SCRIPT_TITLE="Save Yaw"
      PUB_COMMAND="$SRC_DIR/scripts/pub_yaw.sh ${TASK_CONFIG[@]:1}; touch $PUB_COMMAND_DONE_FILE"
      PUB_TITLE="Pub Yaw"

    else
      echo "错误: 未知的任务类型 $TASK_TYPE"
      continue
    fi

    echo "第 $cycle 轮：启动 $SCRIPT_TITLE 和 $PUB_TITLE..."
    rm -f $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE

    # 启动 Pub Goal 终端
    echo "启动 $PUB_TITLE (第 $cycle 轮)..."
    CYCLE_WIN2="Pub-${cycle}"
    launch_tmux_window "$CYCLE_WIN2" \
        "echo '=== $PUB_TITLE (轮次 $cycle) 启动 (\$(date)) ===';
         { $PUB_COMMAND; } 2>&1 | tee -a $LOG_DIR/pub_goal.log;
         echo '=== $PUB_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 2;"
    sleep 0.5

    # 启动 Data Saver 终端
    echo "启动 $SCRIPT_TITLE (第 $cycle 轮)..."
    CYCLE_WIN1="Save-${cycle}"
    launch_tmux_window "$CYCLE_WIN1" \
        "echo '=== $SCRIPT_TITLE (轮次 $cycle) 启动 (\$(date)) ===';
         { $SRC_DIR/scripts/$SCRIPT_NAME $SRC_DIR/temp/collect_data; touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/data_saver.log;
         echo '=== $SCRIPT_TITLE (轮次 $cycle) 完成 (\$(date)) ===';
         sleep 1;"
    sleep 0.5

    echo "等待第 $cycle 轮 $SCRIPT_TITLE 和 $PUB_TITLE 运行完成..."
    timeout_counter=0
    task_stuck=false


    # 检查 Save 和 Pub 终端是否运行完成
    while [ ! -f $SAVE_DONE_FILE ] || [ ! -f $PUB_COMMAND_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))

        save_status="⏳"
        pub_status="⏳"
        if [ -f $SAVE_DONE_FILE ]; then
            save_status="✓"
        fi
        if [ -f $PUB_COMMAND_DONE_FILE ]; then
            pub_status="✓"
        fi
        echo "第 $cycle 轮状态: $SCRIPT_TITLE $save_status | $PUB_TITLE $pub_status (${timeout_counter}/${max_timeout}s)"

        if [ $timeout_counter -ge $max_timeout ]; then
            echo "警告：第 $cycle 轮任务运行超过 ${max_timeout} 秒，判定为卡住状态"
            echo "开始清理程序启动后创建的所有文件夹..."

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
                    echo "程序启动后创建的所有文件夹："
                    echo "$PROGRAM_NEW_DIRS"

                    while IFS= read -r dir; do
                        if [ -d "$dir" ] && [[ "$dir" =~ /temp/collect_data/[0-9]+$ ]]; then
                            echo "删除程序启动后创建的文件夹: $dir"
                            rm -rf "$dir"
                            deleted_count=$((deleted_count + 1))
                        else
                            echo "跳过非数字命名的文件夹: $dir"
                        fi
                    done <<< "$PROGRAM_NEW_DIRS"
                else
                    echo "程序启动后未创建新的文件夹，无需删除"
                fi
                echo "已删除 $deleted_count 个程序启动后创建的文件夹"

                rm -f "$CURRENT_ALL_DIRS"
            else
                echo "警告: collect_data 目录不存在或程序启动记录文件丢失"
            fi


            # 清理标记文件
            rm -f $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE

            echo "由于第 $cycle 轮任务卡住，准备退出循环！"
            task_stuck=true
            break
        fi
    done

    # 如果任务卡住 (运行超时) 则跳出循环
    if [ "$task_stuck" = true ]; then
        echo "任务循环由于超时而提前终止 (在第 $cycle 轮)！"
        exit 1
    fi

    # 正常完成时对文件进行清理
    if [ -f $SAVE_DONE_FILE ] && [ -f $PUB_COMMAND_DONE_FILE ]; then
        echo "第 $cycle 轮 $SCRIPT_TITLE 和 $PUB_TITLE 均已完成"

        rm -f $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE

        echo "第 $cycle 轮（类型 $TASK_TYPE）完成，等待2秒后启动下一轮..."
        sleep 2
    fi
  done
fi

echo "当前任务组已采集完成！"
exit 0

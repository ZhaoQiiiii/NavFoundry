#!/bin/bash

max_timeout=30  # 超时时间 (s)

TERM_PID_FILE1="/tmp/ego_term.pid"
TERM_PID_FILE2="/tmp/tcp_term.pid" 
TERM_PID_FILE3="/tmp/gaussian_render_term.pid"
TERM_PID_FILE4="/tmp/ply_term.pid"
TERM_PID_FILE7="/tmp/perching_term.pid"  
TERM_PID_FILE11="/tmp/change_yaw_term.pid"

SAVE_DONE_FILE="/tmp/save_perching_done"
PUB_COMMAND_DONE_FILE="/tmp/pub_command_done"

rm -f /tmp/*_term.pid /tmp/save_*_done /tmp/pub_command_done


# 设置清理函数
cleanup() {
    echo -e "正在关闭所有程序和终端窗口..."
    
    [ -f $TERM_PID_FILE1 ] && kill -9 $(cat $TERM_PID_FILE1) 2>/dev/null
    [ -f $TERM_PID_FILE2 ] && kill -9 $(cat $TERM_PID_FILE2) 2>/dev/null
    [ -f $TERM_PID_FILE3 ] && kill -9 $(cat $TERM_PID_FILE3) 2>/dev/null
    [ -f $TERM_PID_FILE4 ] && kill -9 $(cat $TERM_PID_FILE4) 2>/dev/null
    [ -f $TERM_PID_FILE7 ] && kill -9 $(cat $TERM_PID_FILE7) 2>/dev/null
    [ -f $TERM_PID_FILE11 ] && kill -9 $(cat $TERM_PID_FILE11) 2>/dev/null
    
    rm -f /tmp/*_term.pid /tmp/save_*_done /tmp/pub_command_done /tmp/program_start_dirs.txt /tmp/current_all_dirs.txt
    echo -e "所有终端程序已终止！\n"
    sleep 1
}

trap 'echo -e "\n[$(date)] collect_group.sh: 收到中断信号！"; cleanup; exit 130' SIGINT  # 用户中断
trap 'cleanup; exit' EXIT  # 正常退出 



# 记录程序启动前 save_data 目录中的文件夹列表
PROGRAM_START_DIRS="/tmp/program_start_dirs.txt"
if [ -d "./temp/single/collect_data" ]; then
    find ./temp/single/collect_data -maxdepth 1 -type d ! -path ./temp/single/collect_data | sort > "$PROGRAM_START_DIRS"
else
    touch "$PROGRAM_START_DIRS"
fi
echo "已记录程序启动前的文件夹状态"


# 读取 scene.txt 文件配置
SCENE_DIR=$(head -n 1 ./temp/single/scene.txt)
echo -e "从 scene.txt 读取到场景路径: $SCENE_DIR"

# 读取 task.txt 文件配置
TASK_COUNT=$(head -n 1 ./temp/single/task.txt) # 第一行
echo -e "从 task.txt 读取到任务数量: $TASK_COUNT"

EGO_PARAMS=$(sed -n "2p" ./temp/single/task.txt) # 第二行
echo -e "读取到 ego.sh 参数: $EGO_PARAMS"

YAW_PARAM=$(echo $EGO_PARAMS | awk '{print $NF}') # 第二行最后一个字段
echo -e "读取到 pub_yaw.sh 参数: $YAW_PARAM"


declare -a TASK_CONFIGS
line_num=3
for ((i=1; i<=TASK_COUNT-1; i++)); do # 第三行到最后一行
    TASK_CONFIGS[$i]=$(sed -n "${line_num}p" ./temp/single/task.txt)
    ((line_num++))
done



echo "任务配置读取完成..."
echo "启动核心程序..."

echo "启动 EGO-Planner..."
gnome-terminal --title="EGO-Planner" -- bash -c "
  echo \$PPID > $TERM_PID_FILE1;
  echo '正在启动 EGO-Planner 主程序...';
  ./scripts/ego.sh $EGO_PARAMS 2>&1 | tee -a $LOG_DIR/ego.log;
  echo '程序已结束，按回车关闭窗口...';
  read;
  " &
sleep 3

echo "启动 TCP..."
gnome-terminal --title="TCP" -- bash -c "
  echo \$PPID > $TERM_PID_FILE2;
  echo '正在启动 TCP 主程序...';
  ./scripts/tcp.sh 2>&1 | tee -a $LOG_DIR/tcp.log;
  echo '程序已结束，按回车关闭窗口...';
  read;
  " &
sleep 3

echo "启动 Gaussian-Render..."
gnome-terminal --title="Gaussian-Render" -- bash -c "
  echo \$PPID > $TERM_PID_FILE3;
  echo '正在启动 Gaussian-Render 主程序...';
  ./scripts/gsplat_renderer.sh $SCENE_DIR 2>&1 | tee -a $LOG_DIR/gsplat_renderer.log;
  echo '程序已结束，按回车关闭窗口...';
  read;
  " &
sleep 3

echo "启动 Ply-Publisher..."
gnome-terminal --title="Ply-Publisher" -- bash -c "
  echo \$PPID > $TERM_PID_FILE4;
  echo '正在启动 Ply-Publisher 主程序...';
  ./scripts/ply_publisher.sh $SCENE_DIR 2>&1 | tee -a $LOG_DIR/ply_publisher.log;
  echo '程序已结束，按回车关闭窗口...';
  read;
  " &
sleep 3

# echo "启动 Yaw..."
# gnome-terminal --title="Yaw" -- bash -c "
#   echo \$PPID > $TERM_PID_FILE11;
#   echo '正在启动 pub_yaw.sh 主程序...';
#   ./scripts/pub_yaw.sh $YAW_PARAM;
#   echo '程序已结束，按回车关闭窗口...';
#   read;
#   " &
# sleep 3

# echo "启动 Perching..."
# gnome-terminal --title="Perching" -- bash -c "
#   echo \$PPID > $TERM_PID_FILE7;
#   echo '正在运行 perching.sh...';
#   ./scripts/perching.sh;
#   echo 'perching.sh 完成，按回车关闭窗口...';
#   read;
#   " &
# sleep 3


echo "开始执行循环任务..."
cycle=0
task_stuck=false

if [ $TASK_COUNT -gt 1 ]; then
  for cycle in $(seq 1 $((TASK_COUNT-1))); do # 从 task.txt 第三行开始读取配置

    TASK_CONFIG=(${TASK_CONFIGS[$cycle]}) # 读取 TASK_CONFIGS 当前行
    TASK_TYPE=${TASK_CONFIG[0]}

    # 设置 Save 和 Pub 终端参数
    if [ "$TASK_TYPE" = "1" ]; then
      SCRIPT_NAME="save.sh"
      SCRIPT_TITLE="Save Data"

      GOAL_PARAMS=(${TASK_CONFIG[@]:1}) # 第二个到最后一个参数 
      LAST_PARAM="${TASK_CONFIG[${#TASK_CONFIG[@]}-1]}" # 最后一个参数 

      TARGET_X=${GOAL_PARAMS[1]} 
      TARGET_Y=${GOAL_PARAMS[2]} 
      TARGET_Z=${GOAL_PARAMS[3]}
      TARGET_YAW=$LAST_PARAM

      PUB_TITLE="Goal Sender"

      # PUB_COMMAND="./scripts/pub_goal.sh ${TASK_CONFIG[@]:1}; echo '等待到达目标位置...'; \
      # ./scripts/check_target_reached.sh $TARGET_X $TARGET_Y $TARGET_Z $TARGET_YAW && echo '已到达目标，开始执行yaw调整'; \
      # ./pub_yaw.sh $TARGET_YAW; touch $PUB_COMMAND_DONE_FILE"

      PUB_COMMAND="./scripts/pub_goal.sh ${TASK_CONFIG[@]:1}; echo '等待到达目标位置...'; \
      ./scripts/check_target_reached.sh $TARGET_X $TARGET_Y $TARGET_Z $TARGET_YAW && echo '已到达目标点'; \
      touch $PUB_COMMAND_DONE_FILE"
      
    elif [ "$TASK_TYPE" = "2" ]; then
      # Save Teminal
      SCRIPT_NAME="save_perching.sh"
      SCRIPT_TITLE="Save Perching"

      # Pub Teminal (Pub Goal)
      PARAMS=(${TASK_CONFIG[@]:1})
      FIRST_PARAM=$((${PARAMS[0]} - 1))

      TARGET_X=${PARAMS[1]}
      TARGET_Y=${PARAMS[2]}
      TARGET_Z=${PARAMS[3]}
      TARGET_YAW=0.0 # perching任务通常不涉及特定yaw角度
      PUB_COMMAND="./scripts/pub_perching.sh $FIRST_PARAM ${PARAMS[@]:1}; 
                  echo '等待到达perching目标位置...'; touch $PUB_COMMAND_DONE_FILE"
      PUB_TITLE="Pub Perching"

    elif [ "$TASK_TYPE" = "3" ]; then
      SCRIPT_NAME="save_yaw.sh"
      SCRIPT_TITLE="Save Yaw"
      PUB_COMMAND="./scripts/pub_yaw.sh ${TASK_CONFIG[@]:1}; touch $PUB_COMMAND_DONE_FILE"
      PUB_TITLE="Pub Yaw"

    else
      echo "错误: 未知的任务类型 $TASK_TYPE"
      continue
    fi

    echo "第 $cycle 轮：启动 $SCRIPT_NAME 和 $PUB_COMMAND..."
    rm -f $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE

    # 启动 Pub 终端
    echo "启动 $PUB_TITLE 终端 (第 $cycle 轮)..."
    CYCLE_PID2="/tmp/cycle_${cycle}_pub_term.pid"
    gnome-terminal --title="$PUB_TITLE - 轮次 $cycle" -- bash -c "
      echo \$PPID > '$CYCLE_PID2';
      echo '正在运行 $PUB_COMMAND (第 $cycle 轮)...';
      echo '当前工作目录: \$(pwd)';
      { $PUB_COMMAND; } 2>&1 | tee -a $LOG_DIR/pub.log;
      echo '$PUB_COMMAND 完成 (第 $cycle 轮)，等待2秒后自动关闭...';
      sleep 2;
      " &
    sleep 0.5

    # 启动 Save 终端
    echo "启动 $SCRIPT_NAME 终端 (第 $cycle 轮)..."
    CYCLE_PID1="/tmp/cycle_${cycle}_save_term.pid"
    gnome-terminal --title="$SCRIPT_TITLE - 轮次 $cycle" -- bash -c "
      echo \$PPID > '$CYCLE_PID1';
      echo '正在运行 $SCRIPT_NAME (第 $cycle 轮)...';
      echo '当前工作目录: \$(pwd)';
      { ./scripts/$SCRIPT_NAME ./temp/single/collect_data; touch $SAVE_DONE_FILE; } 2>&1 | tee -a $LOG_DIR/save.log;
      echo '$SCRIPT_NAME 完成 (第 $cycle 轮)，等待2秒后关闭...';
      sleep 1;
      " &
    sleep 0.5

    echo "等待第 $cycle 轮 $SCRIPT_NAME 和 $PUB_TITLE 运行完成..."
    timeout_counter=0
    task_stuck=false
    

    # 检查 Save 和 Pub 终端是否运行完成 
    while [ ! -f $SAVE_DONE_FILE ] || [ ! -f $PUB_COMMAND_DONE_FILE ]; do
        sleep 1
        timeout_counter=$((timeout_counter + 1))
        
        save_status=""
        pub_status=""
        if [ -f $SAVE_DONE_FILE ]; then
            save_status="✓"
        else
            save_status="⏳"
        fi
        if [ -f $PUB_COMMAND_DONE_FILE ]; then
            pub_status="✓"
        else
            pub_status="⏳"
        fi
        echo "第 $cycle 轮状态: $SCRIPT_NAME $save_status | $PUB_TITLE $pub_status (${timeout_counter}/${max_timeout}s)"
        
        if [ $timeout_counter -ge $max_timeout ]; then
            echo "警告：第 $cycle 轮任务运行超过 ${max_timeout} 秒，判定为卡住状态"
            echo "开始清理程序启动后创建的所有文件夹..."
            
            # 强制关闭卡住的终端
            [ -f $CYCLE_PID1 ] && kill -9 $(cat $CYCLE_PID1) 2>/dev/null
            [ -f $CYCLE_PID2 ] && kill -9 $(cat $CYCLE_PID2) 2>/dev/null
            
            # 删除程序启动后创建的所有文件夹
            if [ -d "./temp/single/collect_data" ] && [ -f "$PROGRAM_START_DIRS" ]; then
                # 获取当前collect_data目录中的文件夹列表
                CURRENT_ALL_DIRS="/tmp/current_all_dirs.txt"
                find ./temp/single/collect_data -maxdepth 1 -type d ! -path ./temp/single/collect_data | sort > "$CURRENT_ALL_DIRS"
                
                # 找出程序启动后新增的所有文件夹
                PROGRAM_NEW_DIRS=$(comm -13 "$PROGRAM_START_DIRS" "$CURRENT_ALL_DIRS")
                
                deleted_count=0
                if [ -n "$PROGRAM_NEW_DIRS" ]; then
                    echo "程序启动后创建的所有文件夹："
                    echo "$PROGRAM_NEW_DIRS"
                    
                    # 删除所有符合数字命名规则的新文件夹
                    while IFS= read -r dir; do
                        if [ -d "$dir" ] && [[ "$dir" =~ ^\./temp/single/collect_data/[0-9]+$ ]]; then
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
                
                # 清理临时文件
                rm -f "$CURRENT_ALL_DIRS"
            else
                echo "警告: save_data 目录不存在或程序启动记录文件丢失"
            fi
          
            
            # 清理PID文件和标记文件
            rm -f $CYCLE_PID1 $CYCLE_PID2 $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE
            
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
        echo "第 $cycle 轮 $SCRIPT_NAME 和 $PUB_TITLE 均已完成"
      
        rm -f $CYCLE_PID1 $CYCLE_PID2 $SAVE_DONE_FILE $PUB_COMMAND_DONE_FILE

        echo "第 $cycle 轮（类型 $TASK_TYPE）完成，等待0.5秒后启动下一轮..."
        sleep 2
    fi
  done
fi

echo "当前任务组已采集完成！"
exit 0

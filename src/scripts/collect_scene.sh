#!/bin/bash

SRC_DIR="$1"
SCENE_DIR="$2"
SAVE_DATA_DIR="$3"
TASK_GROUPS_NUM="$4"
TARGETS_NUM="$5"
FILES_PER_TASK="$6"
START_ID="$7"
UNITY_PID="$8"

TEMP_DIR="$SRC_DIR/temp" # 临时文件目录
rm -rf "$TEMP_DIR" && mkdir -p "$TEMP_DIR"

TASK_DIR="$TEMP_DIR/single/tasks"
ALL_TASK_FILE="$TASK_DIR/all_task.txt" # 所有任务组文件 (临时)
TASK_FILE="$TEMP_DIR/single/task.txt" # 当前任务组文件 (临时)

TEMP_SAVE_DATA_DIR="$TEMP_DIR/single/collect_data" # 当前任务组数据保存目录 (临时)
SAVE_ALL_DATA_DIR="$TEMP_DIR/save_data"  # 所有任务组数据保存目录 (临时)
rm -rf "$TEMP_SAVE_DATA_DIR" "$SAVE_ALL_DATA_DIR"
mkdir -p "$TEMP_SAVE_DATA_DIR" "$SAVE_ALL_DATA_DIR"

echo "$SCENE_DIR" > "$TEMP_DIR/single/scene.txt"  # 场景目录
SCENE_NAME=$(basename "$SCENE_DIR")  # 场景名称
SCENE_TYPE=$(basename "$(dirname "$SCENE_DIR")")  # 场景类型
DATASETS_DIR=$(dirname "$(dirname "$SCENE_DIR")")  # 数据集目录
SAVE_SCENE_DIR="$SAVE_DATA_DIR/$SCENE_TYPE/$SCENE_NAME"  # 场景数据保存目录


echo -e "====================================================="
echo -e "                 当前场景参数配置"
echo -e "====================================================="
echo -e "数据集目录: $DATASETS_DIR"echo -e "采集数据保存目录: $SAVE_DATA_DIR"echo -e "场景类型: $SCENE_TYPE"echo -e "场景名称: $SCENE_NAME"echo -e "\n\n"



# 解压缩 3DGS 文件 (if necessary)
COMPRESSED_PLY_FILE="$SCENE_DIR/3dgs_compressed.ply"
PLY_FILE="$SCENE_DIR/3dgs.ply"

if [ ! -f "$COMPRESSED_PLY_FILE" ]; then
    echo -e "3dgs_compressed.ply 文件不存在！"    exit 7

elif [ -f "$PLY_FILE" ]; then
    echo -e "3dgs.ply 文件已存在于 $SCENE_DIR，跳过生成！"    echo -e "文件信息: $(ls -lh "$PLY_FILE")\n"
else
    echo "未找到 3dgs.ply 文件，开始生成..."
    splat-transform $COMPRESSED_PLY_FILE $PLY_FILE

    # sudo docker run --rm \
    #     -v "$SCENE_DIR:/workspace" \
    #     splat-transform \
    #     /workspace/3dgs_compressed.ply \
    #     /workspace/3dgs.ply
      
    if [ -f "$PLY_FILE" ]; then
        echo -e "3dgs.ply 文件生成成功！"        echo -e "文件大小: $(ls -lh "$PLY_FILE" | awk '{print $5}')\n\n"    else
        echo -e "3dgs.ply 文件生成失败！"        exit 7
    fi
fi


# 切换 Unity 场景
if [ -n "$UNITY_PID" ]; then
    echo -e "\n正在尝试切换到 Unity 场景: $SCENE_NAME"    source ./scripts/unity_comm.sh "$SRC_DIR"  # 加载 Unity 通信函数

    MAX_ATTEMPTS=10
    ATTEMPT=1
    SCENE_SWITCHED=false

    while [ $ATTEMPT -le $MAX_ATTEMPTS ] && [ "$SCENE_SWITCHED" = false ]; do
        echo -e "尝试第 $ATTEMPT/$MAX_ATTEMPTS 次..."
        # 激活 Unity 窗口
        if activate_unity $UNITY_PID; then
            echo -e "Unity 窗口激活成功"            
            # 发送场景切换请求
            if switch_unity_scene "$DATASETS_DIR" "$SCENE_TYPE" "$SCENE_NAME"; then
                echo -e "发送场景切换请求成功！"                
                # 等待场景切换完成
                echo "等待 Unity 场景切换完成..."                if wait_for_scene_switch; then
                    echo -e "Unity 场景切换成功！\n"                    SCENE_SWITCHED=true
                else
                    echo -e "Unity 场景切换超时！"                fi
            else
                echo -e "发送场景切换请求失败！"            fi
        else
            echo -e "Unity 窗口激活失败！"        fi
        
        if [ "$SCENE_SWITCHED" = false ] && [ $ATTEMPT -lt $MAX_ATTEMPTS ]; then
            echo -e "重新尝试切换场景...\n"            sleep 1
        fi
        
        ATTEMPT=$((ATTEMPT + 1))
    done

    if [ "$SCENE_SWITCHED" = false ]; then
        echo -e "Unity 场景切换失败！\n"        exit 7
    fi

else
    echo -e "\nUnity 被设置为不启动，跳过场景切换！\n\n"fi



# 生成目标点
rm -rf "$TASK_DIR"
mkdir -p "$TASK_DIR"
python3 gs_dev/Nav-Targets_Generator/targets_generator.py $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $TASK_DIR $START_ID

# bash ./scripts/nav-targets_generator.sh $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $TASK_DIR $START_ID


if [ ! -f "$ALL_TASK_FILE" ]; then
    echo -e "错误: $ALL_TASK_FILE 文件不存在！"    echo -e "跳过场景: $SCENE_NAME\n\n"    exit 3
fi

TOTAL_LINES=$(awk 'END {print NR}' "$ALL_TASK_FILE")
echo "all_task.txt 总行数: $TOTAL_LINES"
VALID_GROUPS_NUM=$((TOTAL_LINES / (TARGETS_NUM + 2)))
echo "生成的有效任务组数量: $VALID_GROUPS_NUM"
if [ $VALID_GROUPS_NUM -lt $TASK_GROUPS_NUM ]; then
    echo -e "错误：生成的有效任务组数量不足！"    echo -e "当前任务组数量: $VALID_GROUPS_NUM/$TASK_GROUPS_NUM"    exit 3
fi



echo "=============== 开始数据采集 ==============="echo "开始时间: $(date)"echo "开始解析任务数据格式..."
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1


# 预扫描计算任务组数
TASK_GROUPS=0
CURRENT_LINE=1

while [ $CURRENT_LINE -le $TOTAL_LINES ]; do
    LINE_CONTENT=$(sed -n "${CURRENT_LINE}p" "$ALL_TASK_FILE")
    
    # 跳过空行
    if [ -z "$LINE_CONTENT" ]; then 
        echo "跳过第 $CURRENT_LINE 行（空行）"        CURRENT_LINE=$((CURRENT_LINE + 1))
        continue
    fi

    # 跳过数字行和数据行
    if [[ "$LINE_CONTENT" =~ ^[0-9]+$ ]]; then 
        DATA_LINES="$LINE_CONTENT"
        TASK_GROUPS=$((TASK_GROUPS + 1))
        echo "找到任务组 $TASK_GROUPS: 包含 $DATA_LINES 行数据（从第 $CURRENT_LINE 行开始）"        CURRENT_LINE=$((CURRENT_LINE + DATA_LINES + 1)) 
    else
        echo "警告: 第 $CURRENT_LINE 行不是有效的数字: $LINE_CONTENT"        CURRENT_LINE=$((CURRENT_LINE + 1))
    fi
done

echo "总任务组数: $TASK_GROUPS"

# 循环处理每个任务组
START_GROUP=0
CURRENT_LINE=1
current_group=0
TIMEOUT_FLAG="false"
INTERRUPT_FLAG="false"

while [ $current_group -lt $TASK_GROUPS ] && [ $CURRENT_LINE -le $TOTAL_LINES ]; do 
    # 跳过空行
    LINE_CONTENT=$(sed -n "${CURRENT_LINE}p" "$ALL_TASK_FILE") 
    if [ -z "$LINE_CONTENT" ]; then
        echo "跳过第 $CURRENT_LINE 行（空行）"        CURRENT_LINE=$((CURRENT_LINE + 1))
        continue
    fi
    
    # 开始处理任务组
    if [[ "$LINE_CONTENT" =~ ^[0-9]+$ ]]; then
        current_group=$((current_group + 1))

        # 检查当前任务组编号是否小于 START_GROUP
        if [ $current_group -lt $START_GROUP ]; then 
            echo "跳过第 $current_group 个任务组"            CURRENT_LINE=$((CURRENT_LINE + LINE_CONTENT + 1))
            continue
        fi

        # 读取当前任务组数据的行数 (数字行)
        DATA_LINES="$LINE_CONTENT"
        echo -e "\n[$(date)] 处理第 $current_group/$TASK_GROUPS 个任务组"        echo "当前任务组包含 $DATA_LINES 行数据"        
        # 提取整个数据块（包括数字行）到 task.txt
        END_LINE=$((CURRENT_LINE + DATA_LINES))
        sed -n "${CURRENT_LINE},${END_LINE}p" "$ALL_TASK_FILE" > "$TASK_FILE"
        echo "已将第 $CURRENT_LINE-$END_LINE 行数据写入 task.txt"        echo "task.txt 内容:"        cat "$TASK_FILE"
        # 计算目标文件数量 (任务组数量 * 每个任务组执行次数)
        TARGET_FILES=$((FILES_PER_TASK * (DATA_LINES-1))) 
        echo "任务组 $current_group 目标文件数: $TARGET_FILES (每个任务 $FILES_PER_TASK 个文件)"
        # 循环执行直到当前任务组收集到足够文件 (TARGET_FILES)
        cycle=1
        while true; do
            # 获取当前 save_data 目录中的文件夹数量
            if [ -d "$TEMP_SAVE_DATA_DIR" ]; then
                CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" | wc -l)
            else
                CURRENT_FILES=0
            fi
            
            echo -e "\n[$(date)] 任务组 $current_group - 第 $cycle 次执行"            echo "当前 save_data 中文件数: $CURRENT_FILES / $TARGET_FILES"            
            # 检查是否已收集足够文件
            if [ $CURRENT_FILES -ge $TARGET_FILES ]; then
                echo "已收集到 $CURRENT_FILES 个文件，目标为 $TARGET_FILES 个"                
                # 如果文件数量超过目标，则删除多余的文件夹
                if [ $CURRENT_FILES -gt $TARGET_FILES ]; then 
                    EXCESS_FILES=$((CURRENT_FILES - TARGET_FILES))
                    echo "文件数量超过目标 $EXCESS_FILES 个，开始删除多余文件夹..."                    
                    cd "$TEMP_SAVE_DATA_DIR" || exit 1
                    FOLDER_LIST=($(ls -1d */ 2>/dev/null | sed 's/\///g' | grep '^[0-9]\+$' | sort -n))
                    
                    for ((i=0; i<EXCESS_FILES; i++)); do
                        if [ ${#FOLDER_LIST[@]} -gt 0 ]; then
                            LAST_INDEX=$((${#FOLDER_LIST[@]} - 1 - i))
                            if [ $LAST_INDEX -ge 0 ]; then
                                FOLDER_TO_DELETE="${FOLDER_LIST[$LAST_INDEX]}"
                                echo "删除多余文件夹: $FOLDER_TO_DELETE"                                rm -rf "$FOLDER_TO_DELETE"
                            fi
                        fi
                    done

                    CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" | wc -l)
                    echo "删除后剩余文件数: $CURRENT_FILES"                    cd "$SRC_DIR" || exit 1
                fi
                
                # 如果文件数量等于目标数量，则跳出循环，处理下一个任务组
                echo "已收集足够文件，跳出执行循环！"                break
            fi
        
            # 启动 collect_group.sh
            (
                cd "$SRC_DIR" || exit 1
                ./scripts/collect_group.sh
            )

            # 处理 collect_group.sh 退出码
            EXIT_CODE=$?
            if [ $EXIT_CODE -eq 0 ]; then
                echo -e "[$(date)] 任务组 $current_group | 第 $cycle 次执行正常退出！\n"
            elif [ $EXIT_CODE -eq 1 ]; then
                echo -e "[$(date)] 任务组 $current_group | 第 $cycle 次执行采集超时！\n"                TIMEOUT_FLAG="true"  
                break 2

            elif [ $EXIT_CODE -eq 130 ]; then
                echo -e "[$(date)] 任务组 $current_group | 第 $cycle 次执行被用户中断！\n"                INTERRUPT_FLAG="true"  
                break 2
            else 
                echo -e "[$(date)] 任务组 $current_group | 第 $cycle 次执行出现异常错误！ (退出码: $EXIT_CODE) \n"                exit 99
            fi

            echo -e "[$(date)] 等待1秒后检查文件数量..."            sleep 1
            
            cycle=$((cycle + 1))
        done

        # 归档当前任务组数据 (single/collect_data --> save_data)
        ./scripts/organize_save_data.sh $((DATA_LINES-1)) "$TEMP_SAVE_DATA_DIR" "$SAVE_ALL_DATA_DIR"
        echo -e "[$(date)] 任务组 $current_group 的执行已完成，共执行了 $((cycle-1)) 次！"        rm -rf "$TEMP_SAVE_DATA_DIR"/*

        # 更新 CURRENT_LINE 以处理下一个任务组
        CURRENT_LINE=$((CURRENT_LINE + DATA_LINES + 1))
        if [ $current_group -lt $TASK_GROUPS ]; then
            echo -e "[$(date)] 等待0.5秒后处理下一个任务组..."            sleep 0.5
        fi

    else
        # 如果 all_tasks.txt 当前行不是数字行，则跳过
        CURRENT_LINE=$((CURRENT_LINE + 1)) 
    fi
done


# 检查任务组处理循环结束信息
if [ "$INTERRUPT_FLAG" = "true" ] || [ "$TIMEOUT_FLAG" = "true" ]; then

    # 裁剪 tasks 文件夹中的数据 (保留前 valid_group_num 个任务组数据)
    valid_group_num=$((current_group - 1))
    if [ $valid_group_num -gt 0 ]; then
        echo -e "[$(date)] 需要保留 $valid_group_num 个已采集完毕的任务组数据！"
        # all_task.txt
        if [ -f "$ALL_TASK_FILE" ]; then
            TEMP_TASK_FILE="$TASK_DIR/all_task_tmp.txt"
            > "$TEMP_TASK_FILE"
            
            groups_processed=0
            line_num=1
            
            while [ $groups_processed -lt $valid_group_num ] && [ $line_num -le $TOTAL_LINES ]; do
                line_content=$(sed -n "${line_num}p" "$ALL_TASK_FILE")
                
                if [[ "$line_content" =~ ^[0-9]+$ ]]; then
                    data_lines="$line_content"
                    end_line=$((line_num + data_lines))
                    sed -n "${line_num},${end_line}p" "$ALL_TASK_FILE" >> "$TEMP_TASK_FILE"
                    line_num=$((end_line + 1))
                    groups_processed=$((groups_processed + 1))
                else
                    line_num=$((line_num + 1))
                fi
            done
            
            mv "$TEMP_TASK_FILE" "$ALL_TASK_FILE"
            echo -e "[$(date)] 已裁剪 all_task.txt！"
        else
          echo -e "[$(date)] all_task.txt 文件不存在，跳过裁剪！"        fi


        # prompts.txt
        PROMPTS_FILE="$TASK_DIR/prompts.txt"
        if [ -f "$PROMPTS_FILE" ]; then
            TEMP_PROMPTS_FILE="$TASK_DIR/prompts_tmp.txt"
            > "$TEMP_PROMPTS_FILE"
            
            group_count=0
            while IFS= read -r line; do
                if [[ "$line" =~ ^Group\ ([0-9]+) ]]; then
                    group_count=$((group_count + 1))

                    if [ $group_count -gt $valid_group_num ]; then
                        break
                    fi
                fi
                
                if [ $group_count -gt 0 ] && [ $group_count -le $valid_group_num ]; then
                    echo "$line" >> "$TEMP_PROMPTS_FILE"
                fi
            done < "$PROMPTS_FILE"
            
            mv "$TEMP_PROMPTS_FILE" "$PROMPTS_FILE"
            echo -e "[$(date)] 已裁剪 prompts.txt！"
        else
            echo -e "[$(date)] prompts.txt 文件不存在，跳过裁剪！"        fi


        # floor_plan.png
        floor_plan_files=($(find "$TASK_DIR" -name "floor_plan_*.png" -type f | sort -V))
        if [ ${#floor_plan_files[@]} -gt 0 ]; then 
            for ((i=valid_group_num; i<${#floor_plan_files[@]}; i++)); do
                rm -f "${floor_plan_files[i]}"
            done
            echo -e "[$(date)] 已裁剪 floor_plan.png 文件！"        else
            echo -e "[$(date)] 没有找到 floor_plan.png 文件！"        fi

        # floor_plan.pickle
        floor_plan_pickle_files=($(find "$TASK_DIR" -name "floor_plan_*.pickle" -type f | sort -V))
        if [ ${#floor_plan_pickle_files[@]} -gt 0 ]; then 
            for ((i=valid_group_num; i<${#floor_plan_pickle_files[@]}; i++)); do
                rm -f "${floor_plan_pickle_files[i]}"
            done
            echo -e "[$(date)] 已裁剪 floor_plan.pickle 文件！"        else
            echo -e "[$(date)] 没有找到 floor_plan.pickle 文件！"        fi

    else
        echo -e "[$(date)] 不存在已采集完毕的任务组，直接跳过当前场景！"        if [ "$TIMEOUT_FLAG" = "true" ]; then
            exit 5
        elif [ "$INTERRUPT_FLAG" = "true" ]; then
            exit 9
        fi
    fi

else
    echo -e "\n[$(date)] 所有任务组处理完成！"fi


# 将 tasks 文件夹中的所有数据复制到 save_data 中
echo -e "[$(date)] 正在将 tasks 文件夹复制到 save_data 文件夹中..."cp -r "$TASK_DIR" "$SAVE_ALL_DATA_DIR"
echo -e "[$(date)] 复制完成！"

# 获取 save_data 文件夹中任务组的最大编号
if [ -d "$SAVE_SCENE_DIR" ]; then
    echo -e "\n[$(date)] 目录 $SAVE_SCENE_DIR 已存在，继续添加任务组..."    
    MAX_NUM=0
    for dir in "$SAVE_SCENE_DIR"/[0-9]*/; do
        [ -d "$dir" ] || continue
        dir_name=$(basename "$dir")
        [[ "$dir_name" =~ ^[0-9]+$ ]] || continue
        num=$((10#$dir_name))
        [ $num -gt $MAX_NUM ] && MAX_NUM=$num
    done
    
    START_NUM=$((MAX_NUM + 1))
    
else
    mkdir -p "$SAVE_SCENE_DIR"
    START_NUM=1
    echo -e "\n[$(date)] 创建新目录 $SAVE_SCENE_DIR"fi


# 将 save_data 文件夹中的所有数据移动到指定保存目录，同时处理各个文件夹的编号
if [ -d "$SAVE_ALL_DATA_DIR" ] && [ "$(ls -A "$SAVE_ALL_DATA_DIR" 2>/dev/null)" ]; then
    COUNTER=$START_NUM
    
    # 处理 Group(1,2,3...) 文件夹
    for source_dir in $(find "$SAVE_ALL_DATA_DIR" -maxdepth 1 -type d -name "[0-9]*" | sort -V); do
        if [ "$source_dir" != "$SAVE_ALL_DATA_DIR" ]; then
            TARGET_DIR="$SAVE_SCENE_DIR/$COUNTER"
            echo "[$(date)] 移动: $(basename "$source_dir") → $COUNTER"            mv "$source_dir" "$TARGET_DIR"
            ((COUNTER++))
        fi
    done
    echo -e "[$(date)] 移动完成！新增任务组编号: $START_NUM-$((COUNTER-1))"    
    # 处理 tasks 文件夹
    SRC_TASKS="$SAVE_ALL_DATA_DIR/tasks"
    TARGET_TASKS="$SAVE_SCENE_DIR/tasks"
    
    if [ -d "$SRC_TASKS" ]; then
        mkdir -p "$TARGET_TASKS"

        # all_tasks.txt
        [ -f "$SRC_TASKS/all_task.txt" ] && cat "$SRC_TASKS/all_task.txt" >> "$TARGET_TASKS/all_task.txt"

        # prompts.txt
        [ -f "$SRC_TASKS/prompts.txt" ] && cat "$SRC_TASKS/prompts.txt" >> "$TARGET_TASKS/prompts.txt"

        # floor_plan.png
        mv "$SRC_TASKS"/floor_plan_*.png "$TARGET_TASKS"/ 2>/dev/null || :

        # floor_plan.pickle
        mv "$SRC_TASKS"/floor_plan_*.pickle "$TARGET_TASKS"/ 2>/dev/null || :

        echo -e "[$(date)] 已更新 tasks 目录中的文本文件！"    fi
    
else
    echo -e "[$(date)] 源目录 $SAVE_ALL_DATA_DIR 不存在或为空！"fi


# 打印结束信息
if [ "$INTERRUPT_FLAG" = "true" ]; then
    echo -e "\n[$(date)] 程序被用户终止，提前结束采集！"    exit 9

elif [ "$TIMEOUT_FLAG" = "true" ]; then
    echo -e "\n[$(date)] 当前场景 $SCENE_NAME 采集超时，提前结束采集！"    exit 5

else 
    echo -e "\n[$(date)] 当前场景 $SCENE_NAME 已采集完成！"    exit 0
fi
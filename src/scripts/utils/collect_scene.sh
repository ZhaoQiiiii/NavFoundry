#!/bin/bash

# 参数配置
SRC_DIR="$1"
SCENE_DIR="$2"
STAGING_DATA_DIR="$3"
TARGET_TYPE="$4"
YAW_MODE="$5"
TASK_GROUPS_NUM="$6"
EXECUTIONS_NUM="$7"
TARGETS_NUM="$8"
START_ID="$9"

trap '' PIPE
SIG_RECEIVED=false
trap 'SIG_RECEIVED=true' SIGINT

TEMP_DIR="$SRC_DIR/temp" # 临时文件目录
rm -rf "$TEMP_DIR" && mkdir -p "$TEMP_DIR"

TEMP_SAVE_DATA_DIR="$TEMP_DIR/collect_data" # 当前任务组数据保存目录 (临时)
rm -rf "$TEMP_SAVE_DATA_DIR"
mkdir -p "$TEMP_SAVE_DATA_DIR"

SCENE_PLANS_DIR="$TEMP_SAVE_DATA_DIR/scene_plans"
ALL_TASK_FILE="$SCENE_PLANS_DIR/all_tasks.txt" # 所有任务组文件 (临时)
export TASK_FILE="$TEMP_DIR/task.txt"  # 当前任务组文件 (临时)

echo "$SCENE_DIR" > "$TEMP_DIR/scene.txt"  # 场景目录
SCENE_NAME=$(basename "$SCENE_DIR")  # 场景名称
DATASET_NAME=$(basename "$(dirname "$SCENE_DIR")")  # 数据集名称
DATASETS_DIR=$(dirname "$(dirname "$SCENE_DIR")")  # 数据集目录
SAVE_SCENE_DIR="$STAGING_DATA_DIR/$DATASET_NAME/$SCENE_NAME/$TARGET_TYPE"  # 场景数据暂存目录


# 生成指定类型目标点
rm -rf "$SCENE_PLANS_DIR"
mkdir -p "$SCENE_PLANS_DIR"

echo -e "[$(date)] 开始生成 $TARGET_TYPE 目标点 (目标组数: $TASK_GROUPS_NUM)"
bash "$SRC_DIR/scripts/utils/targets_generator.sh" \
  "$TARGET_TYPE" $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $SCENE_PLANS_DIR $START_ID
GEN_EXIT_CODE=$?

if [ $GEN_EXIT_CODE -eq 130 ]; then
    echo -e "[$(date)] 用户在目标点生成阶段中断，终止采集！"
    exit 99
fi

if [ ! -f "$ALL_TASK_FILE" ]; then
    echo -e "[$(date)] 错误: $ALL_TASK_FILE 文件不存在！"
    echo -e "[$(date)] 跳过场景: $SCENE_NAME\n"
    exit 4
fi

# 将任务文件全部读入数组
TOTAL_LINES=$(awk 'END {print NR}' "$ALL_TASK_FILE")
mapfile -t ALL_LINES < "$ALL_TASK_FILE"

GROUP_HEADERS=()
for ((i=0; i<TOTAL_LINES; i++)); do
    [[ "${ALL_LINES[$i]}" =~ ^Group\  ]] && GROUP_HEADERS+=($((i+1)))
done
GROUP_HEADERS+=($((TOTAL_LINES + 1)))

VALID_GROUPS_NUM=$((${#GROUP_HEADERS[@]} - 1))
TASK_GROUPS=$VALID_GROUPS_NUM

if [ $VALID_GROUPS_NUM -lt $TASK_GROUPS_NUM ]; then
    echo -e "[$(date)] 错误：有效任务组数量不足 ($VALID_GROUPS_NUM/$TASK_GROUPS_NUM)"
    exit 4
fi

echo -e "[$(date)] 成功生成 $VALID_GROUPS_NUM/$TASK_GROUPS_NUM 组目标点！"


# 循环处理每个任务组
START_GROUP=0
CURRENT_LINE=1
CURRENT_GROUP=0

UNCOLLECTED_GROUPS_FILE="$TEMP_DIR/uncollected_groups.txt"
> "$UNCOLLECTED_GROUPS_FILE"

SUCCESSFUL_GROUPS=0
FAILED_GROUPS=0

INTERRUPT_FLAG="false"
PLANNER_CRASH="false"

while [ $CURRENT_GROUP -lt $TASK_GROUPS ] && [ $CURRENT_LINE -le $TOTAL_LINES ]; do
    # 跳过空行
    LINE_CONTENT="${ALL_LINES[$((CURRENT_LINE - 1))]}"
    if [ -z "$LINE_CONTENT" ]; then
        CURRENT_LINE=$((CURRENT_LINE + 1))
        continue
    fi

    # 开始处理任务组
    if [[ "$LINE_CONTENT" =~ ^Group\ ([0-9]+) ]]; then
        CURRENT_GROUP=$((CURRENT_GROUP + 1))

        # 检查当前任务组编号是否小于 START_GROUP
        if [ $CURRENT_GROUP -lt $START_GROUP ]; then
            CURRENT_LINE=${GROUP_HEADERS[$CURRENT_GROUP]}
            continue
        fi

        # 读取当前任务组数据（根据相邻 Group header 间距自动推断行数）
        DATA_LINES=$((${GROUP_HEADERS[$CURRENT_GROUP]} - CURRENT_LINE - 1))

        # pattern 模式: 解析 #P 标记, 拆分子图案
        IS_PATTERN_MODE=false
        P_NAMES=()
        P_LINES=()
        P_COUNT=0
        if [ "$TARGET_TYPE" = "pattern" ]; then
            printf '%s\n' "${ALL_LINES[@]:$CURRENT_LINE:$DATA_LINES}" > "$TEMP_DIR/group_data.txt"
            line_no=0
            while IFS= read -r line; do
                line_no=$((line_no + 1))
                if [[ "$line" == "#P "* ]]; then
                    P_LINES+=($line_no)
                    P_NAMES+=("${line#\#P }")
                fi
            done < "$TEMP_DIR/group_data.txt"
            P_COUNT=${#P_LINES[@]}
            if [ $P_COUNT -gt 0 ]; then
                IS_PATTERN_MODE=true
            fi
        fi

        # 计算目标文件数量
        if [ "$IS_PATTERN_MODE" = true ]; then
            TARGET_FILES=$P_COUNT
            ORGANIZE_FILES_PER_GROUP=$P_COUNT
            COLLECT_MODE="continuous"
        elif IS_DISCRETE_TASK; then
            TARGET_FILES=$((EXECUTIONS_NUM * TARGETS_IN_GROUP))
            TARGETS_IN_GROUP=$((DATA_LINES - 1))
            ORGANIZE_FILES_PER_GROUP=$TARGETS_IN_GROUP
            COLLECT_MODE="discrete"
        else
            TARGET_FILES=$EXECUTIONS_NUM
            TARGETS_IN_GROUP=$((DATA_LINES - 1))
            ORGANIZE_FILES_PER_GROUP=$EXECUTIONS_NUM
            COLLECT_MODE="continuous"
        fi

        # 循环执行直到当前任务组收集到足够文件
        cycle=1
        while true; do
            # 获取当前 collect_data 目录中的文件夹数量
            if [ -d "$TEMP_SAVE_DATA_DIR" ]; then
                CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" ! -name "scene_plans" | wc -l)
            else
                CURRENT_FILES=0
            fi

            echo
            if [ "$IS_PATTERN_MODE" = true ]; then
                SUB_IDX=$CURRENT_FILES
                P_NAME="${P_NAMES[$SUB_IDX]}"
                echo -e "[$(date)] 任务组 $CURRENT_GROUP - 第 $cycle 次执行 ($P_NAME)"
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP - 第 $cycle 次执行"
            fi
            echo -e "[$(date)] 当前 collect_data 中文件数: $CURRENT_FILES / $TARGET_FILES"
            
            # 检查是否已收集足够文件
            if [ $CURRENT_FILES -ge $TARGET_FILES ]; then
                echo "[$(date)] 已收集到 $CURRENT_FILES 个文件，目标为 $TARGET_FILES 个"
                # 如果文件数量超过目标，则删除多余的文件夹
                if [ $CURRENT_FILES -gt $TARGET_FILES ]; then
                    EXCESS_FILES=$((CURRENT_FILES - TARGET_FILES))
                    echo "[$(date)] 文件数量超过目标 $EXCESS_FILES 个，开始删除多余文件夹..."
                    cd "$TEMP_SAVE_DATA_DIR" || exit 404
                    FOLDER_LIST=($(ls -1d */ 2>/dev/null | sed 's/\///g' | grep '^[0-9]\+$' | sort -n))

                    for ((i=0; i<EXCESS_FILES; i++)); do
                        if [ ${#FOLDER_LIST[@]} -gt 0 ]; then
                            LAST_INDEX=$((${#FOLDER_LIST[@]} - 1 - i))
                            if [ $LAST_INDEX -ge 0 ]; then
                                FOLDER_TO_DELETE="${FOLDER_LIST[$LAST_INDEX]}"
                                echo "[$(date)] 删除多余文件夹: $FOLDER_TO_DELETE"
                                rm -rf "$FOLDER_TO_DELETE"
                            fi
                        fi
                    done

                    CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" ! -name "scene_plans" | wc -l)
                    cd "$SRC_DIR" || exit 404
                fi

                # 如果文件数量等于目标数量，则跳出循环，处理下一个任务组
                echo "已收集足够文件，跳出执行循环！"
                break
            fi

            # 提取当前任务组数据写入 task.txt
            if [ "$IS_PATTERN_MODE" = true ]; then
                # pattern 模式: 提取当前子图案数据
                SUB_IDX=$CURRENT_FILES
                P_NAME="${P_NAMES[$SUB_IDX]}"
                start_line=$((P_LINES[$SUB_IDX] + 1))
                if [ $((SUB_IDX + 1)) -lt $P_COUNT ]; then
                    end_line=$((P_LINES[$((SUB_IDX + 1))] - 1))
                else
                    end_line=$DATA_LINES
                fi
                lines_to_extract=$((end_line - start_line + 1))
                if [ $lines_to_extract -gt 0 ]; then
                    tail -n +$start_line "$TEMP_DIR/group_data.txt" | head -n $lines_to_extract > "$TASK_FILE"
                fi
            else
                # 非 pattern 模式: 将当前任务组数据（init行 + 目标行）直接写入 task.txt
                printf '%s\n' "${ALL_LINES[@]:$CURRENT_LINE:$DATA_LINES}" > "$TASK_FILE"
            fi

            # 启动 collect_group.sh
            (
                cd "$SRC_DIR" || exit 404
                "$SRC_DIR/scripts/utils/collect_group.sh" "$SRC_DIR" "$COLLECT_MODE" "$YAW_MODE"
            )

            # 处理 collect_group.sh 退出码
            EXIT_CODE=$?
            if [ $EXIT_CODE -eq 0 ]; then
                if [ "$IS_PATTERN_MODE" = true ]; then
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP | $P_NAME 正常退出！"
                else
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行正常退出！"
                fi
            elif [ $EXIT_CODE -eq 1 ]; then
                if [ "$IS_PATTERN_MODE" = true ]; then
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP | $P_NAME 采集超时！"
                else
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行采集超时！"
                fi
                GROUP_TIMEOUT="true"
                break

            elif [ $EXIT_CODE -eq 130 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行被用户中断！"
                INTERRUPT_FLAG="true"
                break 2
            elif [ $EXIT_CODE -eq 3 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行: 轨迹规划器节点崩溃！"
                PLANNER_CRASH="true"
                break 2
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行出现异常错误！"
                exit 404
            fi

            echo -e "[$(date)] 等待 1 秒后检查文件数量..."
            sleep 1
            if [ "$SIG_RECEIVED" = true ]; then
                echo -e "[$(date)] 用户在等待期间中断！"
                INTERRUPT_FLAG="true"
                break 2
            fi

            cycle=$((cycle + 1))
        done

        # 处理内层循环结束：区分成功/超时
        if [ "$GROUP_TIMEOUT" = "true" ]; then
            echo -e "[$(date)] 任务组 $CURRENT_GROUP 超时，丢弃残余数据，记录并继续"
            # 提取当前任务组的实际组号并记录
            local_seq=1
            for _line in "${ALL_LINES[@]}"; do
                if [[ "$_line" =~ ^Group\ ([0-9]+) ]]; then
                    if [ $local_seq -eq $CURRENT_GROUP ]; then
                        echo "${BASH_REMATCH[1]}" >> "$UNCOLLECTED_GROUPS_FILE"
                        break
                    fi
                    local_seq=$((local_seq + 1))
                fi
            done
            find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
            FAILED_GROUPS=$((FAILED_GROUPS + 1))
            GROUP_TIMEOUT="false"
        else
            # 归档当前任务组数据 (collect_data --> staging_data)
            bash "$SRC_DIR/scripts/utils/data_manager.sh" organize --files-per-group $ORGANIZE_FILES_PER_GROUP --source-dir "$TEMP_SAVE_DATA_DIR" --target-dir "$SAVE_SCENE_DIR"
            echo -e "[$(date)] 任务组 $CURRENT_GROUP 的执行已完成，共执行了 $((cycle-1)) 次！"
            find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
            SUCCESSFUL_GROUPS=$((SUCCESSFUL_GROUPS + 1))
        fi

        # 更新 CURRENT_LINE 以处理下一个任务组
        CURRENT_LINE=${GROUP_HEADERS[$CURRENT_GROUP]}
        if [ $CURRENT_GROUP -lt $TASK_GROUPS ]; then
            echo -e "[$(date)] 等待 0.5 秒后处理下一个任务组..."
            sleep 0.5
            if [ "$SIG_RECEIVED" = true ]; then
                echo -e "[$(date)] 用户在任务组间隔期间中断！"
                INTERRUPT_FLAG="true"
                CURRENT_GROUP=$((CURRENT_GROUP + 1))
                break
            fi
        fi

    else
        # 当前行不是任务组头，跳过
        CURRENT_LINE=$((CURRENT_LINE + 1))
    fi
done


# 采集数据转移函数
stage_scene_plans() {
    local target_plans="$SAVE_SCENE_DIR/scene_plans"
    mkdir -p "$target_plans"
    [ -f "$SCENE_PLANS_DIR/all_tasks.txt" ] && cat "$SCENE_PLANS_DIR/all_tasks.txt" >> "$target_plans/all_tasks.txt"
    [ -f "$SCENE_PLANS_DIR/prompts.txt" ] && cat "$SCENE_PLANS_DIR/prompts.txt" >> "$target_plans/prompts.txt"
    cp "$SCENE_PLANS_DIR"/floor_plan_*.png "$target_plans"/ 2>/dev/null || :
    cp "$SCENE_PLANS_DIR"/floor_plan_*.pickle "$target_plans"/ 2>/dev/null || :
}


# 采集数据后处理函数
trim_uncollected_groups() {
    local uncollected_file="$1"
    local target_plans="$2"

    declare -A remove_set
    while IFS= read -r g; do
        [[ -n "$g" ]] && remove_set["$g"]=1
    done < "$uncollected_file"

    # all_tasks.txt
    if [ -f "$target_plans/all_tasks.txt" ]; then
        local all_tasks_file="$target_plans/all_tasks.txt"
        mapfile -t ALL_TASK_TRIM_LINES < "$all_tasks_file"
        local total=${#ALL_TASK_TRIM_LINES[@]}

        # 扫描 Group header 行号
        local hdrs=()
        for ((i=0; i<total; i++)); do
            [[ "${ALL_TASK_TRIM_LINES[$i]}" =~ ^Group\  ]] && hdrs+=($i)
        done
        hdrs+=($total)

        local tmp_file="$target_plans/all_tasks_tmp.txt"
        > "$tmp_file"

        for ((g=0; g<${#hdrs[@]}-1; g++)); do
            local hdr_line="${ALL_TASK_TRIM_LINES[${hdrs[$g]}]}"
            [[ "$hdr_line" =~ ^Group\ ([0-9]+) ]]
            local group_id="${BASH_REMATCH[1]}"

            if [ -z "${remove_set[$group_id]}" ]; then
                for ((j=${hdrs[$g]}; j<${hdrs[$g+1]}; j++)); do
                    echo "${ALL_TASK_TRIM_LINES[$j]}" >> "$tmp_file"
                done
            fi
        done
        mv "$tmp_file" "$all_tasks_file"
    fi

    # prompts.txt
    if [ -f "$target_plans/prompts.txt" ]; then
        local prompts_file="$target_plans/prompts.txt"
        mapfile -t PROMPT_TRIM_LINES < "$prompts_file"
        local total=${#PROMPT_TRIM_LINES[@]}

        local hdrs=()
        for ((i=0; i<total; i++)); do
            [[ "${PROMPT_TRIM_LINES[$i]}" =~ ^Group\  ]] && hdrs+=($i)
        done
        hdrs+=($total)

        local tmp_file="$target_plans/prompts_tmp.txt"
        > "$tmp_file"

        for ((g=0; g<${#hdrs[@]}-1; g++)); do
            local hdr_line="${PROMPT_TRIM_LINES[${hdrs[$g]}]}"
            [[ "$hdr_line" =~ ^Group\ ([0-9]+) ]]
            local group_id="${BASH_REMATCH[1]}"

            if [ -z "${remove_set[$group_id]}" ]; then
                for ((j=${hdrs[$g]}; j<${hdrs[$g+1]}; j++)); do
                    echo "${PROMPT_TRIM_LINES[$j]}" >> "$tmp_file"
                done
            fi
        done
        mv "$tmp_file" "$prompts_file"
    fi

    # floor_plan files
    for ext in png pickle; do
        local files=($(find "$target_plans" -maxdepth 1 -name "floor_plan_*.$ext" -type f 2>/dev/null | sort -V))
        if [ ${#files[@]} -gt 0 ]; then
            for f in "${files[@]}"; do
                local num=$(basename "$f" | sed 's/floor_plan_//' | sed 's/\.'"$ext"'//')
                if [ -n "${remove_set[$num]}" ]; then
                    rm -f "$f"
                fi
            done
        fi
    done
}


# 处理各类采集情况
if [ "$PLANNER_CRASH" = "true" ]; then
    echo -e "[$(date)] 轨迹规划器节点崩溃，放弃当前场景！"
    echo -e "[$(date)] 正在转移已采集数据..."
    trap '' SIGINT
    
    local_seq=1
    for _line in "${ALL_LINES[@]}"; do
        if [[ "$_line" =~ ^Group\ ([0-9]+) ]]; then
            if [ $local_seq -ge $CURRENT_GROUP ] && [ $local_seq -le $TASK_GROUPS ]; then
                echo "${BASH_REMATCH[1]}" >> "$UNCOLLECTED_GROUPS_FILE"
            fi
            local_seq=$((local_seq + 1))
        fi
    done
    if [ $SUCCESSFUL_GROUPS -gt 0 ]; then
        stage_scene_plans
        if [ -s "$UNCOLLECTED_GROUPS_FILE" ]; then
            trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"
        fi
        echo -e "[$(date)] 已成功转移数据！"
    else
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移！"
    fi
    exit 3

elif [ "$INTERRUPT_FLAG" = "true" ]; then
    echo -e "[$(date)] 程序被用户中断！"
    echo -e "[$(date)] 正在转移已采集数据..."
    trap '' SIGINT
    
    local_seq=1
    for _line in "${ALL_LINES[@]}"; do
        if [[ "$_line" =~ ^Group\ ([0-9]+) ]]; then
            if [ $local_seq -ge $CURRENT_GROUP ] && [ $local_seq -le $TASK_GROUPS ]; then
                echo "${BASH_REMATCH[1]}" >> "$UNCOLLECTED_GROUPS_FILE"
            fi
            local_seq=$((local_seq + 1))
        fi
    done

    if [ $SUCCESSFUL_GROUPS -gt 0 ]; then
        stage_scene_plans
        if [ -s "$UNCOLLECTED_GROUPS_FILE" ]; then
            trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"
        fi
        echo -e "[$(date)] 已成功转移数据！"
    else
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移！"
    fi
    exit 99

elif [ $FAILED_GROUPS -gt 0 ]; then
    if [ $SUCCESSFUL_GROUPS -eq 0 ]; then
        echo -e "[$(date)] 当前场景 $SCENE_NAME 所有任务组均超时！"
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移！"
        exit 2
    fi

    echo -e "\n[$(date)] 采集完成，$SUCCESSFUL_GROUPS 个成功，$FAILED_GROUPS 个超时！"
    echo -e "[$(date)] 正在转移已采集数据..."
    trap '' SIGINT

    stage_scene_plans
    trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"

    echo -e "[$(date)] 已成功转移数据！"
    exit 1

else
    echo -e "[$(date)] 所有任务组处理完成！"
    echo -e "[$(date)] 正在转移已采集数据..."
    stage_scene_plans
    echo -e "[$(date)] 已成功转移数据！"
    exit 0
fi

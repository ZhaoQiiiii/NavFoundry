#!/bin/bash

SRC_DIR="$1"
SCENE_DIR="$2"
STAGING_DATA_DIR="$3"
TASK_GROUPS_NUM="$4"
TARGETS_NUM="$5"
EXECUTIONS_NUM="$6"
START_ID="$7"

trap '' PIPE    # 防止管道断裂导致 SIGPIPE 终止脚本
trap ':' SIGINT  # 捕获 SIGINT 避免直接终止，让中断后处理逻辑能够执行

TEMP_DIR="$SRC_DIR/temp" # 临时文件目录
rm -rf "$TEMP_DIR" && mkdir -p "$TEMP_DIR"

TEMP_SAVE_DATA_DIR="$TEMP_DIR/collect_data" # 当前任务组数据保存目录 (临时)
rm -rf "$TEMP_SAVE_DATA_DIR"
mkdir -p "$TEMP_SAVE_DATA_DIR"

SCENE_PLANS_DIR="$TEMP_SAVE_DATA_DIR/scene_plans"
ALL_TASK_FILE="$SCENE_PLANS_DIR/all_tasks.txt" # 所有任务组文件 (临时)
TASK_FILE="$TEMP_DIR/task.txt" # 当前任务组文件 (临时)

echo "$SCENE_DIR" > "$TEMP_DIR/scene.txt"  # 场景目录
SCENE_NAME=$(basename "$SCENE_DIR")  # 场景名称
DATASET_NAME=$(basename "$(dirname "$SCENE_DIR")")  # 数据集名称
DATASETS_DIR=$(dirname "$(dirname "$SCENE_DIR")")  # 数据集目录
SAVE_SCENE_DIR="$STAGING_DATA_DIR/$DATASET_NAME/$SCENE_NAME"  # 场景数据暂存目录


echo -e "====================================================="
echo -e "                     当前场景参数配置"
echo -e "====================================================="
echo -e "数据集目录: $DATASETS_DIR"
echo -e "采集数据暂存目录: $STAGING_DATA_DIR"
echo -e "数据集名称: $DATASET_NAME"
echo -e "场景名称: $SCENE_NAME\n"


echo -e "==================== 场景前处理 ===================="

# 解压缩 3DGS 文件
COMPRESSED_PLY_FILE="$SCENE_DIR/3dgs_compressed.ply"
PLY_FILE="$SCENE_DIR/3dgs.ply"

if [ ! -f "$COMPRESSED_PLY_FILE" ]; then
    echo -e "3dgs_compressed.ply 文件不存在！"
    exit 12

elif [ -f "$PLY_FILE" ]; then
    echo -e "3dgs.ply 文件已存在于 $SCENE_DIR，跳过生成！"
    PLY_INFO=$(ls -lh "$PLY_FILE")
    echo -e "文件信息: $PLY_INFO\n"
else
    echo "未找到 3dgs.ply 文件，开始生成..."

    HOST_SCENE_DIR="${SCENE_DIR//$CONTAINER_PROJECT_DIR/$HOST_PROJECT_DIR}"

    # 子进程忽略 SIGINT 避免中途强杀留残缺文件；父 shell 轮询等待并记录用户是否中断
    PENDING_INTERRUPT=false
    trap 'PENDING_INTERRUPT=true' SIGINT
    (
        trap '' SIGINT
        docker run --rm \
          -v "$HOST_SCENE_DIR:/workspace" \
          splat-transform \
          /workspace/3dgs_compressed.ply \
          /workspace/3dgs.ply
    ) &
    DOCKER_PID=$!
    while kill -0 $DOCKER_PID 2>/dev/null; do sleep 0.5; done
    wait $DOCKER_PID 2>/dev/null
    DOCKER_EXIT=$?
    trap ':' SIGINT  # 恢复捕获

    if $PENDING_INTERRUPT; then
        echo -e "\n[$(date)] 用户在预处理阶段中断，当前步骤已完成，终止采集！"
        rm -f "$PLY_FILE"  # 清理可能残留的残缺文件
        exit 21
    fi

    if [ $DOCKER_EXIT -ne 0 ]; then
        echo -e "[$(date)] 错误: splat-transform Docker 执行失败 (退出码: $DOCKER_EXIT)"
        echo "请检查: 1) Docker 服务是否运行  2) splat-transform 镜像是否存在"
        rm -f "$PLY_FILE"  # 清理可能残留的残缺文件
        exit 12
    fi

    if [ -f "$PLY_FILE" ]; then
        echo -e "3dgs.ply 文件生成成功！"
        PLY_SIZE=$(ls -lh "$PLY_FILE" | awk '{print $5}')
        echo -e "文件大小: $PLY_SIZE\n\n"
    else
        echo -e "3dgs.ply 文件生成失败！"
        rm -f "$PLY_FILE"
        exit 12
    fi
fi


# 3DGS 点云去噪
DENOISED_PLY_FILE="$SCENE_DIR/3dgs_denoised.ply"

if [ -f "$DENOISED_PLY_FILE" ]; then
    echo -e "3dgs_denoised.ply 已存在，跳过去噪！"
    DENOISED_INFO=$(ls -lh "$DENOISED_PLY_FILE")
    echo -e "文件信息: $DENOISED_INFO\n"
else
    echo "开始 3DGS 点云去噪..."
    python3 "$SRC_DIR/tools/gs_metadata_generator/gs_denoise.py" --scene-path "$SCENE_DIR"
    DENOISE_EXIT=$?
    if [ $DENOISE_EXIT -ne 0 ]; then
        echo -e "[$(date)] 错误: gs_denoise 执行失败 (退出码: $DENOISE_EXIT)"
        exit 14
    fi
    if [ ! -f "$DENOISED_PLY_FILE" ]; then
        echo -e "[$(date)] 错误: 去噪后 PLY 文件未生成: $DENOISED_PLY_FILE"
        exit 14
    fi
    echo -e "3dgs_denoised.ply 生成成功！"
    DENOISED_SIZE=$(ls -lh "$DENOISED_PLY_FILE" | awk '{print $5}')
    echo -e "文件大小: $DENOISED_SIZE\n"
fi


# 构建全局占用栅格地图
OCC_BIN_FILE="$SCENE_DIR/${SCENE_NAME}_occ.bin"

if [ -f "$OCC_BIN_FILE" ]; then
    echo -e "${SCENE_NAME}_occ.bin 已存在，跳过栅格地图构建！"
else
    echo "开始构建全局占用栅格地图..."
    python3 "$SRC_DIR/tools/gridmap_builder/gridmap_builder.py" --scene-path "$SCENE_DIR"
    GRIDMAP_EXIT=$?
    if [ $GRIDMAP_EXIT -ne 0 ]; then
        echo -e "[$(date)] 错误: gridmap_builder 执行失败 (退出码: $GRIDMAP_EXIT)"
        exit 14
    fi
    if [ ! -f "$OCC_BIN_FILE" ]; then
        echo -e "[$(date)] 错误: 占用栅格文件未生成: $OCC_BIN_FILE"
        exit 14
    fi
    echo -e "${SCENE_NAME}_occ.bin 生成成功！\n"
fi


# 生成导航目标点
rm -rf "$SCENE_PLANS_DIR"
mkdir -p "$SCENE_PLANS_DIR"
bash "$SRC_DIR/scripts/targets_generator.sh" nav $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $SCENE_PLANS_DIR $START_ID
GEN_EXIT_CODE=$?

if [ $GEN_EXIT_CODE -eq 130 ]; then
    echo -e "\n[$(date)] 用户在目标点生成阶段中断，终止采集！"
    exit 21
fi

if [ ! -f "$ALL_TASK_FILE" ]; then
    echo -e "错误: $ALL_TASK_FILE 文件不存在！"
    echo -e "跳过场景: $SCENE_NAME\n\n"
    exit 14
fi

# 将任务文件全部读入数组
TOTAL_LINES=$(awk 'END {print NR}' "$ALL_TASK_FILE")
mapfile -t ALL_LINES < "$ALL_TASK_FILE"
VALID_GROUPS_NUM=$((TOTAL_LINES / (TARGETS_NUM + 2)))

echo "生成的有效任务组数量: $VALID_GROUPS_NUM"
if [ $VALID_GROUPS_NUM -lt $TASK_GROUPS_NUM ]; then
    echo -e "错误：生成的有效任务组数量不足！"
    echo -e "当前任务组数量: $VALID_GROUPS_NUM/$TASK_GROUPS_NUM"
    exit 14
fi



echo -e "=============== 开始数据采集 ==============="
echo -e "开始时间: $(date)"
echo -e "开始解析任务数据格式..."

export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1


# 预扫描计算任务组数
TASK_GROUPS=0
CURRENT_LINE=1

while [ $CURRENT_LINE -le $TOTAL_LINES ]; do
    LINE_CONTENT="${ALL_LINES[$((CURRENT_LINE - 1))]}"

    # 跳过空行
    if [ -z "$LINE_CONTENT" ]; then
        echo "跳过第 $CURRENT_LINE 行（空行）"
        CURRENT_LINE=$((CURRENT_LINE + 1))
        continue
    fi

    # 匹配 Group N 行作为任务组头
    if [[ "$LINE_CONTENT" =~ ^Group\ ([0-9]+) ]]; then
        TASK_GROUPS=$((TASK_GROUPS + 1))
        echo "找到任务组 $TASK_GROUPS（从第 $CURRENT_LINE 行开始）"
        CURRENT_LINE=$((CURRENT_LINE + TARGETS_NUM + 2))
    else
        echo "警告: 第 $CURRENT_LINE 行不是有效的任务组头: $LINE_CONTENT"
        CURRENT_LINE=$((CURRENT_LINE + 1))
    fi
done

echo "总任务组数: $TASK_GROUPS"

# 循环处理每个任务组
START_GROUP=0
CURRENT_LINE=1
CURRENT_GROUP=0

UNCOLLECTED_GROUPS_FILE="$TEMP_DIR/uncollected_groups.txt"
> "$UNCOLLECTED_GROUPS_FILE"

SUCCESSFUL_GROUPS=0
FAILED_GROUPS=0

INTERRUPT_FLAG="false"

while [ $CURRENT_GROUP -lt $TASK_GROUPS ] && [ $CURRENT_LINE -le $TOTAL_LINES ]; do
    # 跳过空行
    LINE_CONTENT="${ALL_LINES[$((CURRENT_LINE - 1))]}"
    if [ -z "$LINE_CONTENT" ]; then
        echo "跳过第 $CURRENT_LINE 行（空行）"
        CURRENT_LINE=$((CURRENT_LINE + 1))
        continue
    fi

    # 开始处理任务组
    if [[ "$LINE_CONTENT" =~ ^Group\ ([0-9]+) ]]; then
        CURRENT_GROUP=$((CURRENT_GROUP + 1))

        # 检查当前任务组编号是否小于 START_GROUP
        if [ $CURRENT_GROUP -lt $START_GROUP ]; then
            echo "跳过第 $CURRENT_GROUP 个任务组"
            CURRENT_LINE=$((CURRENT_LINE + TARGETS_NUM + 2))
            continue
        fi

        # 读取当前任务组数据（跳过 Group N 行，数据行数 = TARGETS_NUM + 1）
        DATA_LINES=$((TARGETS_NUM + 1))
        echo -e "\n[$(date)] 处理第 $CURRENT_GROUP/$TASK_GROUPS 个任务组"
        echo "当前任务组包含 $DATA_LINES 行数据"
        
        # 提取数据块到 task.txt（跳过 Group 行，纯数据不含数字行头）
        END_LINE=$((CURRENT_LINE + DATA_LINES))
        printf '%s\n' "${ALL_LINES[@]:$CURRENT_LINE:$DATA_LINES}" > "$TASK_FILE"
        echo "已将第 $((CURRENT_LINE + 1))-$END_LINE 行数据写入 task.txt"
        echo "task.txt 内容:"
        cat "$TASK_FILE"

        # 计算目标文件数量
        TARGET_FILES=$((EXECUTIONS_NUM * TARGETS_NUM))
        echo "任务组 $CURRENT_GROUP 目标文件数: $TARGET_FILES"

        # 循环执行直到当前任务组收集到足够文件 (TARGET_FILES)
        cycle=1
        while true; do
            # 获取当前 collect_data 目录中的文件夹数量
            if [ -d "$TEMP_SAVE_DATA_DIR" ]; then
                CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" ! -name "scene_plans" | wc -l)
            else
                CURRENT_FILES=0
            fi

            echo -e "\n[$(date)] 任务组 $CURRENT_GROUP - 第 $cycle 次执行"
            echo "当前 collect_data 中文件数: $CURRENT_FILES / $TARGET_FILES"
            # 检查是否已收集足够文件
            if [ $CURRENT_FILES -ge $TARGET_FILES ]; then
                echo "已收集到 $CURRENT_FILES 个文件，目标为 $TARGET_FILES 个"
                # 如果文件数量超过目标，则删除多余的文件夹
                if [ $CURRENT_FILES -gt $TARGET_FILES ]; then
                    EXCESS_FILES=$((CURRENT_FILES - TARGET_FILES))
                    echo "文件数量超过目标 $EXCESS_FILES 个，开始删除多余文件夹..."
                    cd "$TEMP_SAVE_DATA_DIR" || exit 22
                    FOLDER_LIST=($(ls -1d */ 2>/dev/null | sed 's/\///g' | grep '^[0-9]\+$' | sort -n))

                    for ((i=0; i<EXCESS_FILES; i++)); do
                        if [ ${#FOLDER_LIST[@]} -gt 0 ]; then
                            LAST_INDEX=$((${#FOLDER_LIST[@]} - 1 - i))
                            if [ $LAST_INDEX -ge 0 ]; then
                                FOLDER_TO_DELETE="${FOLDER_LIST[$LAST_INDEX]}"
                                echo "删除多余文件夹: $FOLDER_TO_DELETE"
                                rm -rf "$FOLDER_TO_DELETE"
                            fi
                        fi
                    done

                    CURRENT_FILES=$(find "$TEMP_SAVE_DATA_DIR" -maxdepth 1 -type d ! -path "$TEMP_SAVE_DATA_DIR" ! -name "scene_plans" | wc -l)
                    cd "$SRC_DIR" || exit 22
                fi

                # 如果文件数量等于目标数量，则跳出循环，处理下一个任务组
                echo "已收集足够文件，跳出执行循环！"
                break
            fi

            # 启动 collect_group.sh
            (
                cd "$SRC_DIR" || exit 22
                "$SRC_DIR/scripts/collect_group.sh" "$SRC_DIR"
            )

            # 处理 collect_group.sh 退出码
            EXIT_CODE=$?
            if [ $EXIT_CODE -eq 0 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行正常退出！\n"
            elif [ $EXIT_CODE -eq 1 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行采集超时！\n"
                GROUP_TIMEOUT="true"
                break

            elif [ $EXIT_CODE -eq 130 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行被用户中断！\n"
                INTERRUPT_FLAG="true"
                break 2
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行出现异常错误！ (退出码: $EXIT_CODE) \n"
                exit 99
            fi

            echo -e "[$(date)] 等待1秒后检查文件数量..."
            sleep 1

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
            bash "$SRC_DIR/scripts/data_manager.sh" organize $((DATA_LINES-1)) "$TEMP_SAVE_DATA_DIR" "$SAVE_SCENE_DIR"
            echo -e "[$(date)] 任务组 $CURRENT_GROUP 的执行已完成，共执行了 $((cycle-1)) 次！"
            find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
            SUCCESSFUL_GROUPS=$((SUCCESSFUL_GROUPS + 1))
        fi

        # 更新 CURRENT_LINE 以处理下一个任务组
        CURRENT_LINE=$((CURRENT_LINE + DATA_LINES + 1))
        if [ $CURRENT_GROUP -lt $TASK_GROUPS ]; then
            echo -e "[$(date)] 等待 0.5 秒后处理下一个任务组..."
            sleep 0.5
        fi

    else
        # 当前行不是任务组头，跳过
        CURRENT_LINE=$((CURRENT_LINE + 1))
    fi
done


# 后处理：将 scene_plans 暂存到 staging 后再裁剪未采集的任务组
trim_uncollected_groups() {
    local uncollected_file="$1"
    local target_plans="$2"
    local targets_num="$3"

    # 读取未采集组号到关联数组（组号为实际组号，非顺序编号）
    declare -A remove_set
    while IFS= read -r g; do
        [[ -n "$g" ]] && remove_set["$g"]=1
    done < "$uncollected_file"

    # ---- all_tasks.txt ----
    if [ -f "$target_plans/all_tasks.txt" ]; then
        local tmp_file="$target_plans/all_tasks_tmp.txt"
        > "$tmp_file"
        local line_num=1
        local total_lines=$(wc -l < "$target_plans/all_tasks.txt")

        while [ $line_num -le $total_lines ]; do
            local first_line=$(sed -n "${line_num}p" "$target_plans/all_tasks.txt")
            if [[ "$first_line" =~ ^Group\ ([0-9]+) ]]; then
                local block_lines=$((targets_num + 1))
                if [ -z "${remove_set[${BASH_REMATCH[1]}]}" ]; then
                    sed -n "${line_num},$((line_num + block_lines))p" "$target_plans/all_tasks.txt" >> "$tmp_file"
                fi
                line_num=$((line_num + block_lines + 1))
            else
                line_num=$((line_num + 1))
            fi
        done
        mv "$tmp_file" "$target_plans/all_tasks.txt"
        echo -e "[$(date)] 已从 all_tasks.txt 移除未采集任务组"
    fi

    # ---- prompts.txt ----
    if [ -f "$target_plans/prompts.txt" ]; then
        local tmp_file="$target_plans/prompts_tmp.txt"
        > "$tmp_file"
        local in_group=false
        local lines_in_group=0
        local skip_current=false

        while IFS= read -r line; do
            if [[ "$line" =~ ^Group\ ([0-9]+) ]]; then
                in_group=true
                lines_in_group=0
                if [ -n "${remove_set[${BASH_REMATCH[1]}]}" ]; then
                    skip_current=true
                else
                    skip_current=false
                    echo "$line" >> "$tmp_file"
                fi
            elif [ "$in_group" = true ]; then
                lines_in_group=$((lines_in_group + 1))
                if [ "$skip_current" = false ]; then
                    echo "$line" >> "$tmp_file"
                fi
                if [ $lines_in_group -ge $targets_num ]; then
                    in_group=false
                fi
            fi
        done < "$target_plans/prompts.txt"
        mv "$tmp_file" "$target_plans/prompts.txt"
        echo -e "[$(date)] 已从 prompts.txt 移除未采集任务组"
    fi

    # ---- floor_plan files ----
    for ext in png pickle; do
        local files=($(find "$target_plans" -maxdepth 1 -name "floor_plan_*.$ext" -type f 2>/dev/null | sort -V))
        if [ ${#files[@]} -gt 0 ]; then
            for f in "${files[@]}"; do
                local num=$(basename "$f" | sed 's/floor_plan_//' | sed 's/\.'"$ext"'//')
                if [ -n "${remove_set[$num]}" ]; then
                    rm -f "$f"
                fi
            done
            echo -e "[$(date)] 已从 floor_plan.$ext 移除未采集任务组"
        fi
    done
}


# 采集数据转移：将 scene_plans 原始副本暂存到 staging（保留 temp 原数据不动）
stage_scene_plans() {
    local target_plans="$SAVE_SCENE_DIR/scene_plans"
    mkdir -p "$target_plans"
    [ -f "$SCENE_PLANS_DIR/all_tasks.txt" ] && cat "$SCENE_PLANS_DIR/all_tasks.txt" >> "$target_plans/all_tasks.txt"
    [ -f "$SCENE_PLANS_DIR/prompts.txt" ] && cat "$SCENE_PLANS_DIR/prompts.txt" >> "$target_plans/prompts.txt"
    cp "$SCENE_PLANS_DIR"/floor_plan_*.png "$target_plans"/ 2>/dev/null || :
    cp "$SCENE_PLANS_DIR"/floor_plan_*.pickle "$target_plans"/ 2>/dev/null || :
    echo -e "[$(date)] 已将 scene_plans 副本暂存到 $target_plans"
}

if [ "$INTERRUPT_FLAG" = "true" ]; then
    echo -e "\n[$(date)] 程序被用户中断"
    # 提取未采集任务组的实际组号（非顺序编号）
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
            echo -e "[$(date)] 从 staging 副本中移除未采集任务组..."
            trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans" "$TARGETS_NUM"
        fi
    else
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移"
    fi
    exit 21

elif [ $FAILED_GROUPS -gt 0 ]; then
    echo -e "\n[$(date)] 采集完成，$SUCCESSFUL_GROUPS 个成功，$FAILED_GROUPS 个超时"
    echo -e "[$(date)] 未采集任务组: $(tr '\n' ' ' < "$UNCOLLECTED_GROUPS_FILE")"

    if [ $SUCCESSFUL_GROUPS -gt 0 ]; then
        stage_scene_plans
        trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans" "$TARGETS_NUM"
    fi

    if [ $SUCCESSFUL_GROUPS -eq 0 ]; then
        echo -e "\n[$(date)] 当前场景 $SCENE_NAME 所有任务组均超时！"
        exit 2
    else
        echo -e "\n[$(date)] 当前场景 $SCENE_NAME 部分采集完成（$SUCCESSFUL_GROUPS/$((SUCCESSFUL_GROUPS + FAILED_GROUPS))）"
        exit 1
    fi

else
    echo -e "\n[$(date)] 所有任务组处理完成！"
    stage_scene_plans
    echo -e "\n[$(date)] 当前场景 $SCENE_NAME 已采集完成！"
    exit 0
fi

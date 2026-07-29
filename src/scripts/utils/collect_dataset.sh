#!/bin/bash

# 参数配置
DATASETS_DIR="${DATASETS_DIR}"  # 数据集根目录
DATASET_NAME="${DATASET_NAME}"  # 数据集名称
if [ ! -d "$DATASETS_DIR" ]; then
    echo "× 数据集目录不存在: $DATASETS_DIR/$DATASET_NAME"
    exit 1
fi

TASK_GROUPS_NUM="${TASK_GROUPS_NUM:-10}"  # 任务组数量
EXECUTIONS_NUM="${EXECUTIONS_NUM:-3}"  # 每个任务组的执行次数
TARGETS_NUM="${TARGETS_NUM:-5}"  # 每次执行时的目标点数量
MAX_SCENES_NUM="${MAX_SCENES_NUM:-10}"  # 最大处理场景数量
TARGET_TYPE="${TARGET_TYPE:-object}"  # 目标点类型
UNITY_ENABLED="${UNITY_ENABLED:-False}"  # True / False
export UNITY_ENABLED


# 定义任务类型
# - 离散任务: 任务组中的各个 targets 相互独立，分别完成不同任务
# - 连续任务: 任务组中的各个 targets 相互耦合，共同完成一个任务
DISCRETE_TASKS="point object"
export DISCRETE_TASKS

IS_DISCRETE_TASK() {
    [[ " $DISCRETE_TASKS " =~ " $TARGET_TYPE " ]]
}
export -f IS_DISCRETE_TASK


# 路径配置
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"  # 项目根目录
SRC_DIR="$PROJECT_ROOT/src"  # 源代码目录
STAGING_DATA_DIR="$PROJECT_ROOT/staging_data" # 导航数据暂存目录
UPLOAD_DIR="$PROJECT_ROOT/upload_data"  # 待上传场景保存目录
mkdir -p "$STAGING_DATA_DIR"
mkdir -p "$UPLOAD_DIR"

LOGS_DIR="$PROJECT_ROOT/logs"  # 日志保存目录
LOG_DIR="$LOGS_DIR/collection/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
export LOG_DIR
export PYTHONUNBUFFERED=1


trap '' PIPE
trap '' SIGINT  
exec > >(tee -a "$LOG_DIR/main.log") 2>&1
trap ':' SIGINT


# 读取失败场景
FAILED_SCENES_LOG="$STAGING_DATA_DIR/failed_scenes.txt" # 失败场景记录日志
FINISHED_SCENES_LOG="$STAGING_DATA_DIR/finished_scenes.txt" # 采集完成场景记录日志

declare -A failed_scenes_map
if [ -f "$FAILED_SCENES_LOG" ]; then
    while IFS='|' read -r scene_name scene_type exit_code; do
        scene_name=$(echo "$scene_name" | xargs)
        scene_type=$(echo "$scene_type" | xargs)
        exit_code=$(echo "$exit_code" | xargs)
        failed_scenes_map["$scene_name"]="$scene_type:$exit_code"
    done < <(grep -v "^#" "$FAILED_SCENES_LOG" 2>/dev/null | grep -v "^$")
fi


# 读取采集完毕的场景
DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
STAGING_DATASET_DIR="$STAGING_DATA_DIR/$DATASET_NAME"

bash "$SRC_DIR/scripts/utils/data_manager.sh" move \
  --source "$STAGING_DATASET_DIR" --dest "$UPLOAD_DIR/$DATASET_NAME" --file "$FINISHED_SCENES_LOG" \
  -t "$TASK_GROUPS_NUM" --target-type "$TARGET_TYPE" &>/dev/null

declare -A finished_scenes_map
if [ -f "$FINISHED_SCENES_LOG" ]; then
    while IFS= read -r line; do
        line=$(echo "$line" | xargs)
        if [[ -z "$line" || "$line" =~ ^# || "$line" =~ ^= ]]; then
            continue
        fi
        if [[ "$line" == *"|"* ]]; then
            # 新格式: scene_name|[type1, type2, ...]
            scene_name="${line%%|*}"
            types_str="${line#*|}"
            types_str=$(echo "$types_str" | tr -d '[]' | xargs)
            finished_scenes_map["$scene_name"]="$types_str"
        else
            # 旧格式: 纯场景名，无类型信息
            finished_scenes_map["$line"]="__legacy__"
        fi
    done < "$FINISHED_SCENES_LOG"
fi


# 场景后处理函数
postprocess_scene() {
	local scene_name="$1"
  local upl_dir="$UPLOAD_DIR/$DATASET_NAME/$scene_name/$TARGET_TYPE"

	# move
	bash "$SRC_DIR/scripts/utils/data_manager.sh" move \
		--source "$STAGING_DATASET_DIR" --dest "$UPLOAD_DIR/$DATASET_NAME" --file "$FINISHED_SCENES_LOG" \
		-t "$TASK_GROUPS_NUM" --target-type "$TARGET_TYPE"

	# enrich
	bash "$SRC_DIR/scripts/utils/data_manager.sh" enrich --scene_dir "$upl_dir"

	# index
	bash "$SRC_DIR/scripts/utils/data_manager.sh" index --scene_dir "$upl_dir"
}


# 主循环
echo -e "====================================================="
echo -e "                    采集参数配置"
echo -e "====================================================="

echo -e " - 数据集名称：$DATASET_NAME"
echo -e " - 目标点类型：$TARGET_TYPE"
echo -e " - 任务组数量：$TASK_GROUPS_NUM"
echo -e " - 执行次数：$EXECUTIONS_NUM"
echo -e " - 目标点数量：$TARGETS_NUM"
echo -e " - 最大处理场景数量：$MAX_SCENES_NUM"
echo -e " - 是否 Unity 可视化：$UNITY_ENABLED"
echo


COLLECT_SCENES_COUNT=0

while read -r SCENE_DIR; do

    if [ "$COLLECT_SCENES_COUNT" -ge "$MAX_SCENES_NUM" ]; then
        echo "[$(date)] 达到最大场景数量限制 $MAX_SCENES_NUM，停止处理新场景！"
        break
    fi

    SCENE_NAME=$(basename "$SCENE_DIR")
    SAVE_SCENE_DIR="$STAGING_DATASET_DIR/$SCENE_NAME/$TARGET_TYPE"

    if [ -n "${TARGET_SCENE_NAME:-}" ] && [ "$SCENE_NAME" != "$TARGET_SCENE_NAME" ]; then
        continue
    fi

    if [ -n "${failed_scenes_map["$SCENE_NAME"]}" ]; then
        echo -e "[$(date)] 跳过失败场景：$SCENE_NAME\n"
        continue
    fi

    if [ -n "${finished_scenes_map["$SCENE_NAME"]}" ]; then
        completed_types="${finished_scenes_map["$SCENE_NAME"]}"
        # 旧格式记录（无类型信息）→ 保守跳过
        if [[ "$completed_types" == "__legacy__" ]]; then
            echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME（历史记录）\n"
            continue
        # 当前 TARGET_TYPE 在已完成类型列表中 → 跳过
        elif [[ ", $completed_types," == *", $TARGET_TYPE,"* ]]; then
            echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME (类型: $TARGET_TYPE)\n"
            continue
        fi
        # TARGET_TYPE 不匹配 → 不跳过，继续后续检查
    fi

    # 检查场景的任务组数量
    START_ID=1
    ACTUAL_TASK_GROUPS_NUM=$TASK_GROUPS_NUM

    if [ -d "$SAVE_SCENE_DIR" ]; then
        EXISTING_GROUPS=$(find "$SAVE_SCENE_DIR" -mindepth 1 -maxdepth 1 -type d -name "[0-9]*" | wc -l)
        
        if [ "$EXISTING_GROUPS" -ge "$TASK_GROUPS_NUM" ]; then
            echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME (当前任务组数量：$EXISTING_GROUPS/$TASK_GROUPS_NUM)\n"
            continue

        else
            ACTUAL_TASK_GROUPS_NUM=$((TASK_GROUPS_NUM - EXISTING_GROUPS))
            echo -e "[$(date)] 开始采集场景：$SCENE_NAME (当前任务组数量：$EXISTING_GROUPS/$TASK_GROUPS_NUM)"
            
            MAX_EXISTING_NUM=0
            for existing_dir in "$SAVE_SCENE_DIR"/[0-9]*/; do
                [ -d "$existing_dir" ] || continue
                dir_name=$(basename "$existing_dir")
                [[ "$dir_name" =~ ^[0-9]+$ ]] || continue
                num=$((10#$dir_name))
                [ "$num" -gt "$MAX_EXISTING_NUM" ] && MAX_EXISTING_NUM=$num
            done
            START_ID=$((MAX_EXISTING_NUM + 1))
        fi
    else
        echo -e "[$(date)] 开始采集场景：$SCENE_NAME (当前任务组数量：0/$TASK_GROUPS_NUM)"
    fi

    # 启动 collect_scene.sh
    "$SRC_DIR/scripts/utils/collect_scene.sh" \
        "$SRC_DIR" \
        "$SCENE_DIR" \
        "$STAGING_DATA_DIR" \
        "$TARGET_TYPE" \
        "$ACTUAL_TASK_GROUPS_NUM" \
        "$EXECUTIONS_NUM" \
        "$TARGETS_NUM" \
        "$START_ID"
    

    # 处理 collect_scene.sh 退出码
    EXIT_CODE=$? 

    if [ "$EXIT_CODE" -eq 0 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 场景 $SCENE_NAME 采集成功，退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"
        postprocess_scene "$SCENE_NAME"

    elif [ "$EXIT_CODE" -eq 1 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 警告：场景 $SCENE_NAME 部分采集成功（有任务组失败），退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"

    elif [ "$EXIT_CODE" -eq 2 ]; then
        echo -e "[$(date)] 错误：所有任务组采集失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        echo "$SCENE_NAME | $DATASET_NAME | $EXIT_CODE" >> "$FAILED_SCENES_LOG"

    elif [ "$EXIT_CODE" -eq 3 ]; then
        echo -e "[$(date)] 错误：EGO-Planner 节点崩溃，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        # echo "$SCENE_NAME | $DATASET_NAME | $EXIT_CODE" >> "$FAILED_SCENES_LOG"

    elif [ "$EXIT_CODE" -eq 4 ]; then
        echo -e "[$(date)] 错误：目标点生成失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        # echo "$SCENE_NAME | $DATASET_NAME | $EXIT_CODE" >> "$FAILED_SCENES_LOG"

    elif [ "$EXIT_CODE" -eq 99 ]; then
        echo -e "[$(date)] 警告：用户提前终止，停止采集，退出码: $EXIT_CODE\n"
        break

    elif [ "$EXIT_CODE" -eq 404 ]; then
        echo -e "[$(date)] 错误：出现未知错误，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
    fi

done < <(find "$DATASET_DIR" -mindepth 1 -maxdepth 1 -type d | sort)


echo "[$(date)] 采集结束：共成功采集 $COLLECT_SCENES_COUNT 个场景！"
trap '' SIGINT
exit 0
#!/bin/bash

# 参数配置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

TARGETS_NUM="${TARGETS_NUM:-0}"  # 连续任务可省略

if [ ! -d "$DATASETS_DIR" ]; then
    echo "× 数据集目录不存在: $DATASETS_DIR/$DATASET_NAME"
    exit 1
fi

SINGLE_SCENE="${TARGET_SCENE_NAME:-}"
MATCHED_SCENE=0
LAST_SCENE_EXIT_CODE=0

# 定义任务类型
DISCRETE_TASKS="point"
export DISCRETE_TASKS

IS_DISCRETE_TASK() {
    [[ " $DISCRETE_TASKS " =~ " $TARGET_TYPE " ]]
}
export -f IS_DISCRETE_TASK

# 确定 YAW MODE
YAW_MODE="LOOK_TARGET"

# 路径配置
PROJECT_ROOT="$COLLECTION_ROOT"  # 采集数据根目录
SRC_DIR="$PROJECT_ROOT"  # 源代码目录
STAGING_DATA_DIR="$DATA_OUTPUT_DIR/staging" # 导航数据暂存目录
READY_DIR="$DATA_OUTPUT_DIR/ready"  # 已验证待交付场景保存目录
mkdir -p "$STAGING_DATA_DIR"
mkdir -p "$READY_DIR"

LOGS_DIR="$REPO_ROOT/pipelines/scene2data/logs"  # 日志保存目录

make_log_dir() {
    local root="$1"
    mkdir -p "$root"
    local base="$root/$(date +%Y%m%d_%H%M%S)"
    local dir="$base" n=1
    while ! mkdir "$dir" 2>/dev/null; do
        dir="${base}_${n}"
        n=$((n + 1))
    done
    printf '%s\n' "$dir"
}

LOG_DIR="$(make_log_dir "$LOGS_DIR")"
export LOG_DIR
export PYTHONUNBUFFERED=1

trap '' PIPE
trap '' SIGINT  
exec > >(tee -a "$LOG_DIR/main.log") 2>&1
trap ':' SIGINT

# 数据集目录
DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
STAGING_DATASET_DIR="$STAGING_DATA_DIR/$DATASET_NAME"
PROGRESS_DIR="$STAGING_DATASET_DIR/progress"  # 采集进度记录目录
mkdir -p "$PROGRESS_DIR"

# 读取失败场景
FAILED_SCENES_LOG="$PROGRESS_DIR/failed_$TARGET_TYPE.txt" # 失败场景记录日志
FINISHED_SCENES_LOG="$PROGRESS_DIR/finished_$TARGET_TYPE.txt" # 采集完成场景记录日志

declare -A failed_scenes_map
if [ -f "$FAILED_SCENES_LOG" ]; then
    while IFS='|' read -r scene_name exit_code; do
        scene_name=$(echo "$scene_name" | xargs)
        exit_code=$(echo "$exit_code" | xargs)
        failed_scenes_map["$scene_name"]="$exit_code"
    done < <(grep -v "^#" "$FAILED_SCENES_LOG" 2>/dev/null | grep -v "^=" | grep -v "^$")
fi

# 读取采集完毕的场景
bash "$RUNTIME_ROOT/utils/data_manager.sh" update \
  --source "$STAGING_DATASET_DIR" --file "$FINISHED_SCENES_LOG" \
  -t "$TASK_GROUPS_NUM" --target-type "$TARGET_TYPE" --dataset-name "$DATASET_NAME" &>/dev/null

declare -A finished_scenes_map
if [ -f "$FINISHED_SCENES_LOG" ]; then
    while IFS= read -r line; do
        line=$(echo "$line" | xargs)
        if [[ -z "$line" || "$line" =~ ^# || "$line" =~ ^= ]]; then
            continue
        fi
        finished_scenes_map["$line"]="1"
    done < "$FINISHED_SCENES_LOG"
fi


# 记录失败场景到进度文件
record_failed_scene() {
    bash "$RUNTIME_ROOT/utils/data_manager.sh" failed \
        --file "$FAILED_SCENES_LOG" --dataset-name "$DATASET_NAME" \
        --target-type "$TARGET_TYPE" --scene "$1" --exit-code "$2"
}


# 主循环
echo -e "====================================================="
echo -e "                    采集参数配置"
echo -e "====================================================="

echo -e " - 数据集名称：$DATASET_NAME"
echo -e " - 目标点类型：$TARGET_TYPE"
echo -e " - 任务组数量：$TASK_GROUPS_NUM"
if IS_DISCRETE_TASK; then
    echo -e " - 目标点数量：$TARGETS_NUM"
fi
echo -e " - 最大处理场景数量：$MAX_SCENES_NUM"
echo


COLLECT_SCENES_COUNT=0
WAM_EXPORT_FAILED=0

while read -r SCENE_DIR; do

    if [ "$COLLECT_SCENES_COUNT" -ge "$MAX_SCENES_NUM" ]; then
        echo "[$(date)] 达到最大场景数量限制 $MAX_SCENES_NUM，停止处理新场景！"
        break
    fi

    SCENE_NAME=$(basename "$SCENE_DIR")
    SAVE_SCENE_DIR="$STAGING_DATASET_DIR/$SCENE_NAME"

    if [ -n "$SINGLE_SCENE" ] && [ "$SCENE_NAME" != "$SINGLE_SCENE" ]; then
        continue
    fi
    MATCHED_SCENE=1

    if [ -n "${failed_scenes_map["$SCENE_NAME"]}" ]; then
        echo -e "[$(date)] 跳过失败场景：$SCENE_NAME\n"
        LAST_SCENE_EXIT_CODE=10
        continue
    fi

    if [ -n "${finished_scenes_map["$SCENE_NAME"]}" ]; then
        echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME (类型: $TARGET_TYPE)\n"
        LAST_SCENE_EXIT_CODE=10
        continue
    fi

    # 检查场景的任务组数量
    START_ID=1
    ACTUAL_TASK_GROUPS_NUM=$TASK_GROUPS_NUM

    if [ -d "$SAVE_SCENE_DIR" ]; then
        EXISTING_GROUPS=0
        for d in "$SAVE_SCENE_DIR"/*/; do
            [ -d "$d" ] || continue
            [[ "$(basename "$d")" =~ ^[0-9]+$ ]] && EXISTING_GROUPS=$((EXISTING_GROUPS + 1))
        done
        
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

    # 启动 scene.sh
    "$SCRIPT_DIR/scene.sh" \
        "$SRC_DIR" \
        "$SCENE_DIR" \
        "$STAGING_DATA_DIR" \
        "$TARGET_TYPE" \
        "$YAW_MODE" \
        "$ACTUAL_TASK_GROUPS_NUM" \
        "$TARGETS_NUM" \
        "$START_ID"
    
    # 处理 scene.sh 退出码
    EXIT_CODE=$?
    LAST_SCENE_EXIT_CODE=$EXIT_CODE

    if [ "$EXIT_CODE" -eq 0 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 场景 $SCENE_NAME 采集成功，退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"
        bash "$RUNTIME_ROOT/utils/data_manager.sh" update \
            --source "$STAGING_DATASET_DIR" --file "$FINISHED_SCENES_LOG" \
            -t "$TASK_GROUPS_NUM" --target-type "$TARGET_TYPE" --dataset-name "$DATASET_NAME"

        if [ "${WAM_CLEAN_RAW_AFTER_EXPORT:-False}" = "True" ] \
            && [ "${WAM_EXPORT_ENABLED:-True}" = "True" ]; then
            echo -e "[$(date)] WAM 已导出，删除原始采集目录: $SAVE_SCENE_DIR"
            rm -rf "$SAVE_SCENE_DIR" || \
                echo -e "[$(date)] 警告: 删除原始采集目录失败: $SAVE_SCENE_DIR" >&2
        fi

    elif [ "$EXIT_CODE" -eq 1 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 警告：场景 $SCENE_NAME 部分采集成功（有任务组失败），退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"

    elif [ "$EXIT_CODE" -eq 2 ]; then
        echo -e "[$(date)] 错误：所有任务组采集失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        record_failed_scene "$SCENE_NAME" "$EXIT_CODE"

    elif [ "$EXIT_CODE" -eq 3 ]; then
        echo -e "[$(date)] 错误：Planner 节点崩溃，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        # record_failed_scene "$SCENE_NAME" "$EXIT_CODE"

    elif [ "$EXIT_CODE" -eq 4 ]; then
        echo -e "[$(date)] 错误：目标点生成失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
        # record_failed_scene "$SCENE_NAME" "$EXIT_CODE"

    elif [ "$EXIT_CODE" -eq 99 ]; then
        echo -e "[$(date)] 警告：用户提前终止，停止采集，退出码: $EXIT_CODE\n"
        LAST_SCENE_EXIT_CODE=99
        break

    elif [ "$EXIT_CODE" -eq 404 ]; then
        echo -e "[$(date)] 错误：出现未知错误，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"

    elif [ "$EXIT_CODE" -eq 20 ] || [ "$EXIT_CODE" -eq 21 ]; then
        echo -e "[$(date)] 警告：WAM 训练包导出未完成 (退出码: $EXIT_CODE)\n"
        WAM_EXPORT_FAILED=1
        LAST_SCENE_EXIT_CODE=$EXIT_CODE
    fi

done < <(find "$DATASET_DIR" -mindepth 1 -maxdepth 1 -type d | sort)

if [ -n "$SINGLE_SCENE" ]; then
    if [ "$MATCHED_SCENE" -eq 0 ]; then
        echo "[$(date)] 错误：未找到场景 $SINGLE_SCENE" >&2
        exit 16
    fi
    exit "$LAST_SCENE_EXIT_CODE"
fi

echo "[$(date)] 采集结束：共成功采集 $COLLECT_SCENES_COUNT 个场景！"
if [ "$WAM_EXPORT_FAILED" -eq 1 ]; then
    echo "[$(date)] 警告：至少一个场景的训练包导出未完成！" >&2
    trap '' SIGINT
    exit 20
fi
trap '' SIGINT
exit 0
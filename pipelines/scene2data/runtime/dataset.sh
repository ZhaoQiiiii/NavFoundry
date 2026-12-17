#!/bin/bash

# 参数配置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/utils/config_entry.sh" exec "$0" "$@"
fi

TARGETS_NUM="${TARGETS_NUM:-0}"  # 连续任务可省略
SCENE_RETRY_BUDGET="${SCENE_RETRY_BUDGET:-1}"
case "$SCENE_RETRY_BUDGET" in
    ''|*[!0-9]*) echo "错误: SCENE_RETRY_BUDGET 必须是非负整数" >&2; exit 1 ;;
esac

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
DATA_ROOT="$DATA_OUTPUT_DIR"  # 数据根目录：<output>/<dataset>/<scene>/g<group>_t<target>
mkdir -p "$DATA_ROOT"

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
DATASET_DATA_DIR="$DATA_ROOT/$DATASET_NAME"
mkdir -p "$DATASET_DATA_DIR"

# 每个场景的状态保存在 <scene>/states.json；没有状态文件表示未采集。
scene_state_status() {
    python3 "$TOOLS_ROOT/data_collection/scene_state.py" status \
        --scene-dir "$1" --target-type "$TARGET_TYPE" 2>/dev/null || true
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


run_resume_scene() {
    TARGET_INDEX_OFFSET="$RESUME_MAX_INDEX" \
    RESUME_GROUP_ID="$RESUME_GROUP_ID" \
    RESUME_EXISTING_TARGETS="$RESUME_EXISTING_TARGETS" \
    RESUME_TOTAL_TARGETS="$TARGETS_NUM" \
    RESUME_TARGET_GROUPS_NUM="$TASK_GROUPS_NUM" \
    TARGET_START_POSE="$RESUME_START_X $RESUME_START_Y $RESUME_START_Z $RESUME_START_YAW" \
    "$SCRIPT_DIR/scene.sh" \
        "$SRC_DIR" "$SCENE_DIR" "$DATA_ROOT" "$TARGET_TYPE" "$YAW_MODE" \
        "$ACTUAL_TASK_GROUPS_NUM" "$RESUME_REMAINING" "$START_ID"
}

run_fresh_scene() {
    "$SCRIPT_DIR/scene.sh" \
        "$SRC_DIR" "$SCENE_DIR" "$DATA_ROOT" "$TARGET_TYPE" "$YAW_MODE" \
        "$ACTUAL_TASK_GROUPS_NUM" "$TARGETS_NUM" "$START_ID"
}

COLLECT_SCENES_COUNT=0

while read -r SCENE_DIR; do

    if [ "$COLLECT_SCENES_COUNT" -ge "$MAX_SCENES_NUM" ]; then
        echo "[$(date)] 达到最大场景数量限制 $MAX_SCENES_NUM，停止处理新场景！"
        break
    fi

    SCENE_NAME=$(basename "$SCENE_DIR")
    SAVE_SCENE_DIR="$DATASET_DATA_DIR/$SCENE_NAME"

    if [ -n "$SINGLE_SCENE" ] && [ "$SCENE_NAME" != "$SINGLE_SCENE" ]; then
        continue
    fi
    MATCHED_SCENE=1

    SCENE_STATUS="$(scene_state_status "$SAVE_SCENE_DIR")"
    if [ "$SCENE_STATUS" = "failed" ]; then
        echo -e "[$(date)] 跳过失败场景：$SCENE_NAME\n"
        LAST_SCENE_EXIT_CODE=10
        continue
    fi

    if [ "$SCENE_STATUS" = "finished" ]; then
        echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME (类型: $TARGET_TYPE)\n"
        LAST_SCENE_EXIT_CODE=10
        continue
    fi

    # partial 场景按组内已发布样本数续采，而不是只看组目录数量
    START_ID=1
    ACTUAL_TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    RESUME_MODE=0
    if [ "$SCENE_STATUS" = "partial" ]; then
        RESUME_RC=0
        RESUME_ENV="$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" resume-info \
            --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
            --targets-num "$TARGETS_NUM" 2>/dev/null)" || RESUME_RC=$?
        if [ "$RESUME_RC" -eq 2 ]; then
            echo -e "[$(date)] 错误：场景布局冲突或身份重复，停止采集：$SCENE_NAME" >&2
            exit 2
        fi
        if [ -n "$RESUME_ENV" ]; then
            eval "$RESUME_ENV"
            RESUME_MODE=1
            ACTUAL_TASK_GROUPS_NUM=1
            START_ID="$RESUME_GROUP_ID"
            echo -e "[$(date)] 续采场景：$SCENE_NAME (组 $RESUME_GROUP_ID, 已有 $RESUME_EXISTING_TARGETS/$TARGETS_NUM, 剩余 $RESUME_REMAINING)"
        fi
    fi

    # 检查场景的任务组数量

    if [ "$RESUME_MODE" -eq 0 ] && [ -d "$SAVE_SCENE_DIR" ]; then
        GROUP_VIEW="$(python3 - "$TOOLS_ROOT/data_collection" "$SAVE_SCENE_DIR" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from sample_layout import list_scene_samples

try:
    rows = list_scene_samples(sys.argv[2])
except ValueError as error:
    print("layout_error: %s" % error, file=sys.stderr)
    raise SystemExit(2)
groups = sorted({int(row["group_id"]) for row in rows})
print(len(groups))
print(groups[-1] if groups else 0)
PY
)" || { echo -e "[$(date)] 错误：场景布局冲突，停止采集：$SCENE_NAME" >&2; exit 2; }
        EXISTING_GROUPS=$(printf '%s\n' "$GROUP_VIEW" | sed -n '1p')
        MAX_EXISTING_NUM=$(printf '%s\n' "$GROUP_VIEW" | sed -n '2p')

        if [ "$EXISTING_GROUPS" -ge "$TASK_GROUPS_NUM" ]; then
            echo -e "[$(date)] 跳过已采集完毕的场景：$SCENE_NAME (当前任务组数量：$EXISTING_GROUPS/$TASK_GROUPS_NUM)\n"
            continue

        else
            ACTUAL_TASK_GROUPS_NUM=$((TASK_GROUPS_NUM - EXISTING_GROUPS))
            echo -e "[$(date)] 开始采集场景：$SCENE_NAME (当前任务组数量：$EXISTING_GROUPS/$TASK_GROUPS_NUM)"
            START_ID=$((MAX_EXISTING_NUM + 1))
        fi
    elif [ "$RESUME_MODE" -eq 0 ]; then
        echo -e "[$(date)] 开始采集场景：$SCENE_NAME (当前任务组数量：0/$TASK_GROUPS_NUM)"
    fi

    # 启动 scene.sh
    if [ "$RESUME_MODE" -eq 1 ]; then
        run_resume_scene
    else
        run_fresh_scene
    fi
    
    # 处理 scene.sh 退出码
    EXIT_CODE=$?
    SCENE_RETRIES=0
    while [ "$SCENE_RETRIES" -lt "$SCENE_RETRY_BUDGET" ]; do
        if [ "$EXIT_CODE" -ne 1 ] && [ "$EXIT_CODE" -ne 2 ]; then
            break
        fi
        SCENE_RETRIES=$((SCENE_RETRIES + 1))
        if [ "$EXIT_CODE" -eq 1 ]; then
            RESUME_RC=0
            RESUME_ENV="$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" resume-info \
                --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
                --targets-num "$TARGETS_NUM" 2>/dev/null)" || RESUME_RC=$?
            if [ "$RESUME_RC" -eq 2 ]; then
                echo -e "[$(date)] 错误：场景布局冲突或身份重复，停止采集：$SCENE_NAME" >&2
                exit 2
            fi
            [ -n "$RESUME_ENV" ] || break
            eval "$RESUME_ENV"
            ACTUAL_TASK_GROUPS_NUM=1
            START_ID="$RESUME_GROUP_ID"
            echo "[$(date)] partial 场景自动重试 $SCENE_RETRIES/$SCENE_RETRY_BUDGET: $SCENE_NAME (组 $RESUME_GROUP_ID, 剩余 $RESUME_REMAINING)"
            run_resume_scene
        else
            echo "[$(date)] failed 场景自动重试 $SCENE_RETRIES/$SCENE_RETRY_BUDGET: $SCENE_NAME"
            python3 "$TOOLS_ROOT/data_collection/scene_state.py" clean-empty-sequences \
                --scene-dir "$SAVE_SCENE_DIR" >/dev/null 2>&1 || true
            ACTUAL_TASK_GROUPS_NUM=$TASK_GROUPS_NUM
            START_ID=1
            run_fresh_scene
        fi
        EXIT_CODE=$?
    done
    LAST_SCENE_EXIT_CODE=$EXIT_CODE

    if [ "$EXIT_CODE" -eq 0 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 场景 $SCENE_NAME 采集成功，退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"

    elif [ "$EXIT_CODE" -eq 1 ]; then
        COLLECT_SCENES_COUNT=$((COLLECT_SCENES_COUNT + 1))
        echo -e "[$(date)] 警告：场景 $SCENE_NAME 部分采集成功（有任务组失败），退出码: $EXIT_CODE"
        echo -e "[$(date)] 已成功采集 $COLLECT_SCENES_COUNT 个场景！(采集场景数量最大限制: $MAX_SCENES_NUM)\n"

    elif [ "$EXIT_CODE" -eq 2 ]; then
        echo -e "[$(date)] 错误：所有任务组采集失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"

    elif [ "$EXIT_CODE" -eq 3 ]; then
        echo -e "[$(date)] 错误：Planner 节点崩溃，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"

    elif [ "$EXIT_CODE" -eq 4 ]; then
        echo -e "[$(date)] 错误：目标点生成失败，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"

    elif [ "$EXIT_CODE" -eq 99 ]; then
        echo -e "[$(date)] 警告：用户提前终止，停止采集，退出码: $EXIT_CODE\n"
        LAST_SCENE_EXIT_CODE=99
        break

    elif [ "$EXIT_CODE" -eq 404 ]; then
        echo -e "[$(date)] 错误：出现未知错误，跳过场景: $SCENE_NAME，退出码: $EXIT_CODE\n"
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
trap '' SIGINT
exit 0
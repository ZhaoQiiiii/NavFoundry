#!/bin/bash

# 参数配置
SRC_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
export LIDAR_RENDER_ENABLED="${ZW_LIDAR_RENDER_ENABLED:-$LIDAR_RENDER_ENABLED}"
export VISUALIZATION_MODE="${ZW_VISUALIZATION_MODE:-$VISUALIZATION_MODE}"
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

TEMP_DIR="${ZW_TEMP_DIR:-$COLLECTION_ROOT/temp}" # 临时文件目录（批量模式由 ZW_TEMP_DIR 覆盖）
if [ -n "${ZW_NAV_EVAL_DIR:-}" ]; then
    eval_real="$(realpath -m "$ZW_NAV_EVAL_DIR")"
    temp_real="$(realpath -m "$TEMP_DIR")"
    case "$eval_real" in
        "$temp_real"|"$temp_real"/*)
            echo "错误: ZW_NAV_EVAL_DIR 不能位于会被清空的临时目录: $ZW_NAV_EVAL_DIR" >&2
            exit 2
            ;;
    esac
fi
rm -rf "$TEMP_DIR" && mkdir -p "$TEMP_DIR"

# 批量模式：使用调度器冻结的计划，跳过生成；输出到尝试目录而不是 data/staging。
PLAN_DIR="${ZW_PLAN_DIR:-}"
PLAN_ONLY="${ZW_PLAN_ONLY:-0}"
OUTPUT_ROOT="${ZW_OUTPUT_ROOT:-}"
GROUP_RESULT_DIR="${ZW_GROUP_RESULT_DIR:-}"
GROUP_FILTER="${ZW_GROUP_IDS:-}"
GROUP_FILTER="${GROUP_FILTER//,/ }"
SCENE_KEY="${ZW_SCENE_KEY:-}"
ATTEMPT_ID="${ZW_ATTEMPT_ID:-}"

# collect_scene 被批量入口直接调用时没有 collect_dataset.sh 导出的函数
if ! declare -F IS_DISCRETE_TASK >/dev/null; then
    DISCRETE_TASKS="point"
    IS_DISCRETE_TASK() { [[ " $DISCRETE_TASKS " =~ " $TARGET_TYPE " ]]; }
fi

TEMP_SAVE_DATA_DIR="$TEMP_DIR/collect_data" # 当前任务组数据保存目录 (临时)
rm -rf "$TEMP_SAVE_DATA_DIR"
mkdir -p "$TEMP_SAVE_DATA_DIR"

if [ -n "$PLAN_DIR" ]; then
    SCENE_PLANS_DIR="$PLAN_DIR"
else
    SCENE_PLANS_DIR="$TEMP_SAVE_DATA_DIR/scene_plans"
fi
ALL_TASK_FILE="$SCENE_PLANS_DIR/all_tasks.txt" # 所有任务组文件 (临时)
export TASK_FILE="$TEMP_DIR/task.txt"  # 当前任务组文件 (临时)

echo "$SCENE_DIR" > "$TEMP_DIR/scene.txt"  # 场景目录
SCENE_NAME=$(basename "$SCENE_DIR")  # 场景名称
DATASET_NAME=$(basename "$(dirname "$SCENE_DIR")")  # 数据集名称
DATASETS_DIR=$(dirname "$(dirname "$SCENE_DIR")")  # 数据集目录
SAVE_SCENE_DIR="$STAGING_DATA_DIR/$DATASET_NAME/$SCENE_NAME/$TARGET_TYPE"  # 场景数据暂存目录


# 生成指定类型目标点；批量模式直接使用冻结计划
if [ -n "$PLAN_DIR" ]; then
    echo -e "[$(date)] 使用冻结计划: $SCENE_PLANS_DIR"
else
    rm -rf "$SCENE_PLANS_DIR"
    mkdir -p "$SCENE_PLANS_DIR"

    echo -e "[$(date)] 开始生成 $TARGET_TYPE 目标点 (目标组数: $TASK_GROUPS_NUM)"
    bash "$SCRIPTS_ROOT/shared/targets_generator.sh" \
      $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $SCENE_PLANS_DIR $START_ID
    GEN_EXIT_CODE=$?

    if [ $GEN_EXIT_CODE -eq 130 ]; then
        echo -e "[$(date)] 用户在目标点生成阶段中断，终止采集！"
        exit 99
    fi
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

if [ $VALID_GROUPS_NUM -eq 0 ]; then
    echo -e "[$(date)] 错误：未生成任何有效任务组！"
    exit 4
elif [ $VALID_GROUPS_NUM -lt $TASK_GROUPS_NUM ]; then
    echo -e "[$(date)] 警告：有效任务组数量不足 ($VALID_GROUPS_NUM/$TASK_GROUPS_NUM)，将以当前数量继续采集！"
fi

echo -e "[$(date)] 成功生成 $VALID_GROUPS_NUM/$TASK_GROUPS_NUM 组目标点！"

# 批量模式：从冻结计划读取逻辑组的预期记录数
plan_group_meta() {
    local gid="$1"
    [ -n "$PLAN_DIR" ] && [ -f "$PLAN_DIR/plan.json" ] || return 1
    python3 -c 'import json, sys
plan = json.load(open(sys.argv[1]))
for g in plan.get("groups", []):
    if g.get("group_id") == sys.argv[2]:
        print(g["targets_in_group"], g["expected_samples"])
        break' "$PLAN_DIR/plan.json" "$gid" 2>/dev/null
}

# 批量模式：为调度器写组完成/失败记录
write_group_result() {
    local gid="$1" status="$2" expected="$3" actual="$4" cycles="$5" reason="$6"
    [ -n "$GROUP_RESULT_DIR" ] || return 0
    mkdir -p "$GROUP_RESULT_DIR"
    printf '{"schema":"zero-foundry/group-result-v1","scene_key":"%s","attempt_id":"%s","group_id":"%s","status":"%s","expected_samples":%d,"actual_samples":%d,"collect_cycles":%d,"reason":"%s","artifact_rel":"groups/%s","finished_at":"%s"}\n' \
        "$SCENE_KEY" "$ATTEMPT_ID" "$gid" "$status" "$expected" "$actual" "$cycles" "$reason" "$gid" "$(date -Iseconds)" \
        > "$GROUP_RESULT_DIR/group_${gid}.json"
    if [ -n "${ZW_NAV_EVAL_DIR:-}" ]; then
        python3 - "$ZW_NAV_EVAL_DIR/lifecycle.jsonl" "$gid" "$status" "$reason" \
            "${ZW_NAV_RUN_ID:-}" <<'PY'
import json
import re
import sys
import time

path, group_id, status, reason, run_id = sys.argv[1:6]
match = re.search(r"_g(\d+)_c(\d+)_", run_id or "")
payload = {
    "schema": "zero-foundry/navigation-lifecycle-v1",
    "run_id": run_id,
    "group_id": str(group_id),
    "cycle": int(match.group(2)) if match else 0,
    "event": "archive_done",
    "stamp": time.time(),
    "monotonic": time.monotonic(),
    "ros_stamp": None,
    "source": "collect_scene",
    "details": {"status": status, "reason": reason},
}
with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
PY
    fi
}

# 实验记录：每个 cycle 一个持久目录；普通采集无 ZW_NAV_EVAL_DIR 时全部 no-op
start_nav_eval_run() {
    local gid="$1" cycle="$2"
    ZW_NAV_RUN_DIR=""
    ZW_NAV_RUN_ID=""
    [ -n "${ZW_NAV_EVAL_DIR:-}" ] || return 0
    local stamp
    stamp="$(date +%Y%m%d_%H%M%S)_g${gid}_c${cycle}_$$"
    export ZW_NAV_RUN_ID="$stamp"
    export ZW_NAV_RUN_DIR="$ZW_NAV_EVAL_DIR/runs/$stamp"
    mkdir -p "$ZW_NAV_RUN_DIR"
    python3 - "$ZW_NAV_RUN_DIR/collection.json" "$stamp" "$SCENE_DIR" "$SCENE_NAME" \
        "${SCENE_KEY:-}" "${ATTEMPT_ID:-}" "$gid" "$cycle" <<'PY'
import json
import sys
import time

path, run_id, scene_dir, scene_name, scene_key, attempt_id, group_id, cycle = sys.argv[1:9]
payload = {
    "schema": "zero-foundry/collection-run-v1",
    "run_id": run_id,
    "scene_dir": scene_dir,
    "scene_name": scene_name,
    "scene_key": scene_key,
    "attempt_id": attempt_id,
    "group_id": group_id,
    "cycle": int(cycle),
    "exit_code": None,
    "status": "running",
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "finished_at": None,
}
with open(path, "w", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, sort_keys=True) + "\n")
PY
}

finish_nav_eval_run() {
    local exit_code="$1"
    [ -n "${ZW_NAV_RUN_DIR:-}" ] || return 0
    [ -f "$ZW_NAV_RUN_DIR/collection.json" ] || return 0
    python3 - "$ZW_NAV_RUN_DIR/collection.json" "$exit_code" <<'PY'
import json
import os
import sys
import time

path, code = sys.argv[1], int(sys.argv[2])
with open(path, encoding="utf-8") as handle:
    payload = json.load(handle)
status_map = {
    0: "complete",
    1: "timeout",
    3: "planner_crash",
    5: "renderer_failed",
    99: "interrupted",
    130: "interrupted",
}
payload.update(
    {
        "exit_code": code,
        "status": status_map.get(code, "failed"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
)
temp = path + ".tmp"
with open(temp, "w", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, sort_keys=True) + "\n")
os.replace(temp, path)
PY
}

# 计划阶段：生成 plan.json 后退出，等待调度器冻结计划
if [ "$PLAN_ONLY" = "1" ]; then
    # 首次计划即固化扰动偏移，重试复用同一份 offset.txt
    if [ "$VALID_GROUPS_NUM" -gt 0 ] && [ "${GROUP_HEADERS[1]}" -gt "${GROUP_HEADERS[0]}" ]; then
        FIRST_START=${GROUP_HEADERS[0]}
        FIRST_LEN=$((GROUP_HEADERS[1] - FIRST_START))
        printf '%s\n' "${ALL_LINES[@]:$((FIRST_START - 1)):$FIRST_LEN}" > "$TEMP_DIR/first_group_task.txt"
        OFFSET_FILE="$SCENE_PLANS_DIR/offset.txt" \
            bash "$SCRIPTS_ROOT/container/offset.sh" "$TEMP_DIR/first_group_task.txt" 2>/dev/null || true
    fi
    DISCRETE_FLAG=0
    IS_DISCRETE_TASK && DISCRETE_FLAG=1
    python3 "$COLLECTION_ROOT/tools/batch_collection/scene_plan.py" build \
        --tasks-dir "$SCENE_PLANS_DIR" --plan-out "$TEMP_DIR/plan.json" \
        --scene-dir "$SCENE_DIR" --scene-key "${SCENE_KEY:-unknown}" \
        --target-type "$TARGET_TYPE" --yaw-mode "$YAW_MODE" \
        --discrete "$DISCRETE_FLAG" --executions "$EXECUTIONS_NUM" \
        --targets-num "${TARGETS_NUM:-0}" --groups-requested "$TASK_GROUPS_NUM" \
        || { echo -e "[$(date)] 错误: 生成 plan.json 失败！"; exit 4; }
    echo -e "[$(date)] 计划已生成: $TEMP_DIR/plan.json"
    exit 0
fi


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
GROUP_RENDER_FAILED="false"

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
        GROUP_ID="${BASH_REMATCH[1]}"

        # 检查当前任务组编号是否小于 START_GROUP
        if [ $CURRENT_GROUP -lt $START_GROUP ]; then
            CURRENT_LINE=${GROUP_HEADERS[$CURRENT_GROUP]}
            continue
        fi

        # 批量重试只采集计划中缺失的逻辑组
        if [ -n "$GROUP_FILTER" ] && [[ " $GROUP_FILTER " != *" $GROUP_ID "* ]]; then
            CURRENT_LINE=${GROUP_HEADERS[$CURRENT_GROUP]}
            continue
        fi

        # 读取当前任务组数据（根据相邻 Group header 间距自动推断行数）
        DATA_LINES=$((${GROUP_HEADERS[$CURRENT_GROUP]} - CURRENT_LINE - 1))

        # 计算目标文件数量；批量模式以冻结计划为准
        if IS_DISCRETE_TASK; then
            TARGETS_IN_GROUP=$((DATA_LINES - 1))
            TARGET_FILES=$((EXECUTIONS_NUM * TARGETS_IN_GROUP))
            ORGANIZE_FILES_PER_GROUP=$TARGETS_IN_GROUP
            COLLECT_MODE="discrete"
        else
            TARGET_FILES=$EXECUTIONS_NUM
            TARGETS_IN_GROUP=$((DATA_LINES - 1))
            ORGANIZE_FILES_PER_GROUP=$EXECUTIONS_NUM
            COLLECT_MODE="continuous"
        fi
        if PLAN_META=$(plan_group_meta "$GROUP_ID"); then
            TARGETS_IN_GROUP=$(awk '{print $1}' <<<"$PLAN_META")
            TARGET_FILES=$(awk '{print $2}' <<<"$PLAN_META")
            if IS_DISCRETE_TASK; then
                ORGANIZE_FILES_PER_GROUP=$TARGETS_IN_GROUP
            else
                ORGANIZE_FILES_PER_GROUP=$TARGET_FILES
            fi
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
            echo -e "[$(date)] 任务组 $CURRENT_GROUP - 第 $cycle 次执行"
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
                echo -e "[$(date)] 已收集足够文件，跳出执行循环！"
                break
            fi

            # 将当前任务组数据（init行 + 目标行）写入 task.txt
            printf '%s\n' "${ALL_LINES[@]:$CURRENT_LINE:$DATA_LINES}" > "$TASK_FILE"

            # 实验记录目录与退出码独立于临时采集数据
            start_nav_eval_run "$GROUP_ID" "$cycle"

            # 启动 collect_group.sh
            (
                cd "$SRC_DIR" || exit 404
                "$SCRIPTS_ROOT/container/collect_group.sh" "$COLLECT_MODE" "$YAW_MODE"
            )

            # 处理 collect_group.sh 退出码
            EXIT_CODE=$?
            finish_nav_eval_run "$EXIT_CODE"
            if [ $EXIT_CODE -eq 0 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行正常退出！"
            elif [ $EXIT_CODE -eq 1 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行采集超时！"
                GROUP_TIMEOUT="true"
                break

            elif [ $EXIT_CODE -eq 130 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行被用户中断！"
                write_group_result "$GROUP_ID" failed "$TARGET_FILES" 0 "$((cycle-1))" "interrupted"
                INTERRUPT_FLAG="true"
                break 2
            elif [ $EXIT_CODE -eq 3 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行: 轨迹规划器节点崩溃！"
                write_group_result "$GROUP_ID" failed "$TARGET_FILES" 0 "$((cycle-1))" "planner_crash"
                PLANNER_CRASH="true"
                break 2
            elif [ $EXIT_CODE -eq 5 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行: 渲染器意外退出！"
                GROUP_RENDER_FAILED="true"
                break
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

        # 处理内层循环结束：区分成功与失败（超时/渲染器退出）
        if [ "$GROUP_TIMEOUT" = "true" ] || [ "$GROUP_RENDER_FAILED" = "true" ]; then
            if [ "$GROUP_RENDER_FAILED" = "true" ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 渲染器失败，丢弃残余数据，记录并继续"
                write_group_result "$GROUP_ID" failed "$TARGET_FILES" 0 "$((cycle-1))" "renderer_failed"
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 超时，丢弃残余数据，记录并继续"
                write_group_result "$GROUP_ID" failed "$TARGET_FILES" 0 "$((cycle-1))" "timeout"
            fi
            echo "$GROUP_ID" >> "$UNCOLLECTED_GROUPS_FILE"
            find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
            FAILED_GROUPS=$((FAILED_GROUPS + 1))
            GROUP_TIMEOUT="false"
            GROUP_RENDER_FAILED="false"
        else
            # 归档当前任务组数据 (collect_data --> data/staging 或尝试目录)
            ARCHIVE_RC=0
            if [ -n "$OUTPUT_ROOT" ]; then
                bash "$SCRIPTS_ROOT/shared/data_manager.sh" organize --files-per-group $ORGANIZE_FILES_PER_GROUP --source-dir "$TEMP_SAVE_DATA_DIR" --target-dir "$OUTPUT_ROOT" --target-name "$GROUP_ID" || ARCHIVE_RC=$?
            else
                bash "$SCRIPTS_ROOT/shared/data_manager.sh" organize --files-per-group $ORGANIZE_FILES_PER_GROUP --source-dir "$TEMP_SAVE_DATA_DIR" --target-dir "$SAVE_SCENE_DIR" || ARCHIVE_RC=$?
            fi
            if [ "$ARCHIVE_RC" -ne 0 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 归档失败 (exit $ARCHIVE_RC)！"
                write_group_result "$GROUP_ID" failed "$TARGET_FILES" 0 "$((cycle-1))" "archive_failed"
                echo "$GROUP_ID" >> "$UNCOLLECTED_GROUPS_FILE"
                find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                FAILED_GROUPS=$((FAILED_GROUPS + 1))
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 的执行已完成，共执行了 $((cycle-1)) 次！"
                ACTUAL_SAMPLES=$TARGET_FILES
                if [ -n "$OUTPUT_ROOT" ] && [ -d "$OUTPUT_ROOT/$GROUP_ID" ]; then
                    ACTUAL_SAMPLES=$(find "$OUTPUT_ROOT/$GROUP_ID" -type f -name data.csv | wc -l)
                fi
                write_group_result "$GROUP_ID" complete "$TARGET_FILES" "$ACTUAL_SAMPLES" "$((cycle-1))" ""
                find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                SUCCESSFUL_GROUPS=$((SUCCESSFUL_GROUPS + 1))
            fi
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
}


# 采集成功/部分成功后生成 WAM 训练包。batch 模式由调度器在组提交后导出。
run_wam_export() {
    local source="$1"
    if [ "${WAM_EXPORT_ENABLED:-True}" != "True" ]; then
        return 0
    fi
    if [ -n "${OUTPUT_ROOT:-}" ]; then
        return 0
    fi
    local output="${WAM_EXPORT_OUTPUT_DIR:-$DATA_OUTPUT_DIR/wam}"
    echo -e "[$(date)] 生成 WAM 训练包: $source -> $output"
    bash "$SCRIPTS_ROOT/build_wam_dataset.sh" \
        --config "$COLLECTION_CONFIG" --source "$source" --output "$output" \
        2>&1 | tee -a "$LOG_DIR/wam_export.log"
    return "${PIPESTATUS[0]}"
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
        if [ -z "$OUTPUT_ROOT" ]; then
            stage_scene_plans
            if [ -s "$UNCOLLECTED_GROUPS_FILE" ]; then
                trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"
            fi
        fi
        echo -e "[$(date)] 已成功转移数据！"
        run_wam_export "$SAVE_SCENE_DIR" || true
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
        if [ -z "$OUTPUT_ROOT" ]; then
            stage_scene_plans
            if [ -s "$UNCOLLECTED_GROUPS_FILE" ]; then
                trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"
            fi
        fi
        echo -e "[$(date)] 已成功转移数据！"
        run_wam_export "$SAVE_SCENE_DIR" || true
    else
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移！"
    fi
    exit 99

elif [ $FAILED_GROUPS -gt 0 ]; then
    if [ $SUCCESSFUL_GROUPS -eq 0 ]; then
        echo -e "[$(date)] 当前场景 $SCENE_NAME 所有任务组均失败（超时或渲染器退出）！"
        echo -e "[$(date)] 无成功采集的任务组，跳过数据转移！"
        exit 2
    fi

    echo -e "\n[$(date)] 采集完成，$SUCCESSFUL_GROUPS 个成功，$FAILED_GROUPS 个失败（超时或渲染器退出）！"
    echo -e "[$(date)] 正在转移已采集数据..."
    trap '' SIGINT

    if [ -z "$OUTPUT_ROOT" ]; then
        stage_scene_plans
        trim_uncollected_groups "$UNCOLLECTED_GROUPS_FILE" "$SAVE_SCENE_DIR/scene_plans"
    fi

    echo -e "[$(date)] 已成功转移数据！"
    run_wam_export "$SAVE_SCENE_DIR" || true
    exit 1

else
    echo -e "[$(date)] 所有任务组处理完成！"
    echo -e "[$(date)] 正在转移已采集数据..."
    if [ -z "$OUTPUT_ROOT" ]; then
        stage_scene_plans
    fi
    echo -e "[$(date)] 已成功转移数据！"
    WAM_EXPORT_RC=0
    run_wam_export "$SAVE_SCENE_DIR" || WAM_EXPORT_RC=$?
    if [ "$WAM_EXPORT_RC" -ne 0 ]; then
        echo -e "[$(date)] WAM 训练包导出未满足请求阶段 (exit $WAM_EXPORT_RC)！" >&2
        exit "$WAM_EXPORT_RC"
    fi
    exit 0
fi

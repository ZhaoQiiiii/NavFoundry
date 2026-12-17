#!/bin/bash

# 参数配置
SRC_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/utils/config_entry.sh" exec "$0" "$@"
fi
source "$RUNTIME_ROOT/utils/record_status.sh"
SCENE_DIR="$2"
DATA_ROOT="$3"
TARGET_TYPE="$4"
YAW_MODE="$5"
TASK_GROUPS_NUM="$6"
TARGETS_NUM="$7"
START_ID="$8"
TARGET_INDEX_OFFSET="${TARGET_INDEX_OFFSET:-0}"
RESUME_GROUP_ID="${RESUME_GROUP_ID:-}"
RESUME_EXISTING_TARGETS="${RESUME_EXISTING_TARGETS:-0}"
RESUME_TOTAL_TARGETS="${RESUME_TOTAL_TARGETS:-$TARGETS_NUM}"
SCENE_TARGET_GROUPS_NUM="${RESUME_TARGET_GROUPS_NUM:-$TASK_GROUPS_NUM}"
export TARGET_INDEX_OFFSET

trap '' PIPE
SIG_RECEIVED=false
trap 'SIG_RECEIVED=true' SIGINT

TEMP_DIR="${TEMP_DIR:-$COLLECTION_ROOT/temp}" # 临时文件目录（批量模式由 TEMP_DIR 覆盖）
if [ -n "${NAV_EVAL_DIR:-}" ]; then
    eval_real="$(realpath -m "$NAV_EVAL_DIR")"
    temp_real="$(realpath -m "$TEMP_DIR")"
    case "$eval_real" in
        "$temp_real"|"$temp_real"/*)
            echo "错误: NAV_EVAL_DIR 不能位于会被清空的临时目录: $NAV_EVAL_DIR" >&2
            exit 2
            ;;
    esac
fi
rm -rf "$TEMP_DIR" && mkdir -p "$TEMP_DIR"

# 批量模式：使用调度器冻结的计划，跳过生成；输出到尝试目录而不是数据根目录。
PLAN_DIR="${PLAN_DIR:-}"
PLAN_ONLY="${PLAN_ONLY:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
GROUP_RESULT_DIR="${GROUP_RESULT_DIR:-}"
GROUP_FILTER="${GROUP_IDS:-}"
GROUP_FILTER="${GROUP_FILTER//,/ }"
SCENE_KEY="${SCENE_KEY:-}"
REPEAT_ID="${REPEAT_ID:-}"

# scene.sh 被批量入口直接调用时没有 dataset.sh 导出的函数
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
SAVE_SCENE_DIR="$DATA_ROOT/$DATASET_NAME/$SCENE_NAME"  # 场景数据目录

# 场景状态与失败区域保存在场景目录的 states.json；批量/计划模式没有跨运行状态。
if [ -z "$OUTPUT_ROOT" ] && [ "$PLAN_ONLY" != "1" ]; then
    mkdir -p "$SAVE_SCENE_DIR"
    TARGET_STATE_FILE="$SAVE_SCENE_DIR/states.json"
else
    TARGET_STATE_FILE=""
fi
export TARGET_STATE_FILE

# 目标生成器仍读取 JSONL；这里从 states.json 导出本次目标类型的失败区域。
TARGET_FAILURE_FILE="$TEMP_DIR/target_failures.jsonl"
rm -f "$TARGET_FAILURE_FILE"
if [ -n "$TARGET_STATE_FILE" ] && [ -f "$TARGET_STATE_FILE" ]; then
    python3 "$TOOLS_ROOT/data_collection/scene_state.py" export-failures \
        --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
        > "$TARGET_FAILURE_FILE" 2>/dev/null || true
fi
if [ -n "$RESUME_GROUP_ID" ] && [ -n "$TARGET_STATE_FILE" ]; then
    python3 "$TOOLS_ROOT/data_collection/scene_state.py" existing-targets \
        --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
        --group-id "$RESUME_GROUP_ID" >> "$TARGET_FAILURE_FILE" 2>/dev/null || true
fi
export TARGET_FAILURE_FILE

refresh_scene_records() {
    [ -n "$TARGET_STATE_FILE" ] || return 0
    [ -d "$SAVE_SCENE_DIR" ] || return 0
    python3 "$TOOLS_ROOT/data_manager/records_generator.py" \
        --scene_dir "$SAVE_SCENE_DIR" >/dev/null 2>&1 || true
}

write_scene_state() {
    local status="$1" exit_code="$2"
    [ -n "$TARGET_STATE_FILE" ] || return 0
    python3 "$TOOLS_ROOT/data_collection/scene_state.py" update \
        --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
        --status "$status" --exit-code "$exit_code" \
        --target-groups-num "${SCENE_TARGET_GROUPS_NUM:-0}" >/dev/null 2>&1 || true
    refresh_scene_records
}


# 生成指定类型目标点；批量模式直接使用冻结计划
if [ -n "$PLAN_DIR" ]; then
    echo -e "[$(date)] 使用冻结计划: $SCENE_PLANS_DIR"
else
    rm -rf "$SCENE_PLANS_DIR"
    mkdir -p "$SCENE_PLANS_DIR"

    echo -e "[$(date)] 开始生成 $TARGET_TYPE 目标点 (目标组数: $TASK_GROUPS_NUM)"
    bash "$RUNTIME_ROOT/utils/targets_generator.sh" \
      $TASK_GROUPS_NUM $TARGETS_NUM $SCENE_DIR $SCENE_PLANS_DIR $START_ID
    GEN_EXIT_CODE=$?

    if [ $GEN_EXIT_CODE -eq 130 ]; then
        echo -e "[$(date)] 用户在目标点生成阶段中断，终止采集！"
        write_scene_state interrupted 99
        exit 99
    fi
fi

if [ ! -f "$ALL_TASK_FILE" ]; then
    echo -e "[$(date)] 错误: $ALL_TASK_FILE 文件不存在！"
    echo -e "[$(date)] 跳过场景: $SCENE_NAME\n"
    if [ -n "$RESUME_GROUP_ID" ]; then
        write_scene_state partial 4
    else
        write_scene_state failed 4
    fi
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
    if [ -n "$RESUME_GROUP_ID" ]; then
        write_scene_state partial 4
    else
        write_scene_state failed 4
    fi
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
    printf '{"schema":"zero-foundry/group-result-v1","scene_key":"%s","repeat_id":"%s","group_id":"%s","status":"%s","expected_samples":%d,"actual_samples":%d,"collect_cycles":%d,"reason":"%s","artifact_rel":"groups/%s","finished_at":"%s"}\n' \
        "$SCENE_KEY" "$REPEAT_ID" "$gid" "$status" "$expected" "$actual" "$cycles" "$reason" "$gid" "$(date -Iseconds)" \
        > "$GROUP_RESULT_DIR/group_${gid}.json"
    if [ -n "${NAV_EVAL_DIR:-}" ]; then
        python3 - "$NAV_EVAL_DIR/lifecycle.jsonl" "$gid" "$status" "$reason" \
            "${NAV_RUN_ID:-}" <<'PY'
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

# 实验记录：每个 cycle 一个持久目录；普通采集无 NAV_EVAL_DIR 时全部 no-op
start_nav_eval_run() {
    local gid="$1" cycle="$2"
    NAV_RUN_DIR=""
    NAV_RUN_ID=""
    [ -n "${NAV_EVAL_DIR:-}" ] || return 0
    local stamp
    stamp="$(date +%Y%m%d_%H%M%S)_g${gid}_c${cycle}_$$"
    export NAV_RUN_ID="$stamp"
    export NAV_RUN_DIR="$NAV_EVAL_DIR/runs/$stamp"
    mkdir -p "$NAV_RUN_DIR"
    python3 - "$NAV_RUN_DIR/collection.json" "$stamp" "$SCENE_DIR" "$SCENE_NAME" \
        "${SCENE_KEY:-}" "${REPEAT_ID:-}" "$gid" "$cycle" <<'PY'
import json
import sys
import time

path, run_id, scene_dir, scene_name, scene_key, repeat_id, group_id, cycle = sys.argv[1:9]
payload = {
    "schema": "zero-foundry/collection-run-v1",
    "run_id": run_id,
    "scene_dir": scene_dir,
    "scene_name": scene_name,
    "scene_key": scene_key,
    "repeat_id": repeat_id,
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
    [ -n "${NAV_RUN_DIR:-}" ] || return 0
    [ -f "$NAV_RUN_DIR/collection.json" ] || return 0
    python3 - "$NAV_RUN_DIR/collection.json" "$exit_code" <<'PY'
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
    7: "partial",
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
            bash "$RUNTIME_ROOT/utils/offset.sh" "$TEMP_DIR/first_group_task.txt" 2>/dev/null || true
    fi
    DISCRETE_FLAG=0
    IS_DISCRETE_TASK && DISCRETE_FLAG=1
    python3 "$COLLECTION_ROOT/tools/batch_collection/scene_plan.py" build \
        --tasks-dir "$SCENE_PLANS_DIR" --plan-out "$TEMP_DIR/plan.json" \
        --scene-dir "$SCENE_DIR" --scene-key "${SCENE_KEY:-unknown}" \
        --target-type "$TARGET_TYPE" --yaw-mode "$YAW_MODE" \
        --discrete "$DISCRETE_FLAG" \
        --targets-num "${TARGETS_NUM:-0}" --groups-requested "$TASK_GROUPS_NUM" \
        || { echo -e "[$(date)] 错误: 生成 plan.json 失败！"; exit 4; }
    echo -e "[$(date)] 计划已生成: $TEMP_DIR/plan.json"
    exit 0
fi


# 循环处理每个任务组
START_GROUP=0
CURRENT_LINE=1
CURRENT_GROUP=0


SUCCESSFUL_GROUPS=0
PARTIAL_GROUPS=0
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
        export GROUP_ID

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

        # 离散任务：每个目标点一个样本
        TARGETS_IN_GROUP=$((DATA_LINES - 1))
        TARGET_FILES=$TARGETS_IN_GROUP
        if PLAN_META=$(plan_group_meta "$GROUP_ID"); then
            TARGETS_IN_GROUP=$(awk '{print $1}' <<<"$PLAN_META")
            TARGET_FILES=$(awk '{print $2}' <<<"$PLAN_META")
        fi

        # 续采时组内已有样本，完成判定要加上已有数量。
        EXPECTED_SAMPLES=$TARGET_FILES
        if [ -n "$RESUME_GROUP_ID" ] && [ "$GROUP_ID" = "$RESUME_GROUP_ID" ]; then
            EXPECTED_SAMPLES=$((RESUME_EXISTING_TARGETS + TARGET_FILES))
        fi

        # 循环执行直到当前任务组收集到足够文件
        cycle=1
        GROUP_PARTIAL="false"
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

            # 启动 group.sh
            (
                cd "$SRC_DIR" || exit 404
                "$SCRIPT_DIR/group.sh" "$YAW_MODE"
            )

            # 处理 group.sh 退出码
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
                write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "interrupted"
                INTERRUPT_FLAG="true"
                break 2
            elif [ $EXIT_CODE -eq 3 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行: 轨迹规划器节点崩溃！"
                write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "planner_crash"
                PLANNER_CRASH="true"
                break 2
            elif [ $EXIT_CODE -eq 5 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行: 渲染器意外退出！"
                GROUP_RENDER_FAILED="true"
                break
            elif [ $EXIT_CODE -eq 7 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行部分完成，保留已成功样本！"
                GROUP_PARTIAL="true"
                break
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP | 第 $cycle 次执行出现异常错误！"
                write_scene_state failed 404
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
                write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "renderer_failed"
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 超时，丢弃残余数据，记录并继续"
                write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "timeout"
            fi
            find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
            FAILED_GROUPS=$((FAILED_GROUPS + 1))
            GROUP_TIMEOUT="false"
            GROUP_RENDER_FAILED="false"
        else
            # 归档当前任务组数据 (collect_data --> 数据根目录或尝试目录)
            ARCHIVE_RC=0
            if [ -n "$OUTPUT_ROOT" ]; then
                bash "$RUNTIME_ROOT/utils/data_manager.sh" organize \
                    --source-dir "$TEMP_SAVE_DATA_DIR" \
                    --target-dir "$OUTPUT_ROOT" \
                    --target-name "$GROUP_ID" \
                    --layout grouped || ARCHIVE_RC=$?
            else
                bash "$RUNTIME_ROOT/utils/data_manager.sh" organize \
                    --source-dir "$TEMP_SAVE_DATA_DIR" \
                    --target-dir "$SAVE_SCENE_DIR" \
                    --target-name "$GROUP_ID" \
                    --start-index "$((TARGET_INDEX_OFFSET + 1))" \
                    --layout flat || ARCHIVE_RC=$?
            fi
            if [ "$ARCHIVE_RC" -ne 0 ]; then
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 归档失败 (exit $ARCHIVE_RC)！"
                write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "archive_failed"
                find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                FAILED_GROUPS=$((FAILED_GROUPS + 1))
            else
                echo -e "[$(date)] 任务组 $CURRENT_GROUP 的执行已完成，共执行了 $cycle 次！"
                ACTUAL_SAMPLES=0
                GROUP_COUNT_FAILED="false"
                if [ -n "$OUTPUT_ROOT" ]; then
                    if ! ACTUAL_SAMPLES=$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" count-published-dir \
                            --dir "$OUTPUT_ROOT/$GROUP_ID"); then
                        echo -e "[$(date)] 任务组 $CURRENT_GROUP 计数发现目录错误！"
                        write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "layout_conflict"
                        FAILED_GROUPS=$((FAILED_GROUPS + 1))
                        GROUP_COUNT_FAILED="true"
                    fi
                elif ! ACTUAL_SAMPLES=$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" count-published \
                        --scene-dir "$SAVE_SCENE_DIR" --group-id "$GROUP_ID" \
                        --target-type "$TARGET_TYPE"); then
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP 计数发现布局冲突或目录错误！"
                    write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" 0 "$((cycle-1))" "layout_conflict"
                    FAILED_GROUPS=$((FAILED_GROUPS + 1))
                    GROUP_COUNT_FAILED="true"
                fi
                GROUP_REASON=""
                if [ -f "$TEMP_DIR/group_failure_reason" ]; then
                    GROUP_REASON="$(cat "$TEMP_DIR/group_failure_reason" 2>/dev/null || true)"
                fi
                if [ "$GROUP_COUNT_FAILED" = "false" ] && [ "$ACTUAL_SAMPLES" = "$EXPECTED_SAMPLES" ]; then
                    write_group_result "$GROUP_ID" complete "$EXPECTED_SAMPLES" "$ACTUAL_SAMPLES" "$cycle" ""
                    find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                    SUCCESSFUL_GROUPS=$((SUCCESSFUL_GROUPS + 1))
                elif [ "$GROUP_COUNT_FAILED" = "false" ] && [ "$ACTUAL_SAMPLES" -gt 0 ]; then
                    echo -e "[$(date)] 任务组 $CURRENT_GROUP 部分完成: $ACTUAL_SAMPLES/$EXPECTED_SAMPLES ($GROUP_REASON)，保留已成功样本"
                    write_group_result "$GROUP_ID" partial "$EXPECTED_SAMPLES" "$ACTUAL_SAMPLES" "$cycle" "${GROUP_REASON:-partial_samples}"
                    find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                    PARTIAL_GROUPS=$((PARTIAL_GROUPS + 1))
                elif [ "$GROUP_COUNT_FAILED" = "false" ]; then
                    write_group_result "$GROUP_ID" failed "$EXPECTED_SAMPLES" "$ACTUAL_SAMPLES" "$cycle" "${GROUP_REASON:-incomplete_samples}"
                    find "$TEMP_SAVE_DATA_DIR" -mindepth 1 -maxdepth 1 ! -name "scene_plans" -exec rm -rf {} +
                    FAILED_GROUPS=$((FAILED_GROUPS + 1))
                fi
                rm -f "$TEMP_DIR/group_failure_reason"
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


# 处理各类采集情况
if [ "$PLANNER_CRASH" = "true" ]; then
    echo -e "[$(date)] 轨迹规划器节点崩溃，放弃当前场景！"
    trap '' SIGINT
    write_scene_state failed 3
    exit 3

elif [ "$INTERRUPT_FLAG" = "true" ]; then
    echo -e "[$(date)] 程序被用户中断！"
    trap '' SIGINT
    write_scene_state interrupted 99
    exit 99

elif [ $FAILED_GROUPS -gt 0 ] || [ $PARTIAL_GROUPS -gt 0 ]; then
    if [ $SUCCESSFUL_GROUPS -eq 0 ] && [ $PARTIAL_GROUPS -eq 0 ]; then
        echo -e "[$(date)] 当前场景 $SCENE_NAME 所有任务组均失败（超时或渲染器退出）！"
        write_scene_state failed 2
        exit 2
    fi

    echo -e "\n[$(date)] 采集完成，$SUCCESSFUL_GROUPS 个成功，$PARTIAL_GROUPS 个部分，$FAILED_GROUPS 个失败（超时或渲染器退出）！"
    trap '' SIGINT
    write_scene_state partial 1
    exit 1

else
    echo -e "[$(date)] 所有任务组处理完成！"
    if [ -n "$RESUME_GROUP_ID" ]; then
        if ! RESUME_PUBLISHED=$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" count-published \
                --scene-dir "$SAVE_SCENE_DIR" --group-id "$RESUME_GROUP_ID" \
                --target-type "$TARGET_TYPE"); then
            echo -e "[$(date)] 续采计数发现布局冲突，保持 partial"
            write_scene_state partial 1
            exit 1
        fi
        if [ "$RESUME_PUBLISHED" -lt "$RESUME_TOTAL_TARGETS" ]; then
            echo -e "[$(date)] 续采后仍有缺失: $RESUME_PUBLISHED/$RESUME_TOTAL_TARGETS"
            write_scene_state partial 1
            exit 1
        fi
        CHECK_TARGETS_NUM="$RESUME_TOTAL_TARGETS"
    else
        CHECK_TARGETS_NUM="$TARGETS_NUM"
    fi
    if [ -n "$TARGET_STATE_FILE" ]; then
        if ! python3 "$TOOLS_ROOT/data_collection/scene_state.py" scene-complete \
            --scene-dir "$SAVE_SCENE_DIR" --target-type "$TARGET_TYPE" \
            --targets-num "$CHECK_TARGETS_NUM" \
            --target-groups-num "$SCENE_TARGET_GROUPS_NUM"; then
            echo -e "[$(date)] 场景仍有缺组或未达配额，保持 partial"
            write_scene_state partial 1
            exit 1
        fi
    fi
    write_scene_state finished 0
    exit 0
fi

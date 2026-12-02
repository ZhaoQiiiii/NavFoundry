#!/bin/bash
# 容器内入口：一次场景尝试。
# 计划阶段生成候选计划并等待调度器写 go；采集阶段按冻结计划逐组采集。
set -uo pipefail

PROJECT_ROOT=/workspace/ZeroFoundry
ATTEMPT_DIR=/workspace/attempt
ENV_FILE="$ATTEMPT_DIR/attempt.env"

[ -f "$ENV_FILE" ] || { echo "错误: attempt.env 不存在: $ENV_FILE" >&2; exit 20; }
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

export LIDAR_RENDER_ENABLED="${ZF_LIDAR_RENDER_ENABLED:-True}"
SCENE_DIR="${ZF_SCENE_DIR:?}"
ATTEMPT_ID="${ZF_ATTEMPT_ID:?}"
SCENE_KEY="${ZF_SCENE_KEY:?}"
PLAN_CANDIDATE="$ATTEMPT_DIR/plan_candidate"
PLAN_FROZEN="$ATTEMPT_DIR/plan_frozen"

mkdir -p "$ATTEMPT_DIR/work"

write_result() {
    local status="$1" code="$2" reason="${3:-}"
    printf '{"schema":"zero-foundry/attempt-result-v1","attempt_id":"%s","scene_key":"%s","status":"%s","exit_code":%d,"reason":"%s","finished_at":"%s"}\n' \
        "$ATTEMPT_ID" "$SCENE_KEY" "$status" "$code" "$reason" "$(date -Iseconds)" \
        > "$ATTEMPT_DIR/attempt_result.json"
}

fail() {
    write_result failed "$1" "$2"
    echo "[attempt] FAILED: $2" >&2
    exit "$1"
}

for rel in labels.json output/3dgs.ply output/3dgs.pcd output/3dgs.occ output/3dgs_inflated.occ; do
    [ -f "$SCENE_DIR/$rel" ] || fail 20 "missing scene input: $rel"
done

set +u
# shellcheck source=/dev/null
source /opt/ros/noetic/setup.bash
# shellcheck source=/dev/null
source /opt/zero-foundry/bin/activate
set -u

if [ "${ZF_COLLECT_ONLY:-0}" = "1" ]; then
    [ -f "$PLAN_FROZEN/plan.json" ] || fail 20 "missing frozen plan"
else
    rm -rf "$PLAN_CANDIDATE"
    ZF_TEMP_DIR="$ATTEMPT_DIR/work/plan" ZF_PLAN_ONLY=1 \
        bash "$PROJECT_ROOT/scripts/utils/collect_scene.sh" \
        "$PROJECT_ROOT/runtime" "$SCENE_DIR" "$ATTEMPT_DIR" \
        "$ZF_TARGET_TYPE" "$ZF_YAW_MODE" "$ZF_TASK_GROUPS_NUM" \
        "$ZF_EXECUTIONS_NUM" "${ZF_TARGETS_NUM:-0}" "${ZF_START_ID:-1}"
    rc=$?
    [ "$rc" -eq 0 ] || fail "$rc" "plan generation failed"

    mkdir -p "$PLAN_CANDIDATE"
    cp -a "$ATTEMPT_DIR/work/plan/collect_data/scene_plans/." "$PLAN_CANDIDATE/"
    cp "$ATTEMPT_DIR/work/plan/plan.json" "$PLAN_CANDIDATE/plan.json"
    touch "$ATTEMPT_DIR/plan_ready"
    echo "[attempt] 候选计划已生成，等待调度器冻结"

    deadline=$((SECONDS + ${ZF_PLAN_WAIT_TIMEOUT:-600}))
    while [ ! -f "$ATTEMPT_DIR/go" ]; do
        [ "$SECONDS" -ge "$deadline" ] && fail 21 "timed out waiting for plan freeze"
        sleep 1
    done
    [ -f "$PLAN_FROZEN/plan.json" ] || fail 22 "plan_frozen missing after go"
    python3 "$PROJECT_ROOT/runtime/tools/batch_collection/scene_plan.py" validate \
        --plan-file "$PLAN_FROZEN/plan.json" --tasks-dir "$PLAN_FROZEN" \
        || fail 22 "frozen plan validation failed"
fi

mkdir -p "$ATTEMPT_DIR/groups" "$ATTEMPT_DIR/group_results"
ZF_TEMP_DIR="$ATTEMPT_DIR/work/collect" \
ZF_PLAN_DIR="$PLAN_FROZEN" \
ZF_OUTPUT_ROOT="$ATTEMPT_DIR/groups" \
ZF_GROUP_RESULT_DIR="$ATTEMPT_DIR/group_results" \
ZF_GROUP_IDS="${ZF_GROUP_IDS:-}" \
ZF_SCENE_KEY="$SCENE_KEY" \
ZF_ATTEMPT_ID="$ATTEMPT_ID" \
    bash "$PROJECT_ROOT/scripts/utils/collect_scene.sh" \
    "$PROJECT_ROOT/runtime" "$SCENE_DIR" "$ATTEMPT_DIR" \
    "$ZF_TARGET_TYPE" "$ZF_YAW_MODE" "$ZF_TASK_GROUPS_NUM" \
    "$ZF_EXECUTIONS_NUM" "${ZF_TARGETS_NUM:-0}" "${ZF_START_ID:-1}"
rc=$?

if [ "$rc" -eq 0 ]; then
    write_result complete 0 ""
else
    write_result failed "$rc" "collection exited $rc"
fi

tmux kill-server 2>/dev/null || true
exit "$rc"

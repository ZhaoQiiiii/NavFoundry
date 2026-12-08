#!/bin/bash
# 容器内入口：一次场景尝试。
# 计划阶段生成候选计划并等待调度器写 go；采集阶段按冻结计划逐组采集。
set -uo pipefail

REPO_ROOT=/workspace/ZeroFoundry
COLLECTION_ROOT="$REPO_ROOT/pipelines/scene2data"
COLLECTION_VENV=/opt/zero-foundry
ATTEMPT_DIR=/workspace/attempt
ENV_FILE="$ATTEMPT_DIR/attempt.env"

[ -f "$ENV_FILE" ] || { echo "错误: attempt.env 不存在: $ENV_FILE" >&2; exit 20; }
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

export LIDAR_RENDER_ENABLED="${LIDAR_RENDER_ENABLED:-True}"
export VISUALIZATION_MODE="${VISUALIZATION_MODE:-off}"
export RECORD_COLOR="${RECORD_COLOR:-True}"
export RECORD_DEPTH="${RECORD_DEPTH:-True}"
export V_CMD_MPS="${V_CMD_MPS:-}"
SCENE_DIR="${SCENE_DIR:?}"
ATTEMPT_ID="${ATTEMPT_ID:?}"
SCENE_KEY="${SCENE_KEY:?}"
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

for rel in output/3dgs.ply output/mesh_surface.pcd output/3dgs.collision.glb; do
    [ -s "$SCENE_DIR/$rel" ] || fail 20 "missing scene input: $rel"
done

set +u
# shellcheck source=/dev/null
source /opt/ros/noetic/setup.bash
# shellcheck source=/dev/null
source "$COLLECTION_VENV/bin/activate"
set -u

if [ "${COLLECT_ONLY:-0}" = "1" ]; then
    [ -f "$PLAN_FROZEN/plan.json" ] || fail 20 "missing frozen plan"
else
    rm -rf "$PLAN_CANDIDATE"
    TEMP_DIR="$ATTEMPT_DIR/work/plan" PLAN_ONLY=1 \
        bash "$COLLECTION_ROOT/runtime/scene.sh" \
        "$COLLECTION_ROOT" "$SCENE_DIR" "$ATTEMPT_DIR" \
        "$TARGET_TYPE" "$YAW_MODE" "$TASK_GROUPS_NUM" \
        "${TARGETS_NUM:-0}" "${START_ID:-1}"
    rc=$?
    [ "$rc" -eq 0 ] || fail "$rc" "plan generation failed"

    mkdir -p "$PLAN_CANDIDATE"
    cp -a "$ATTEMPT_DIR/work/plan/collect_data/scene_plans/." "$PLAN_CANDIDATE/"
    cp "$ATTEMPT_DIR/work/plan/plan.json" "$PLAN_CANDIDATE/plan.json"
    touch "$ATTEMPT_DIR/plan_ready"
    echo "[attempt] 候选计划已生成，等待调度器冻结"

    deadline=$((SECONDS + ${PLAN_WAIT_TIMEOUT:-600}))
    while [ ! -f "$ATTEMPT_DIR/go" ]; do
        [ "$SECONDS" -ge "$deadline" ] && fail 21 "timed out waiting for plan freeze"
        sleep 1
    done
    [ -f "$PLAN_FROZEN/plan.json" ] || fail 22 "plan_frozen missing after go"
    python3 "$COLLECTION_ROOT/tools/batch_collection/scene_plan.py" validate \
        --plan-file "$PLAN_FROZEN/plan.json" --tasks-dir "$PLAN_FROZEN" \
        || fail 22 "frozen plan validation failed"
fi

mkdir -p "$ATTEMPT_DIR/groups" "$ATTEMPT_DIR/group_results"
TEMP_DIR="$ATTEMPT_DIR/work/collect" \
PLAN_DIR="$PLAN_FROZEN" \
OUTPUT_ROOT="$ATTEMPT_DIR/groups" \
GROUP_RESULT_DIR="$ATTEMPT_DIR/group_results" \
GROUP_IDS="${GROUP_IDS:-}" \
SCENE_KEY="$SCENE_KEY" \
ATTEMPT_ID="$ATTEMPT_ID" \
    bash "$COLLECTION_ROOT/runtime/scene.sh" \
    "$COLLECTION_ROOT" "$SCENE_DIR" "$ATTEMPT_DIR" \
    "$TARGET_TYPE" "$YAW_MODE" "$TASK_GROUPS_NUM" \
    "${TARGETS_NUM:-0}" "${START_ID:-1}"
rc=$?

if [ "$rc" -eq 0 ]; then
    write_result complete 0 ""
else
    write_result failed "$rc" "collection exited $rc"
fi

tmux kill-server 2>/dev/null || true
exit "$rc"

#!/bin/bash
# 宿主侧：启动一次场景尝试容器，处理计划冻结握手，等待结束并落盘状态。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

case "$COLLECTION_CONFIG" in
    "$COLLECTION_ROOT"/configs/*) ;;
    *)
        echo "run_attempt.sh: COLLECTION_CONFIG 必须位于 $COLLECTION_ROOT/configs" >&2
        exit 2
        ;;
esac
case "$COLLECTION_CONFIG" in
    "$REPO_ROOT"/*) ;;
    *)
        echo "run_attempt.sh: COLLECTION_CONFIG 必须位于 $REPO_ROOT 下" >&2
        exit 2
        ;;
esac

usage() {
    cat >&2 <<'EOF'
用法: run_attempt.sh --batch-dir DIR --batch-id ID --attempt-id ID --scene-key KEY
                     --scene-dir DIR [选项]

必填:
  --batch-dir DIR       批次根目录
  --batch-id ID         批次 ID
  --attempt-id ID       尝试 ID
  --scene-key KEY       场景键
  --scene-dir DIR       已预处理场景目录

选项:
  --attempt-dir DIR     尝试工作目录（默认 <batch-dir>/attempts/<scene-key>/<attempt-id>）
  --target-type TYPE    目标类型（默认 config.sh）
  --yaw-mode MODE       YAW 模式（默认按目标类型推导）
  --groups N            任务组数（默认 config.sh）
  --executions N        执行次数（默认 config.sh）
  --targets N           每组目标点数（默认 config.sh）
  --datasets-dir DIR    容器挂载的数据集目录（默认 config 的 DATASETS_DIR）
  --lidar-enabled B     LiDAR 渲染开关（默认 config.sh）
  --start-id N          目标组起始编号（默认 1）
  --group-ids LIST      只采集这些逻辑组（逗号分隔；默认全部）
  --collect-only        使用 --plan-dir 的冻结计划直接采集
  --plan-dir DIR        冻结计划目录（--collect-only 时必填）
  --nav-eval            在 attempt 输出中启用导航实验记录
  --gpu UUID|all        GPU 设备（默认取第一张 GPU 的 UUID）
  --image IMAGE         镜像（默认 config 的 container.image）
  --timeout SEC         容器超时（默认 3600）
  --plan-callback CMD   计划就绪后的冻结回调；为空时自动冻结到 plan_frozen 与批次 plans/
  --container NAME      容器名（默认 zf-batch-<batch-id>-<attempt-id>）
  -h|--help             显示帮助
EOF
}

die() { echo "run_attempt.sh: $*" >&2; exit 2; }

BATCH_DIR=""; BATCH_ID=""; ATTEMPT_ID=""; SCENE_KEY=""; SCENE_DIR=""; ATTEMPT_DIR=""
TARGET_TYPE="$TARGET_TYPE"; YAW_MODE=""
TASK_GROUPS="$TASK_GROUPS_NUM"; EXECUTIONS="$EXECUTIONS_NUM"; TARGETS_NUM="${TARGETS_NUM:-}"
LIDAR_ENABLED="$LIDAR_RENDER_ENABLED"; START_ID=1
GROUP_IDS=""; COLLECT_ONLY=0; PLAN_SRC=""; GPU=""; IMAGE="$CONTAINER_IMAGE"
NAV_EVAL=0
TIMEOUT=3600; PLAN_CALLBACK=""; CONTAINER=""; DATASETS_OVERRIDE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --batch-dir) BATCH_DIR="${2:?missing value for $1}"; shift 2 ;;
        --batch-id) BATCH_ID="${2:?missing value for $1}"; shift 2 ;;
        --attempt-id) ATTEMPT_ID="${2:?missing value for $1}"; shift 2 ;;
        --scene-key) SCENE_KEY="${2:?missing value for $1}"; shift 2 ;;
        --scene-dir) SCENE_DIR="${2:?missing value for $1}"; shift 2 ;;
        --attempt-dir) ATTEMPT_DIR="${2:?missing value for $1}"; shift 2 ;;
        --target-type) TARGET_TYPE="${2:?missing value for $1}"; shift 2 ;;
        --yaw-mode) YAW_MODE="${2:?missing value for $1}"; shift 2 ;;
        --groups) TASK_GROUPS="${2:?missing value for $1}"; shift 2 ;;
        --executions) EXECUTIONS="${2:?missing value for $1}"; shift 2 ;;
        --targets) TARGETS_NUM="${2:?missing value for $1}"; shift 2 ;;
        --datasets-dir) DATASETS_OVERRIDE="${2:?missing value for $1}"; shift 2 ;;
        --lidar-enabled) LIDAR_ENABLED="${2:?missing value for $1}"; shift 2 ;;
        --start-id) START_ID="${2:?missing value for $1}"; shift 2 ;;
        --group-ids) GROUP_IDS="${2:?missing value for $1}"; shift 2 ;;
        --collect-only) COLLECT_ONLY=1; shift ;;
        --nav-eval) NAV_EVAL=1; shift ;;
        --plan-dir) PLAN_SRC="${2:?missing value for $1}"; shift 2 ;;
        --gpu) GPU="${2:?missing value for $1}"; shift 2 ;;
        --image) IMAGE="${2:?missing value for $1}"; shift 2 ;;
        --timeout) TIMEOUT="${2:?missing value for $1}"; shift 2 ;;
        --plan-callback) PLAN_CALLBACK="${2:?missing value for $1}"; shift 2 ;;
        --container) CONTAINER="${2:?missing value for $1}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

[ -n "$BATCH_DIR" ] && [ -d "$BATCH_DIR" ] || die "--batch-dir must be an existing directory"
[ -n "$BATCH_ID" ] || die "--batch-id is required"
[ -n "$ATTEMPT_ID" ] || die "--attempt-id is required"
[ -n "$SCENE_KEY" ] || die "--scene-key is required"
[ -n "$SCENE_DIR" ] && [ -d "$SCENE_DIR" ] || die "--scene-dir must be an existing directory"
[ -n "$TASK_GROUPS" ] && [ "$TASK_GROUPS" -ge 0 ] 2>/dev/null || die "--groups must be a non-negative integer"
[ -n "$EXECUTIONS" ] && [ "$EXECUTIONS" -ge 0 ] 2>/dev/null || die "--executions must be a non-negative integer"

if [ -z "$YAW_MODE" ]; then
    YAW_MODE="LOOK_TARGET"
fi

BATCH_DIR="$(realpath "$BATCH_DIR")"
SCENE_DIR="$(realpath "$SCENE_DIR")"
ATTEMPT_DIR="${ATTEMPT_DIR:-$BATCH_DIR/attempts/$SCENE_KEY/$ATTEMPT_ID}"
PLANS_DIR="$BATCH_DIR/plans"
mkdir -p "$ATTEMPT_DIR/home" "$PLANS_DIR"
ATTEMPT_DIR="$(realpath "$ATTEMPT_DIR")"
PLANS_DIR="$(realpath "$PLANS_DIR")"

if [ "$COLLECT_ONLY" -eq 1 ]; then
    [ -n "$PLAN_SRC" ] && [ -f "$PLAN_SRC/plan.json" ] || die "--collect-only requires --plan-dir with plan.json"
    rm -rf "$ATTEMPT_DIR/plan_frozen"
    cp -a "$PLAN_SRC" "$ATTEMPT_DIR/plan_frozen"
fi

if [ -z "$GPU" ]; then
    GPU="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -n 1)"
    [ -n "$GPU" ] || GPU="all"
fi

CONTAINER="${CONTAINER:-zf-batch-${BATCH_ID}-${SCENE_KEY}-${ATTEMPT_ID}}"
CONTAINER="${CONTAINER//[^A-Za-z0-9_.-]/-}"
# 任何提前退出都回收本次容器，避免遗留；sidecar 共享 netns，必须先停 supervisor。
RENDERER_SUPERVISOR_PID=""
stop_renderer_supervisor() {
    if [ -n "$RENDERER_SUPERVISOR_PID" ]; then
        kill "$RENDERER_SUPERVISOR_PID" 2>/dev/null || true
        wait "$RENDERER_SUPERVISOR_PID" 2>/dev/null || true
        RENDERER_SUPERVISOR_PID=""
    fi
}
cleanup_attempt() {
    stop_renderer_supervisor
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup_attempt EXIT

cat > "$ATTEMPT_DIR/attempt.env" <<EOF
ZW_ATTEMPT_DIR=$(printf '%q' "$ATTEMPT_DIR")
ZW_BATCH_ID=$(printf '%q' "$BATCH_ID")
ZW_ATTEMPT_ID=$(printf '%q' "$ATTEMPT_ID")
ZW_SCENE_KEY=$(printf '%q' "$SCENE_KEY")
ZW_SCENE_DIR=$(printf '%q' "$SCENE_DIR")
ZW_TARGET_TYPE=$(printf '%q' "$TARGET_TYPE")
ZW_YAW_MODE=$(printf '%q' "$YAW_MODE")
ZW_TASK_GROUPS_NUM=$TASK_GROUPS
ZW_EXECUTIONS_NUM=$EXECUTIONS
ZW_TARGETS_NUM=${TARGETS_NUM:-0}
ZW_LIDAR_RENDER_ENABLED=$(printf '%q' "$LIDAR_ENABLED")
ZW_START_ID=$START_ID
ZW_COLLECT_ONLY=$COLLECT_ONLY
ZW_GROUP_IDS=$(printf '%q' "$GROUP_IDS")
ZW_PLAN_WAIT_TIMEOUT=600
ZW_VISUALIZATION_MODE=off
EOF

printf 'COLLECTION_CONFIG=%q\n' \
    "/workspace/ZeroFoundry/${COLLECTION_CONFIG#"$REPO_ROOT"/}" \
    >> "$ATTEMPT_DIR/attempt.env"

if [ "$NAV_EVAL" -eq 1 ]; then
    mkdir -p "$ATTEMPT_DIR/navigation_eval"
    printf 'ZW_NAV_EVAL_DIR=%s\n' "/workspace/attempt/navigation_eval" >> "$ATTEMPT_DIR/attempt.env"
fi
if [ -n "${ZW_NAV_BAG:-}" ]; then
    printf 'ZW_NAV_BAG=%s\n' "$ZW_NAV_BAG" >> "$ATTEMPT_DIR/attempt.env"
fi

bash "$SCRIPTS_ROOT/host/container.sh" create-attempt \
    --container "$CONTAINER" --image "$IMAGE" \
    --attempt-dir "$ATTEMPT_DIR" --plans-dir "$PLANS_DIR" \
    --batch-id "$BATCH_ID" --attempt-id "$ATTEMPT_ID" --scene-key "$SCENE_KEY" \
    --gpu "$GPU" --datasets-dir "${DATASETS_OVERRIDE:-$DATASETS_DIR}" >/dev/null || die "failed to start attempt container"

bash "$SCRIPTS_ROOT/host/renderer_sidecar.sh" supervise \
    --container "$CONTAINER" \
    --control-dir "$ATTEMPT_DIR/work/collect/renderer_control" \
    --status-dir "$ATTEMPT_DIR/work/collect/renderer_status" \
    --datasets-dir "${DATASETS_OVERRIDE:-$DATASETS_DIR}" \
    --renderer-image "$CONTAINER_RENDERER_IMAGE" \
    --gpu "$GPU" \
    --mount-map "/workspace/ZeroFoundry=$REPO_ROOT" \
    --mount-map "/workspace/attempt=$ATTEMPT_DIR" &
RENDERER_SUPERVISOR_PID=$!

container_running() {
    [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]
}

freeze_plan() {
    local src="$ATTEMPT_DIR/plan_candidate"
    local dst="$ATTEMPT_DIR/plan_frozen"
    [ -f "$src/plan.json" ] || return 22
    if [ -n "$PLAN_CALLBACK" ]; then
        ATTEMPT_DIR="$ATTEMPT_DIR" PLAN_CANDIDATE="$src" PLAN_FROZEN="$dst" \
        BATCH_DIR="$BATCH_DIR" PLANS_DIR="$PLANS_DIR" BATCH_ID="$BATCH_ID" \
        ATTEMPT_ID="$ATTEMPT_ID" SCENE_KEY="$SCENE_KEY" \
            bash -c "$PLAN_CALLBACK" || return 22
    else
        rm -rf "$dst" "$dst.tmp"
        cp -a "$src" "$dst.tmp" || return 22
        python3 "$COLLECTION_ROOT/tools/batch_collection/scene_plan.py" validate \
            --plan-file "$dst.tmp/plan.json" --tasks-dir "$dst.tmp" || return 22
        mv "$dst.tmp" "$dst" || return 22
        local persisted="$PLANS_DIR/$SCENE_KEY"
        rm -rf "$persisted.tmp"
        cp -a "$dst" "$persisted.tmp" || return 22
        rm -rf "$persisted"
        mv "$persisted.tmp" "$persisted" || return 22
    fi
    [ -f "$dst/plan.json" ] || return 22
    touch "$ATTEMPT_DIR/go"
}

deadline=$((SECONDS + TIMEOUT))
plan_handled=0
timed_out=0
freeze_error=""

while container_running; do
    if [ "$COLLECT_ONLY" -eq 0 ] && [ "$plan_handled" -eq 0 ] && [ -f "$ATTEMPT_DIR/plan_ready" ]; then
        if freeze_plan; then
            plan_handled=1
        else
            freeze_error="plan freeze failed"
            docker stop -t 20 "$CONTAINER" >/dev/null 2>&1 || true
            break
        fi
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
        timed_out=1
        docker stop -t 20 "$CONTAINER" >/dev/null 2>&1 || true
        break
    fi
    sleep 1
done

exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER" 2>/dev/null || echo 1)"
docker logs "$CONTAINER" > "$ATTEMPT_DIR/container.log" 2>&1 || true
stop_renderer_supervisor
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

json_bool() { if [ "$1" -eq 1 ]; then echo true; else echo false; fi; }
plan_ready_flag=0; [ -f "$ATTEMPT_DIR/plan_ready" ] && plan_ready_flag=1
plan_frozen_flag=0; [ -f "$ATTEMPT_DIR/plan_frozen/plan.json" ] && plan_frozen_flag=1

final_code="$exit_code"
reason=""
if [ "$timed_out" -eq 1 ]; then
    final_code=124
    reason="attempt timeout"
elif [ -n "$freeze_error" ]; then
    final_code=22
    reason="$freeze_error"
fi

printf '{"schema":"zero-foundry/attempt-status-v1","batch_id":"%s","attempt_id":"%s","scene_key":"%s","exit_code":%d,"timed_out":%s,"plan_ready":%s,"plan_frozen":%s,"reason":"%s","finished_at":"%s"}\n' \
    "$BATCH_ID" "$ATTEMPT_ID" "$SCENE_KEY" "$final_code" \
    "$(json_bool "$timed_out")" "$(json_bool "$plan_ready_flag")" "$(json_bool "$plan_frozen_flag")" \
    "$reason" "$(date -Iseconds)" > "$ATTEMPT_DIR/attempt_status.json"

exit "$final_code"

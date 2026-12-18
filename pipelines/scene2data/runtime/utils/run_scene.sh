#!/bin/bash
# 宿主侧：启动一次场景采集容器，处理计划冻结握手，等待结束并落盘状态。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

case "$COLLECTION_CONFIG" in
    "$COLLECTION_ROOT"/configs/*) ;;
    *)
        echo "run_scene.sh: COLLECTION_CONFIG 必须位于 $COLLECTION_ROOT/configs" >&2
        exit 2
        ;;
esac
case "$COLLECTION_CONFIG" in
    "$REPO_ROOT"/*) ;;
    *)
        echo "run_scene.sh: COLLECTION_CONFIG 必须位于 $REPO_ROOT 下" >&2
        exit 2
        ;;
esac

usage() {
    cat >&2 <<'EOF'
用法: run_scene.sh --batch-dir DIR --batch-id ID --scene-key KEY
                   --scene-dir DIR [选项]

必填:
  --batch-dir DIR       批次根目录
  --batch-id ID         批次 ID
  --scene-key KEY       场景键
  --scene-dir DIR       场景目录（缺少预处理产物时自动在宿主机补齐）

选项:
  --work-dir DIR        场景工作目录（默认 <batch-dir>/scenes/<scene-key>）
  --target-type TYPE    目标类型（默认配置）
  --yaw-mode MODE       YAW 模式（默认按目标类型推导）
  --groups N            任务组数（默认配置）
  --targets N           每组目标点数（默认配置）
  --datasets-dir DIR    容器挂载的数据集目录（默认 config 的 DATASETS_DIR）
  --lidar-enabled B     LiDAR 渲染开关（默认配置）
  --start-id N          目标组起始编号（默认 1）
  --group-ids LIST      只采集这些逻辑组（逗号分隔；默认全部）
  --collect-only        使用 --plan-dir 的冻结计划直接采集
  --plan-dir DIR        冻结计划目录（--collect-only 时必填）
  --nav-eval            在场景输出中启用导航实验记录
  --repeat-id ID        导航实验 repeat 标识（可选）
  --gpu UUID|all        GPU 设备（默认取第一张 GPU 的 UUID）
  --image IMAGE         镜像（默认 config 的 container.image）
  --timeout SEC         容器超时（默认 3600）
  --plan-callback CMD   计划就绪后的冻结回调；为空时自动冻结到 plan_frozen 与批次 plans/
  --container NAME      容器名（默认 zf-<batch-id>-dataset_<dataset>-scene_<scene>）
  -h|--help             显示帮助
EOF
}

die() { echo "run_scene.sh: $*" >&2; exit 2; }

BATCH_DIR=""; BATCH_ID=""; SCENE_KEY=""; SCENE_DIR=""; SCENE_WORK_DIR=""
TARGET_TYPE="$TARGET_TYPE"; YAW_MODE=""
TASK_GROUPS="$TASK_GROUPS_NUM"; TARGETS_NUM="${TARGETS_NUM:-}"
LIDAR_ENABLED="$LIDAR_RENDER_ENABLED"; START_ID=1
GROUP_IDS=""; COLLECT_ONLY=0; PLAN_SRC=""; GPU=""; IMAGE="$CONTAINER_IMAGE"
NAV_EVAL=0; REPEAT_ID=""
TIMEOUT=3600; PLAN_CALLBACK=""; CONTAINER=""; DATASETS_OVERRIDE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --batch-dir) BATCH_DIR="${2:?missing value for $1}"; shift 2 ;;
        --batch-id) BATCH_ID="${2:?missing value for $1}"; shift 2 ;;
        --scene-key) SCENE_KEY="${2:?missing value for $1}"; shift 2 ;;
        --scene-dir) SCENE_DIR="${2:?missing value for $1}"; shift 2 ;;
        --work-dir) SCENE_WORK_DIR="${2:?missing value for $1}"; shift 2 ;;
        --target-type) TARGET_TYPE="${2:?missing value for $1}"; shift 2 ;;
        --yaw-mode) YAW_MODE="${2:?missing value for $1}"; shift 2 ;;
        --groups) TASK_GROUPS="${2:?missing value for $1}"; shift 2 ;;
        --targets) TARGETS_NUM="${2:?missing value for $1}"; shift 2 ;;
        --datasets-dir) DATASETS_OVERRIDE="${2:?missing value for $1}"; shift 2 ;;
        --lidar-enabled) LIDAR_ENABLED="${2:?missing value for $1}"; shift 2 ;;
        --start-id) START_ID="${2:?missing value for $1}"; shift 2 ;;
        --group-ids) GROUP_IDS="${2:?missing value for $1}"; shift 2 ;;
        --collect-only) COLLECT_ONLY=1; shift ;;
        --nav-eval) NAV_EVAL=1; shift ;;
        --repeat-id) REPEAT_ID="${2:?missing value for $1}"; shift 2 ;;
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
[ -n "$SCENE_KEY" ] || die "--scene-key is required"
[ -n "$SCENE_DIR" ] && [ -d "$SCENE_DIR" ] || die "--scene-dir must be an existing directory"
[ -n "$TASK_GROUPS" ] && [ "$TASK_GROUPS" -ge 0 ] 2>/dev/null || die "--groups must be a non-negative integer"

if [ -z "$YAW_MODE" ]; then
    YAW_MODE="LOOK_TARGET"
fi

BATCH_DIR="$(realpath "$BATCH_DIR")"
SCENE_DIR="$(realpath "$SCENE_DIR")"
SCENE_NAME="$(basename "$SCENE_DIR")"
SCENE_DATASET_NAME="$(basename "$(dirname "$SCENE_DIR")")"
# 采集容器没有 Docker socket，缺少场景产物时必须在宿主机预处理。
# shellcheck source=scene_assets.sh
source "$RUNTIME_ROOT/utils/scene_assets.sh"
if ! ensure_scene_preprocessed \
    "$SCENE_DIR" "$SCENE_NAME" "$RUNTIME_ROOT/utils/preprocess.sh"; then
    echo "run_scene.sh: 场景预处理失败，不创建采集容器" >&2
    exit 20
fi
SCENE_WORK_DIR="${SCENE_WORK_DIR:-$BATCH_DIR/scenes/$SCENE_KEY}"
PLANS_DIR="$BATCH_DIR/plans"
mkdir -p "$SCENE_WORK_DIR/home" "$PLANS_DIR"
SCENE_WORK_DIR="$(realpath "$SCENE_WORK_DIR")"
PLANS_DIR="$(realpath "$PLANS_DIR")"

if [ "$COLLECT_ONLY" -eq 1 ]; then
    [ -n "$PLAN_SRC" ] && [ -f "$PLAN_SRC/plan.json" ] || die "--collect-only requires --plan-dir with plan.json"
    rm -rf "$SCENE_WORK_DIR/plan_frozen"
    cp -a "$PLAN_SRC" "$SCENE_WORK_DIR/plan_frozen"
fi

if [ -z "$GPU" ]; then
    GPU="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -n 1)"
    [ -n "$GPU" ] || GPU="all"
fi

CONTAINER="${CONTAINER:-zf-${BATCH_ID}-dataset_${SCENE_DATASET_NAME}-scene_${SCENE_NAME}}"
CONTAINER="${CONTAINER//[^A-Za-z0-9_.-]/-}"
CONTAINER_OWNED=0
# 只回收本进程真正创建的容器，避免创建失败时误删同名容器。
cleanup_scene() {
    if [ "$CONTAINER_OWNED" -eq 1 ]; then
        docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    fi
}
trap cleanup_scene EXIT

cat > "$SCENE_WORK_DIR/scene.env" <<EOF
SCENE_WORK_DIR=/workspace/scene
BATCH_ID=$(printf '%q' "$BATCH_ID")
SCENE_KEY=$(printf '%q' "$SCENE_KEY")
SCENE_DIR=$(printf '%q' "$SCENE_DIR")
TARGET_TYPE=$(printf '%q' "$TARGET_TYPE")
YAW_MODE=$(printf '%q' "$YAW_MODE")
TASK_GROUPS_NUM=$TASK_GROUPS
TARGETS_NUM=${TARGETS_NUM:-0}
LIDAR_RENDER_ENABLED=$(printf '%q' "$LIDAR_ENABLED")
RECORD_COLOR=$(printf '%q' "$RECORD_COLOR")
RECORD_DEPTH=$(printf '%q' "$RECORD_DEPTH")
DEPTH_WIDTH=$DEPTH_WIDTH
DEPTH_HEIGHT=$DEPTH_HEIGHT
V_CMD_MPS=$(printf '%q' "$V_CMD_MPS")
CAPTURE_FPS=$CAPTURE_FPS
START_ID=$START_ID
COLLECT_ONLY=$COLLECT_ONLY
REPEAT_ID=$(printf '%q' "$REPEAT_ID")
SUPER_DIAGNOSTIC_LOG=$(printf '%q' "${SUPER_DIAGNOSTIC_LOG:-0}")
SUPER_DIAGNOSTIC_SKIP_SIMPLIFY_SFC=$(printf '%q' "${SUPER_DIAGNOSTIC_SKIP_SIMPLIFY_SFC:-0}")
SUPER_DIAGNOSTIC_RESTORE_SFC_ON_OUTSIDE=$(printf '%q' "${SUPER_DIAGNOSTIC_RESTORE_SFC_ON_OUTSIDE:-0}")
SUPER_PLANNING_HORIZON=$(printf '%q' "${SUPER_PLANNING_HORIZON:-}")
GROUP_IDS=$(printf '%q' "$GROUP_IDS")
PLAN_WAIT_TIMEOUT=600
VISUALIZATION_MODE=off
RENDERER_SERVICE_URL=$(printf '%q' "$RENDERER_SERVICE_URL")
RENDERER_SERVICE_CONTAINER=$(printf '%q' "$RENDERER_SERVICE_CONTAINER")
RENDERER_NETWORK=$(printf '%q' "$RENDERER_NETWORK")
EOF

printf 'COLLECTION_CONFIG=%q\n' \
    "/workspace/ZeroFoundry/${COLLECTION_CONFIG#"$REPO_ROOT"/}" \
    >> "$SCENE_WORK_DIR/scene.env"

if [ "$NAV_EVAL" -eq 1 ]; then
    mkdir -p "$SCENE_WORK_DIR/navigation_eval"
    printf 'NAV_EVAL_DIR=%s\n' "/workspace/scene/navigation_eval" >> "$SCENE_WORK_DIR/scene.env"
fi
if [ -n "${NAV_BAG:-}" ]; then
    printf 'NAV_BAG=%s\n' "$NAV_BAG" >> "$SCENE_WORK_DIR/scene.env"
fi

if ! RENDERER_DATASETS_DIR="${DATASETS_OVERRIDE:-$DATASETS_DIR}" \
    bash "$RUNTIME_ROOT/utils/renderer_service.sh" ensure; then
    die "failed to start renderer service"
fi

bash "$RUNTIME_ROOT/utils/container.sh" create-scene \
    --container "$CONTAINER" --image "$IMAGE" \
    --work-dir "$SCENE_WORK_DIR" --plans-dir "$PLANS_DIR" \
    --batch-id "$BATCH_ID" --scene-key "$SCENE_KEY" \
    --gpu "$GPU" --datasets-dir "${DATASETS_OVERRIDE:-$DATASETS_DIR}" >/dev/null || die "failed to start scene container"
CONTAINER_OWNED=1

# 状态目录放在场景的 work/collect 之外，collect_scene 清空临时目录时不会删掉 bridge 状态。
RENDERER_DIR="$SCENE_WORK_DIR/work/renderer"
rm -rf "$RENDERER_DIR/status"

echo "[renderer] service: $RENDERER_SERVICE_URL"

container_running() {
    [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]
}

freeze_plan() {
    local src="$SCENE_WORK_DIR/plan_candidate"
    local dst="$SCENE_WORK_DIR/plan_frozen"
    [ -f "$src/plan.json" ] || return 22
    if [ -n "$PLAN_CALLBACK" ]; then
        SCENE_WORK_DIR="$SCENE_WORK_DIR" PLAN_CANDIDATE="$src" PLAN_FROZEN="$dst" \
        BATCH_DIR="$BATCH_DIR" PLANS_DIR="$PLANS_DIR" BATCH_ID="$BATCH_ID" \
        SCENE_KEY="$SCENE_KEY" \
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
    touch "$SCENE_WORK_DIR/go"
}

deadline=$((SECONDS + TIMEOUT))
plan_handled=0
timed_out=0
freeze_error=""

while container_running; do
    if [ "$COLLECT_ONLY" -eq 0 ] && [ "$plan_handled" -eq 0 ] && [ -f "$SCENE_WORK_DIR/plan_ready" ]; then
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
docker logs "$CONTAINER" > "$SCENE_WORK_DIR/container.log" 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
CONTAINER_OWNED=0

json_bool() { if [ "$1" -eq 1 ]; then echo true; else echo false; fi; }
plan_ready_flag=0; [ -f "$SCENE_WORK_DIR/plan_ready" ] && plan_ready_flag=1
plan_frozen_flag=0; [ -f "$SCENE_WORK_DIR/plan_frozen/plan.json" ] && plan_frozen_flag=1

final_code="$exit_code"
reason=""
if [ "$timed_out" -eq 1 ]; then
    final_code=124
    reason="scene timeout"
elif [ -n "$freeze_error" ]; then
    final_code=22
    reason="$freeze_error"
fi

printf '{"schema":"zero-foundry/scene-status-v1","batch_id":"%s","scene_key":"%s","exit_code":%d,"timed_out":%s,"plan_ready":%s,"plan_frozen":%s,"reason":"%s","finished_at":"%s"}\n' \
    "$BATCH_ID" "$SCENE_KEY" "$final_code" \
    "$(json_bool "$timed_out")" "$(json_bool "$plan_ready_flag")" "$(json_bool "$plan_frozen_flag")" \
    "$reason" "$(date -Iseconds)" > "$SCENE_WORK_DIR/scene_status.json"

exit "$final_code"

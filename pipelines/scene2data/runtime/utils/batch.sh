#!/bin/bash
# 批量采集入口：读取 YAML 配置，创建/恢复批次目录，交给宿主机调度器。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

if [ -f "$REPO_ROOT/.envs/caption.env" ]; then
    # shellcheck disable=SC1090
    source "$REPO_ROOT/.envs/caption.env"
fi

usage() {
    cat >&2 <<'EOF'
用法: batch.sh [选项]

  --batch-id ID        批次 ID（默认 YAML batch.batch_id，空则 batch_<YYYYMMDD_HHMM>；同名批次自动恢复）
  --concurrency N|auto 并发场景容器数（默认 YAML batch.concurrency；auto 首版固定为 1）
  --max-scenes N       最大场景数（默认 collection.max_scenes）
  --groups N           每场景任务组数（默认 task.groups）
  --targets N          离散任务每组目标点数（默认 task.targets）
  --target-scene NAME  只采集指定场景（默认配置；空字符串表示全部）
  --gpu UUID|all       固定 GPU（默认 YAML batch.gpu；空按场景轮转可用 GPU）
  --timeout SEC        单次场景容器超时（默认 YAML batch.timeout）
  --close-partial      运行结束后显式关闭批次（未完成场景标记为 cancelled；默认 YAML batch.close_partial）
  -h|--help            显示帮助
EOF
}

BATCH_ID="${BATCH_ID:-batch_$(date +%Y%m%d_%H%M)}"
CONCURRENCY="${BATCH_CONCURRENCY:-auto}"
MAX_SCENES="${MAX_SCENES_NUM}"
BATCH_GROUPS="${TASK_GROUPS_NUM}"
TARGETS="${TARGETS_NUM:-0}"
TARGET_SCENE="$TARGET_SCENE_NAME"
GPU="${BATCH_GPU:-}"
TIMEOUT="${BATCH_TIMEOUT:-3600}"
case "${BATCH_CLOSE_PARTIAL:-False}" in
    True|true|1) CLOSE_PARTIAL=1 ;;
    *) CLOSE_PARTIAL=0 ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        --batch-id) BATCH_ID="${2:?missing value for $1}"; shift 2 ;;
        --concurrency) CONCURRENCY="${2:?missing value for $1}"; shift 2 ;;
        --max-scenes) MAX_SCENES="${2:?missing value for $1}"; shift 2 ;;
        --groups) BATCH_GROUPS="${2:?missing value for $1}"; shift 2 ;;
        --targets) TARGETS="${2:?missing value for $1}"; shift 2 ;;
        --target-scene) TARGET_SCENE="$2"; shift 2 ;;
        --gpu) GPU="${2:?missing value for $1}"; shift 2 ;;
        --timeout) TIMEOUT="${2:?missing value for $1}"; shift 2 ;;
        --close-partial) CLOSE_PARTIAL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "错误: 未知参数 $1" >&2; usage; exit 2 ;;
    esac
done

[[ "$MAX_SCENES" =~ ^[0-9]+$ ]] || { echo "错误: MAX_SCENES 必须是非负整数: $MAX_SCENES" >&2; exit 2; }
[[ "$TARGETS" =~ ^[0-9]+$ ]] || { echo "错误: TARGETS 必须是非负整数: $TARGETS" >&2; exit 2; }
for v in BATCH_GROUPS TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "错误: $v 必须是正整数: ${!v}" >&2; exit 2; }
done
[[ "$BATCH_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "错误: --batch-id 只能包含字母、数字、点、下划线、横线: $BATCH_ID" >&2; exit 2; }

case "$CONCURRENCY" in
    auto|"") CONCURRENCY="auto" ;;
    *) [[ "$CONCURRENCY" =~ ^[0-9]+$ ]] && [ "$CONCURRENCY" -ge 1 ] \
        || { echo "错误: --concurrency 必须是 auto 或正整数" >&2; exit 2; } ;;
esac

YAW_MODE="LOOK_TARGET"

BATCH_DIR="${BATCH_DIR:-$COLLECTION_ROOT/data/collection_batches/$BATCH_ID}"
mkdir -p "$BATCH_DIR"

SCHEDULER="$COLLECTION_ROOT/tools/batch_collection/scheduler.py"
CAPTION_ARGS=(--caption-vlm-config "${CAPTION_VLM_CONFIG:?caption config is required}")
case "${CAPTION_FORCE:-False}" in
    True|true|1) CAPTION_ARGS+=(--caption-force) ;;
esac
"$COLLECTION_PYTHON_BIN" "$SCHEDULER" run \
    --batch-dir "$BATCH_DIR" --batch-id "$BATCH_ID" \
    --dataset-dir "$DATASETS_DIR/$DATASET_NAME" --dataset-name "$DATASET_NAME" \
    --target-type "$TARGET_TYPE" --groups "$BATCH_GROUPS" \
    --targets "$TARGETS" \
    --yaw-mode "$YAW_MODE" --lidar "$LIDAR_RENDER_ENABLED" \
    --image "$CONTAINER_IMAGE" \
    --max-scenes "$MAX_SCENES" --target-scene "$TARGET_SCENE" \
    --concurrency "$CONCURRENCY" \
    --gpu "$GPU" --timeout "$TIMEOUT" --project-root "$REPO_ROOT" \
    "${CAPTION_ARGS[@]+"${CAPTION_ARGS[@]}"}"
rc=$?

if [ "$CLOSE_PARTIAL" -eq 1 ] && [ "$rc" -ne 0 ]; then
    "$COLLECTION_PYTHON_BIN" "$SCHEDULER" close --batch-dir "$BATCH_DIR" --batch-id "$BATCH_ID" --partial
fi

exit "$rc"

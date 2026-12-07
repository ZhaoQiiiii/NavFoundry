#!/bin/bash
# 批量采集入口：读取 config.sh，创建/恢复批次目录，交给宿主机调度器。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

usage() {
    cat >&2 <<'EOF'
用法: run_collect.sh batch [选项]

  --batch-id ID        批次 ID（默认 batch_<时间戳>；同名批次自动恢复）
  --concurrency N|auto 并发尝试数（默认 auto；auto 首版固定为 1）
  --max-scenes N       最大场景数（默认 config.sh）
  --groups N           每场景任务组数（默认 config.sh）
  --executions N       每组执行次数（默认 config.sh）
  --targets N          离散任务每组目标点数（默认 config.sh）
  --max-attempts N     单场景最大尝试次数（默认 2）
  --target-scene NAME  只采集指定场景（默认 config.sh；空字符串表示全部）
  --gpu UUID|all       固定 GPU（默认按尝试轮转可用 GPU）
  --timeout SEC        单次尝试容器超时（默认 3600）
  --close-partial      运行结束后显式关闭批次（未完成场景标记为 cancelled）
  -h|--help            显示帮助
EOF
}

BATCH_ID="batch_$(date +%Y%m%d_%H%M%S)"
CONCURRENCY="auto"
MAX_SCENES="${MAX_SCENES_NUM}"
BATCH_GROUPS="${TASK_GROUPS_NUM}"
EXECUTIONS="${EXECUTIONS_NUM}"
TARGETS="${TARGETS_NUM:-0}"
MAX_ATTEMPTS=2
TARGET_SCENE="$TARGET_SCENE_NAME"
GPU=""
TIMEOUT=3600
CLOSE_PARTIAL=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --batch-id) BATCH_ID="${2:?missing value for $1}"; shift 2 ;;
        --concurrency) CONCURRENCY="${2:?missing value for $1}"; shift 2 ;;
        --max-scenes) MAX_SCENES="${2:?missing value for $1}"; shift 2 ;;
        --groups) BATCH_GROUPS="${2:?missing value for $1}"; shift 2 ;;
        --executions) EXECUTIONS="${2:?missing value for $1}"; shift 2 ;;
        --targets) TARGETS="${2:?missing value for $1}"; shift 2 ;;
        --max-attempts) MAX_ATTEMPTS="${2:?missing value for $1}"; shift 2 ;;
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
for v in BATCH_GROUPS EXECUTIONS MAX_ATTEMPTS TIMEOUT; do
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
"$COLLECTION_PYTHON_BIN" "$SCHEDULER" run \
    --batch-dir "$BATCH_DIR" --batch-id "$BATCH_ID" \
    --dataset-dir "$DATASETS_DIR/$DATASET_NAME" --dataset-name "$DATASET_NAME" \
    --target-type "$TARGET_TYPE" --groups "$BATCH_GROUPS" \
    --executions "$EXECUTIONS" --targets "$TARGETS" \
    --yaw-mode "$YAW_MODE" --lidar "$LIDAR_RENDER_ENABLED" \
    --image "$CONTAINER_IMAGE" \
    --max-scenes "$MAX_SCENES" --target-scene "$TARGET_SCENE" \
    --concurrency "$CONCURRENCY" --max-attempts "$MAX_ATTEMPTS" \
    --gpu "$GPU" --timeout "$TIMEOUT" --project-root "$REPO_ROOT" \
    --wam-enabled "${WAM_EXPORT_ENABLED:-True}" \
    --wam-phases "${WAM_EXPORT_PHASES:-1,2}" \
    --wam-v-cmd "${WAM_V_CMD_MPS:-}" \
    --wam-output "${WAM_EXPORT_OUTPUT_DIR:-}"
rc=$?

if [ "$CLOSE_PARTIAL" -eq 1 ] && [ "$rc" -ne 0 ]; then
    "$COLLECTION_PYTHON_BIN" "$SCHEDULER" close --batch-dir "$BATCH_DIR" --batch-id "$BATCH_ID" --partial
fi

exit "$rc"

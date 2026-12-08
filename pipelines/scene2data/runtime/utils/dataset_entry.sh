#!/bin/bash
set -uo pipefail

# ------------------------------------------------------------------------
# 全场景总调度：枚举真实场景，逐场景调用单场景入口 scene_entry.sh
# ------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
用法: dataset_entry.sh [选项]

  默认值来自 YAML collection.*；下列参数仅用于内部调试覆盖。

  --limit N        最多处理 N 个场景；默认 collection.max_scenes
  --start-at NAME  从指定场景开始（包含该场景）
  --clean          处理前删除选中场景的 output/ 目录
  --stop-on-error  任一场景硬失败后停止循环
  --dry-run        只打印将要处理的场景，不预处理、不创建容器
EOF
}

for argument in "$@"; do
    case "$argument" in
        --help|-h) usage; exit 0 ;;
    esac
done

source "$SCRIPT_DIR/../../config.sh"

LIMIT="${MAX_SCENES_NUM:-0}"
START_AT="${COLLECT_START_AT:-}"
CLEAN=0
case "${COLLECT_CLEAN_BEFORE:-False}" in
    True|true|1) CLEAN=1 ;;
esac
STOP_ON_ERROR=0
case "${COLLECT_STOP_ON_ERROR:-False}" in
    True|true|1) STOP_ON_ERROR=1 ;;
esac
DRY_RUN=0
case "${COLLECT_DRY_RUN:-False}" in
    True|true|1) DRY_RUN=1 ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        --limit) LIMIT="${2:?missing value for --limit}"; shift 2 ;;
        --start-at) START_AT="${2:?missing value for --start-at}"; shift 2 ;;
        --clean) CLEAN=1; shift ;;
        --stop-on-error) STOP_ON_ERROR=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "错误: 未知参数 $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! [[ "$LIMIT" =~ ^[0-9]+$ ]]; then
    echo "错误: --limit 必须是非负整数: $LIMIT" >&2
    exit 2
fi

mkdir -p "$DATA_OUTPUT_DIR/staging" "$DATA_OUTPUT_DIR/ready"

# 总调度是无人值守入口：不启 RViz，也不依赖 X11/xhost
export VISUALIZATION_MODE=off

if ! command -v flock >/dev/null 2>&1; then
    echo "错误: 需要 flock 命令" >&2
    exit 2
fi

# 同一时间只允许一个总调度运行；锁文件放在 /tmp，避免污染日志目录
LOCK_FILE="/tmp/zero-foundry-run_collect_all-$(id -u).lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "错误: 已有 dataset 采集在运行" >&2
    exit 2
fi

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

LOG_DIR="$(make_log_dir "$REPO_ROOT/pipelines/scene2data/logs")"
SUMMARY_FILE="$LOG_DIR/scenes.tsv"
printf 'scene\tstatus\texit_code\tduration_s\tstarted_at\n' > "$SUMMARY_FILE"
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

# 定向信号只发给总调度时，必须转发给当前 scene_entry.sh 并等它清理完再退出
CHILD_PID=""
handle_signal() {
    local signame="$1" code="$2"
    trap - INT TERM HUP
    if [ -n "$CHILD_PID" ]; then
        kill -"$signame" "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    echo "中断: 停止总调度" >&2
    exit "$code"
}

trap 'handle_signal INT 130' INT
trap 'handle_signal TERM 143' TERM
trap 'handle_signal HUP 143' HUP

DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: 数据集目录不存在: $DATASET_DIR" >&2
    exit 1
fi

# 只把含 output/3dgs.ply 的普通目录当场景；隐藏目录（如 .cache）不进入列表
SCENES=()
for scene_dir in "$DATASET_DIR"/*/; do
    [ -d "$scene_dir" ] || continue
    scene=$(basename "$scene_dir")
    [[ "$scene" == .* ]] && continue
    [ -f "$scene_dir/output/3dgs.ply" ] || continue
    SCENES+=("$scene")
done

if [ ${#SCENES[@]} -eq 0 ]; then
    echo "没有找到包含 output/3dgs.ply 的场景: $DATASET_DIR"
    exit 0
fi

mapfile -t SCENES < <(printf '%s\n' "${SCENES[@]}" | LC_ALL=C sort)

STAGING_DATASET_DIR="$DATA_OUTPUT_DIR/staging/$DATASET_NAME"
PROGRESS_DIR="$STAGING_DATASET_DIR/progress"
FINISHED_LOG="$PROGRESS_DIR/finished_$TARGET_TYPE.txt"
FAILED_LOG="$PROGRESS_DIR/failed_$TARGET_TYPE.txt"

scene_finished() {
    [ -f "$FINISHED_LOG" ] && grep -Fxq -- "$1" "$FINISHED_LOG"
}

scene_failed() {
    [ -f "$FAILED_LOG" ] && grep -Eq -- "^[[:space:]]*$1[[:space:]]*\|" "$FAILED_LOG"
}

# 与 dataset.sh 一致：先根据 staging 数据刷新完成记录
bash "$RUNTIME_ROOT/utils/data_manager.sh" update \
    --source "$STAGING_DATASET_DIR" --file "$FINISHED_LOG" \
    -t "$TASK_GROUPS_NUM" --target-type "$TARGET_TYPE" --dataset-name "$DATASET_NAME" \
    &>/dev/null || true

STARTED=0
START_FOUND=0
if [ -z "$START_AT" ]; then
    STARTED=1
    START_FOUND=1
fi

PROCESSED=0
SUCCESS=0
PARTIAL=0
SKIPPED=0
FAILED=0
INTERRUPTED=0
INTERRUPT_EXIT=0

for scene in "${SCENES[@]}"; do
    if [ "$STARTED" -eq 0 ]; then
        if [ "$scene" = "$START_AT" ]; then
            STARTED=1
            START_FOUND=1
        else
            continue
        fi
    fi

    if scene_finished "$scene" || scene_failed "$scene"; then
        SKIPPED=$((SKIPPED + 1))
        echo "[skip] $scene"
        if [ "$DRY_RUN" -eq 0 ]; then
            printf '%s\tskipped\t0\t0\t%s\n' "$scene" "$(date -Iseconds)" >> "$SUMMARY_FILE"
        fi
        continue
    fi

    if [ "$LIMIT" -gt 0 ] && [ "$PROCESSED" -ge "$LIMIT" ]; then
        break
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[dry-run] $scene"
        PROCESSED=$((PROCESSED + 1))
        continue
    fi

    if [ "$CLEAN" -eq 1 ]; then
        echo "[clean] $DATASET_DIR/$scene/output"
        rm -rf "$DATASET_DIR/$scene/output"
    fi

    started_at=$(date -Iseconds)
    start_ts=$(date +%s)
    COLLECT_RVIZ=0 COLLECT_ATTACH=0 COLLECT_ASSUME_YES=1 \
        COLLECT_CLEANUP_OUTPUT=0 \
        bash "$RUNTIME_ROOT/utils/scene_entry.sh" --scene "$scene" --yes --no-attach &
    CHILD_PID=$!
    wait "$CHILD_PID"
    code=$?
    CHILD_PID=""
    duration=$(( $(date +%s) - start_ts ))
    PROCESSED=$((PROCESSED + 1))

    case "$code" in
        0) status="success"; SUCCESS=$((SUCCESS + 1)) ;;
        1) status="partial"; PARTIAL=$((PARTIAL + 1)) ;;
        10) status="skipped"; SKIPPED=$((SKIPPED + 1)) ;;
        99|130|143)
            status="interrupted"
            INTERRUPTED=1
            case "$code" in
                143) INTERRUPT_EXIT=143 ;;
                *) INTERRUPT_EXIT=130 ;;
            esac
            ;;
        2|3|4|16|20|21|404) status="failed"; FAILED=$((FAILED + 1)) ;;
        *) status="failed"; FAILED=$((FAILED + 1)) ;;
    esac

    printf '%s\t%s\t%d\t%d\t%s\n' \
        "$scene" "$status" "$code" "$duration" "$started_at" >> "$SUMMARY_FILE"
    echo "[result] $scene: $status (exit $code, ${duration}s)"

    if [ "$status" = "failed" ]; then
        # 单场景入口已在 EXIT trap 清理；这里再兜底一次，避免上一场景容器阻塞下一场景
        bash "$RUNTIME_ROOT/utils/container.sh" stop --container "$CONTAINER_NAME" >/dev/null 2>&1 || true
        if [ "$STOP_ON_ERROR" -eq 1 ]; then
            break
        fi
    fi

    if [ "$INTERRUPTED" -eq 1 ]; then
        break
    fi
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo "dry-run: 选中 $PROCESSED 个场景，跳过 $SKIPPED 个"
    if [ -n "$START_AT" ] && [ "$START_FOUND" -eq 0 ]; then
        echo "错误: --start-at 未命中: $START_AT" >&2
        exit 2
    fi
    exit 0
fi

TOTAL=$((SUCCESS + PARTIAL + SKIPPED + FAILED))
echo "总计: $TOTAL | 成功: $SUCCESS | 部分: $PARTIAL | 跳过: $SKIPPED | 失败: $FAILED"
echo "汇总: $SUMMARY_FILE"

if [ "$INTERRUPTED" -eq 1 ]; then
    exit "$INTERRUPT_EXIT"
fi
if [ -n "$START_AT" ] && [ "$START_FOUND" -eq 0 ]; then
    echo "错误: --start-at 未命中: $START_AT" >&2
    exit 2
fi
if [ "$FAILED" -gt 0 ]; then
    exit 1
fi
exit 0

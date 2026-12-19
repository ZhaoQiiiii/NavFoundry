#!/bin/bash
set -euo pipefail

# NavFoundry scene2data 采集入口；所有运行参数来自 YAML。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COLLECTION_ROOT="$REPO_ROOT/pipelines/scene2data"
RUNTIME_ROOT="$COLLECTION_ROOT/runtime"

usage() {
    cat <<'EOF'
用法: collect.sh [--batch] [--config FILE]

采集模式和所有运行参数都在 YAML 中设置：
  collection.mode            scene | dataset
  collection.scene_path      scene 模式的场景目录
  collection.dataset_path    dataset 模式的数据集目录
  collection.batch           兼容保留字段；批量采集请使用 --batch
  collection.rviz            scene 模式是否启动 RViz
  collection.assume_yes      scene 模式是否跳过回车确认
  collection.attach          scene 模式是否弹终端接管 tmux
  collection.clean_tmp       每个场景采集成功后是否删除该场景预处理 output/
  collection.max_scenes      dataset 模式最多处理场景数
  collection.start_at        dataset 模式起始场景（auto = 第一个从未尝试过的场景）
  collection.stop_on_error   dataset 模式是否硬失败后停止
  collection.dry_run         dataset 模式是否只打印场景

批量采集参数（--batch）来自 YAML 的 batch 段：
  batch.batch_id             批次 ID；空 = batch_<YYYYMMDD_HHMM>
  batch.concurrency          并发采集容器数：auto | 正整数
  batch.gpu                  固定 GPU UUID 或 all；空 = 自动轮转
  batch.timeout              单次场景容器超时（秒）
  batch.close_partial        批次未完成时显式部分关闭

全局选项:
  --batch        启动多容器批量采集（分发到 runtime/utils/batch.sh）
  --config FILE  采集 YAML（必须在 pipelines/scene2data/configs/ 下，默认 base.yaml）
EOF
}

for argument in "$@"; do
    case "$argument" in
        -h|--help) usage; exit 0 ;;
    esac
done

source "$RUNTIME_ROOT/utils/entry_config.sh"
parse_collect_config "$@"
if [ "${#COLLECT_ARGS[@]}" -gt 0 ]; then
    echo "错误: collect.sh 只接受 --config 和 --batch；其他参数请写入 YAML" >&2
    exit 2
fi

if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$REPO_ROOT/pipelines/scene2data/runtime/utils/config_entry.sh" exec "$0" "$@"
fi

if [ -f "$REPO_ROOT/.envs/caption.env" ]; then
    # shellcheck disable=SC1090
    source "$REPO_ROOT/.envs/caption.env"
fi

source "$RUNTIME_ROOT/utils/caption_scene.sh"

if [ "${COLLECT_BATCH_MODE:-0}" = "1" ]; then
    exec bash "$RUNTIME_ROOT/utils/batch.sh"
fi

DATASET_OUTPUT_DIR="$DATA_OUTPUT_DIR/$DATASET_NAME"

case "$COLLECT_MODE" in
    scene)
        COLLECT_RC=0
        bash "$RUNTIME_ROOT/utils/scene_entry.sh" || COLLECT_RC=$?
        case "$COLLECT_RC" in
            0|1|10)
                run_scene_caption "$DATASET_OUTPUT_DIR/$TARGET_SCENE_NAME" || true
                ;;
        esac
        ;;
    dataset)
        COLLECT_RC=0
        bash "$RUNTIME_ROOT/utils/dataset_entry.sh" || COLLECT_RC=$?
        ;;
    *)
        echo "错误: 未知采集模式: $COLLECT_MODE" >&2
        exit 2
        ;;
esac

run_dataset_export() {
    local rc=0
    "$COLLECTION_PYTHON_BIN" "$TOOLS_ROOT/data_manager/export_dataset.py" \
        --dataset-dir "$DATASET_OUTPUT_DIR" \
        --source-dir "$DATASETS_DIR/$DATASET_NAME" \
        || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "[Export] 警告: 数据集索引刷新失败 (exit $rc)，不影响采集退出码" >&2
    fi
    return "$rc"
}

if [ -d "$DATASET_OUTPUT_DIR" ]; then
    run_dataset_export || true
fi

exit "$COLLECT_RC"

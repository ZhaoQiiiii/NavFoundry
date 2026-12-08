#!/bin/bash
set -euo pipefail

# ZeroFoundry scene2data 采集入口；所有运行参数来自 YAML。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COLLECTION_ROOT="$REPO_ROOT/pipelines/scene2data"
RUNTIME_ROOT="$COLLECTION_ROOT/runtime"

usage() {
    cat <<'EOF'
用法: collect.sh [--config FILE]

采集模式和所有运行参数都在 YAML 中设置：
  collection.mode            scene | dataset
  collection.scene_path      scene 模式的场景目录
  collection.dataset_path    dataset 模式的数据集目录
  collection.batch           dataset 模式预留开关（暂未接线）
  collection.rviz            scene 模式是否启动 RViz
  collection.assume_yes      scene 模式是否跳过回车确认
  collection.attach          scene 模式是否弹终端接管 tmux
  collection.cleanup_output  scene 模式成功后是否删除预处理 output/
  collection.max_scenes      dataset 模式最多处理场景数
  collection.start_at        dataset 模式起始场景
  collection.clean_before    dataset 模式处理前是否删除 output/
  collection.stop_on_error   dataset 模式是否硬失败后停止
  collection.dry_run         dataset 模式是否只打印场景

全局选项:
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
    echo "错误: collect.sh 只接受 --config；其他参数请写入 YAML" >&2
    exit 2
fi

source "$COLLECTION_ROOT/config.sh"

case "$COLLECT_MODE" in
    scene)
        exec bash "$RUNTIME_ROOT/utils/scene_entry.sh"
        ;;
    dataset)
        exec bash "$RUNTIME_ROOT/utils/dataset_entry.sh"
        ;;
    *)
        echo "错误: 未知采集模式: $COLLECT_MODE" >&2
        exit 2
        ;;
esac

#!/bin/bash
# 数据管理工具集 — 统一调度入口
# 用法: bash data_manager.sh {scan|organize|record} [参数...]

# 注:
# - scan/record: 由 manager.sh 调用，需要依赖其 export 的采集参数
# - organize: 由 scene.sh 调用

# 示例:
# - bash data_manager.sh scan   --dir "$DATA_OUTPUT_DIR/$DATASET_NAME"
# - bash data_manager.sh record --scene_dir "$DATA_OUTPUT_DIR/$DATASET_NAME/0001_839920"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi
TOOLS_DIR="$TOOLS_ROOT/data_manager"

case "${1:-}" in
    scan)
        shift
        python3 "$TOOLS_DIR/scene_tracker.py" scan "$@"
        ;;
    organize)
        shift
        python3 "$TOOLS_DIR/data_organizer.py" "$@"
        ;;
    record)
        shift
        python3 "$TOOLS_DIR/records_generator.py" "$@"
        ;;
    *)
        echo "用法: data_manager.sh {scan|organize|record} [参数...]" >&2
        exit 1
        ;;
esac

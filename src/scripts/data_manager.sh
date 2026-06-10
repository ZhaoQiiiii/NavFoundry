#!/bin/bash
# 数据管理工具集 — 统一调度入口
# 用法: bash data_manager.sh {scan|move|update|organize|index} [参数...]

# 示例:
# - SAVE_SCENES_DIR="..." UPLOAD_SCENES_DIR="..." FINISHED_SCENES_LOG="..."
# - bash data_manager.sh scan  "$SAVE_SCENES_DIR"
# - bash data_manager.sh move  "$SAVE_SCENES_DIR" "$UPLOAD_SCENES_DIR" "$FINISHED_SCENES_LOG"
# - bash data_manager.sh index --scene_dir "$UPLOAD_SCENES_DIR/0001_839920"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../tools/data_manager"

case "${1:-}" in
    scan)
        shift
        python3 "$TOOLS_DIR/scene_tracker.py" scan "$@"
        ;;
    move)
        shift
        python3 "$TOOLS_DIR/scene_tracker.py" move "$@"
        ;;
    update)
        shift
        python3 "$TOOLS_DIR/scene_tracker.py" update "$@"
        ;;
    organize)
        shift
        python3 "$TOOLS_DIR/data_organizer.py" "$@"
        ;;
    index)
        shift
        python3 "$TOOLS_DIR/index_generator.py" "$@"
        ;;
    *)
        echo "用法: data_manager.sh {scan|move|update|organize|index} [参数...]" >&2
        exit 1
        ;;
esac

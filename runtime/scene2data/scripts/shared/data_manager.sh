#!/bin/bash
# 数据管理工具集 — 统一调度入口
# 用法: bash data_manager.sh {scan|move|update|organize|index} [参数...]

# 注:
# - scan/move/index: 由 main.sh 自动调用，需要依赖其 export 的采集参数
# - organize: 由 collect_scene.sh 调用

# 示例:
# - SAVE_SCENES_DIR="..." READY_SCENES_DIR="..." FINISHED_SCENES_LOG="..."
# - bash data_manager.sh scan  "$SAVE_SCENES_DIR"
# - bash data_manager.sh move  "$SAVE_SCENES_DIR" "$READY_SCENES_DIR" "$FINISHED_SCENES_LOG"
# - bash data_manager.sh index --scene_dir "$READY_SCENES_DIR/0001_839920"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
TOOLS_DIR="$TOOLS_ROOT/data_manager"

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
    failed)
        shift
        python3 "$TOOLS_DIR/scene_tracker.py" failed "$@"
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
        echo "用法: data_manager.sh {scan|move|update|failed|organize|index} [参数...]" >&2
        exit 1
        ;;
esac

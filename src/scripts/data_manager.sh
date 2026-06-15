#!/bin/bash
# 数据管理工具集 — 统一调度入口
# 用法: bash data_manager.sh {scan|move|update|organize|index|check} [参数...]

# 注: 
# - scan/move/index: 由 main.sh 自动调用，需要依赖其 export 的采集参数
# - organize: 由 collect_scene.sh 调用
# - check: 交互式 (GUI 窗口 + 键盘操作) 的轨迹质检工具，需人工单独运行，不进入自动采集流程

# 示例:
# - SAVE_SCENES_DIR="..." UPLOAD_SCENES_DIR="..." FINISHED_SCENES_LOG="..."
# - bash data_manager.sh scan  "$SAVE_SCENES_DIR"
# - bash data_manager.sh move  "$SAVE_SCENES_DIR" "$UPLOAD_SCENES_DIR" "$FINISHED_SCENES_LOG"
# - bash data_manager.sh index --scene_dir "$UPLOAD_SCENES_DIR/0001_839920"
# - bash data_manager.sh check --scene_path "$UPLOAD_SCENES_DIR/0001_839920" --max_group 10 --max_execution 3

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
        python3 "$TOOLS_DIR/index_generator.py" \
            --max_group "${TASK_GROUPS_NUM:?TASK_GROUPS_NUM 未设置，请经 main.sh 调用}" \
            --max_execution "${EXECUTIONS_NUM:?EXECUTIONS_NUM 未设置，请经 main.sh 调用}" "$@"
        ;;
    check)
        shift
        python3 "$TOOLS_DIR/data_checker.py" "$@"
        ;;
    *)
        echo "用法: data_manager.sh {scan|move|update|organize|index|check} [参数...]" >&2
        exit 1
        ;;
esac

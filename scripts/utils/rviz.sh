#!/bin/bash
set -e

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"

PLANNER_WS="$SRC_DIR/planner/GCOPTER"
if [ ! -f "$PLANNER_WS/devel/setup.bash" ]; then
    echo "错误: planner workspace 未编译 ($PLANNER_WS/devel/setup.bash 不存在)"
    exit 1
fi
cd "$PLANNER_WS"
source devel/setup.bash

case "${VISUALIZATION_MODE:-local}" in
    off) exit 0 ;;
    webrtc)
        export DISPLAY="${REMOTE_DISPLAY:-:99}"
        export XAUTHORITY="/tmp/zero-foundry-remote-$(id -u)/Xauthority"
        xdpyinfo >/dev/null 2>&1 || { echo "错误: 远程显示未就绪，请执行 run_remote.sh start" >&2; exit 1; }
        exec /opt/VirtualGL/bin/vglrun -d egl roslaunch gcopter rviz.launch
        ;;
    local) exec roslaunch gcopter rviz.launch ;;
    *) echo "错误: 无效显示模式" >&2; exit 1 ;;
esac

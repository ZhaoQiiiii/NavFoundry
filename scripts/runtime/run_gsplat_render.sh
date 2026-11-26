#!/bin/bash
# 通过 RoboKit GsplatRender 启动 3DGS 渲染（TCP renderer + ROS bridge 容器）。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SCENE_DIR="$1"
PLY_FILE="$SCENE_DIR/output/3dgs.ply"
CONTAINER_NAME="gsplat-render"
ODOM_TOPIC="/super/sim/lidar_slam/odom"

if [ ! -f "$PLY_FILE" ]; then
    echo -e "错误: 3dgs.ply 文件不存在: $PLY_FILE"
    echo -e "请检查场景目录: $SCENE_DIR \n"
    exit 1
fi

# 采集运行在 zero-foundry 容器内，但 RoboKit run.sh 把自身目录作为 docker -v 的源，
# 由宿主 docker daemon 解析；因此必须用仓库的宿主真实路径调用它。
# 优先读 container_create.sh 注入的 ZF_HOST_PROJECT_DIR；缺失时（例如手工进入旧容器）
# 从 /proc/self/mountinfo 反查；两者都拿不到且确实在容器内，直接报错而不是静默退回
# 容器内路径（那会让宿主 daemon 报出难以定位的 mount 错误）。
HOST_PROJECT_ROOT="${ZF_HOST_PROJECT_DIR:-}"
if [ -z "$HOST_PROJECT_ROOT" ] && [ -f /.dockerenv ]; then
    HOST_PROJECT_ROOT="$(awk -v mp="$PROJECT_ROOT" '$5 == mp {print $4; exit}' \
        /proc/self/mountinfo 2>/dev/null || true)"
    if [ -z "$HOST_PROJECT_ROOT" ]; then
        echo "错误: 无法确定仓库的宿主路径（ZF_HOST_PROJECT_DIR 未设置且 mountinfo 无记录）" >&2
        echo "      重建容器可修复: bash scripts/build.sh（会调用 container_create.sh）" >&2
        exit 1
    fi
fi
if [ -z "$HOST_PROJECT_ROOT" ]; then
    HOST_PROJECT_ROOT="$PROJECT_ROOT"  # 直接在宿主上运行
fi

ROBOKIT_RUN="$HOST_PROJECT_ROOT/runtime/tools/RoboKit/tools/GsplatRender/scripts/run.sh"
if [ ! -f "$ROBOKIT_RUN" ]; then
    echo "错误: RoboKit run.sh 不存在: $ROBOKIT_RUN" >&2
    echo "      宿主仓库路径: $HOST_PROJECT_ROOT" >&2
    echo "      若子模块未初始化: git submodule update --init runtime/tools/RoboKit" >&2
    exit 1
fi

# 固定容器名，先清掉上一组采集可能残留的实例
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
# tmux 窗口结束时一并回收容器
trap 'docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true' EXIT INT TERM HUP

bash "$ROBOKIT_RUN" \
    --name "$CONTAINER_NAME" \
    --odom-topic "$ODOM_TOPIC" \
    "$PLY_FILE"

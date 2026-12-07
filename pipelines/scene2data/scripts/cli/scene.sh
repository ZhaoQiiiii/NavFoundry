#!/bin/bash
set -uo pipefail

# 命令行参数优先于配置文件默认值，解析完成后再进行任何容器操作
SCENE_ARG=""
ASSUME_YES=0
ATTACH=1
RVIZ=0
CLEANUP=0
usage() {
    echo "用法: run_collect.sh --scene NAME [--rviz] [--yes] [--no-attach] [--cleanup] [--help]"
    echo "  --scene NAME   必填；省略时回退到 config.sh 的 TARGET_SCENE_NAME"
    echo "  --rviz         启动 RViz 可视化（默认关闭，无头运行）"
    echo "  --yes          非交互运行，跳过回车确认"
    echo "  --no-attach    不弹终端接管 tmux 会话"
    echo "  --cleanup      采集成功后删除该场景的预处理产物 output/"
    echo "  --help         显示帮助"
}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --scene) SCENE_ARG="${2:?missing value for --scene}"; shift 2 ;;
        --rviz) RVIZ=1; shift ;;
        --yes) ASSUME_YES=1; shift ;;
        --no-attach) ATTACH=0; shift ;;
        --cleanup) CLEANUP=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "错误: 未知参数 $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

# 单场景入口默认无头运行；--rviz 才挂载 X11 并启动 RViz
if [ "$RVIZ" -eq 1 ]; then
    export VISUALIZATION_MODE=local
else
    export VISUALIZATION_MODE=off
fi

case "$COLLECTION_CONFIG" in
    "$COLLECTION_ROOT"/configs/*) ;;
    *)
        echo "错误: 配置文件必须位于 $COLLECTION_ROOT/configs" >&2
        exit 2
        ;;
esac

SCENE_NAME="${SCENE_ARG:-$TARGET_SCENE_NAME}"
if [ -z "$SCENE_NAME" ]; then
    echo "错误: 需要 --scene NAME，或在 config.sh 设置 TARGET_SCENE_NAME" >&2
    exit 2
fi

SCENE_DIR="$DATASETS_DIR/$DATASET_NAME/$SCENE_NAME"
if [ ! -d "$SCENE_DIR" ]; then
    echo "错误: 场景目录不存在: $SCENE_DIR" >&2
    exit 16
fi

require_free_space() {
    local dir="$1" min_gb="$2" avail_kb
    avail_kb=$(df -Pk "$dir" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -z "$avail_kb" ] || [ "$avail_kb" -lt $((min_gb * 1024 * 1024)) ]; then
        echo "错误: $dir 可用空间不足 ${min_gb}GB" >&2
        exit 2
    fi
}

mkdir -p "$DATA_OUTPUT_DIR/staging" "$DATA_OUTPUT_DIR/ready" || exit 20
require_free_space "$DATA_OUTPUT_DIR" 5

# 采集容器没有 Docker socket，预处理必须在宿主机、创建容器之前完成
REQUIRED_FILES=(
    output/3dgs.ply
    output/mesh_surface.pcd
    output/3dgs.collision.glb
)

scene_ready() {
    local rel
    for rel in "${REQUIRED_FILES[@]}"; do
        [ -s "$SCENE_DIR/$rel" ] || return 1
    done
}

# 采集会话和清理：容器创建、采集、中断路径统一走这里
SESSION_SCRIPT="/workspace/ZeroFoundry/pipelines/scene2data/scripts/container/collect_session.sh"
ATTACH_PID=""
COLLECT_PID=""
RENDERER_SUPERVISOR_PID=""
SIGNAL_EXIT_CODE=""
CONTAINER_OWNED=0

cleanup() {
    local rc=$?
    if [ -n "$ATTACH_PID" ]; then
        kill "$ATTACH_PID" 2>/dev/null || true
    fi
    if [ -n "$COLLECT_PID" ]; then
        kill "$COLLECT_PID" 2>/dev/null || true
    fi
    # sidecar 共享采集容器的 netns，必须先停 supervisor 再删容器
    if [ -n "${RENDERER_SUPERVISOR_PID:-}" ]; then
        kill "$RENDERER_SUPERVISOR_PID" 2>/dev/null || true
        wait "$RENDERER_SUPERVISOR_PID" 2>/dev/null || true
    fi
    # 只清理本进程真正创建/接管的容器；create 被“采集仍在运行”守卫拒绝时不能误杀
    if [ "$CONTAINER_OWNED" -eq 1 ]; then
        docker exec "$CONTAINER_NAME" bash "$SESSION_SCRIPT" stop >/dev/null 2>&1 || true
        bash "$SCRIPTS_ROOT/host/container.sh" stop --container "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
    if [ "$CLEANUP" -eq 1 ] && [ "$rc" -eq 0 ]; then
        rm -rf "$SCENE_DIR/output"
        echo "[cleanup] 已删除预处理产物: $SCENE_DIR/output"
    fi
    exit "$rc"
}

trap cleanup EXIT
trap 'SIGNAL_EXIT_CODE=130; exit 130' INT
trap 'SIGNAL_EXIT_CODE=143; exit 143' TERM HUP

if ! scene_ready; then
    echo "[preprocess] 场景 $SCENE_NAME 产物不齐，开始预处理 ..."
    bash "$SCRIPTS_ROOT/host/preprocess.sh" --scene "$SCENE_NAME"
    preprocess_rc=$?
    if ! scene_ready; then
        echo "错误: 场景预处理未完成 (preprocess exit $preprocess_rc)，不创建采集容器" >&2
        exit 20
    fi
fi

# 初始化 Docker 容器环境
CONTAINER_ARGS=(create --image "$CONTAINER_IMAGE" --visualization-mode "$VISUALIZATION_MODE" --datasets-dir "$DATASETS_DIR")
bash "$SCRIPTS_ROOT/host/container.sh" "${CONTAINER_ARGS[@]}"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 21
fi
CONTAINER_OWNED=1

# 渲染器 sidecar 由宿主机 supervisor 管理；采集容器只通过控制文件请求。
bash "$SCRIPTS_ROOT/host/renderer_sidecar.sh" supervise \
    --container "$CONTAINER_NAME" \
    --control-dir "$COLLECTION_ROOT/temp/renderer_control" \
    --status-dir "$COLLECTION_ROOT/temp/renderer_status" \
    --datasets-dir "$DATASETS_DIR" \
    --renderer-image "$CONTAINER_RENDERER_IMAGE" \
    --gpu all \
    --mount-map "/workspace/ZeroFoundry=$REPO_ROOT" &
RENDERER_SUPERVISOR_PID=$!

# 容器就绪后回车确认，才开始采集
echo ""
if [ "$ASSUME_YES" -eq 0 ] && [ -t 0 ]; then
    read -p "Press 'Enter' to collect data." _ || true
else
    echo "非交互模式：跳过确认，直接启动"
fi
echo -e ""

# 采集节点跑在容器内的 tmux 会话里；这里在宿主机弹一个终端接管该会话。
# 会话由 collect_group.sh 创建，必须先等它出现再 attach，不能用固定 sleep。
ATTACH_SESSION="zero-foundry"
ATTACH_TERMINAL_TITLE="ZeroFoundry"

attach_session() {
    if [ "$VISUALIZATION_MODE" != local ]; then
        echo "[attach] 显示模式 $VISUALIZATION_MODE，跳过弹窗；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi
    if [ -z "${DISPLAY:-}" ]; then
        echo "[attach] 无 DISPLAY，跳过弹窗；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi
    if ! command -v gnome-terminal >/dev/null 2>&1; then
        echo "[attach] 未找到 gnome-terminal；手动接管: docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
        return 0
    fi

    local tries=180
    while [ "$tries" -gt 0 ]; do
        if docker exec "$CONTAINER_NAME" tmux has-session -t "$ATTACH_SESSION" 2>/dev/null; then
            gnome-terminal --title="$ATTACH_TERMINAL_TITLE" -- \
                bash -c "docker exec -it $CONTAINER_NAME tmux attach-session -t $ATTACH_SESSION"
            return 0
        fi
        tries=$((tries - 1))
        sleep 1
    done
    echo "[attach] 3 分钟内未等到 tmux 会话 $ATTACH_SESSION，跳过弹窗"
}

if [ "$ATTACH" -eq 1 ]; then
    attach_session &
    ATTACH_PID=$!
fi

# 在容器内启动采集流程
EXEC_OPTS=(-i)
if [ -t 0 ] && [ -t 1 ]; then EXEC_OPTS+=(-t); fi
exec 3<&0
docker exec "${EXEC_OPTS[@]}" "$CONTAINER_NAME" bash -c "
    source /opt/ros/noetic/setup.bash
    source /opt/zero-foundry/bin/activate
    export DATASETS_DIR='$DATASETS_DIR'
    export DATA_OUTPUT_DIR='$DATA_OUTPUT_DIR'
    export ZW_TEMP_DIR='${ZW_TEMP_DIR:-}'
    export DATASET_NAME='$DATASET_NAME'
    export TARGET_SCENE_NAME='$SCENE_NAME'
    export TARGET_TYPE='$TARGET_TYPE'
    export TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    export EXECUTIONS_NUM=$EXECUTIONS_NUM
    export TARGETS_NUM="${TARGETS_NUM:-}"
    export ZW_MAX_SCENES_NUM=1
    export ZW_VISUALIZATION_MODE='$VISUALIZATION_MODE'
    export ZW_TARGET_SCENE_NAME='$SCENE_NAME'
    export COLLECTION_CONFIG='$COLLECTION_CONFIG'
    export LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'
    export ZW_LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'
    export ZW_NAV_EVAL_DIR='${ZW_NAV_EVAL_DIR:-}'
    export ZW_GROUP_TIMEOUT='${ZW_GROUP_TIMEOUT:-}'
    cd /workspace/ZeroFoundry/pipelines/scene2data/scripts/container && exec bash collect_session.sh start
" <&3 &
COLLECT_PID=$!
COLLECT_EXIT_CODE=0
while true; do
    wait "$COLLECT_PID"
    COLLECT_EXIT_CODE=$?
    kill -0 "$COLLECT_PID" 2>/dev/null || break
done
exec 3<&-
trap - INT TERM HUP

exit "${SIGNAL_EXIT_CODE:-$COLLECT_EXIT_CODE}"

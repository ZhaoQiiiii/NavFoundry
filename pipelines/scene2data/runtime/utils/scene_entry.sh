#!/bin/bash
set -uo pipefail

# 参数默认来自 YAML；命令行参数仅用于内部调试覆盖。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() {
    echo "用法: scene_entry.sh [--scene NAME] [--rviz] [--yes] [--no-attach] [--clean-tmp] [--help]"
    echo "  默认值来自 YAML collection.*；下列参数仅用于内部调试覆盖"
    echo "  --scene NAME   覆盖 collection.scene_path"
    echo "  --rviz         启动 host-network RViz sidecar"
    echo "  --yes          非交互运行，跳过回车确认"
    echo "  --no-attach    不弹终端接管 tmux 会话"
    echo "  --clean-tmp    采集成功后删除该场景的预处理产物 output/"
}
for argument in "$@"; do
    case "$argument" in
        --help|-h) usage; exit 0 ;;
    esac
done

if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

SCENE_ARG=""
ASSUME_YES="${COLLECT_ASSUME_YES:-0}"
ATTACH="${COLLECT_ATTACH:-1}"
RVIZ="${COLLECT_RVIZ:-0}"
CLEAN_TMP=0
case "${COLLECT_CLEAN_TMP:-False}" in
    True|true|1) CLEAN_TMP=1 ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        --scene) SCENE_ARG="${2:?missing value for --scene}"; shift 2 ;;
        --rviz) RVIZ=1; shift ;;
        --yes) ASSUME_YES=1; shift ;;
        --no-attach) ATTACH=0; shift ;;
        --clean-tmp) CLEAN_TMP=1; shift ;;
        *) echo "错误: 未知参数 $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 单场景入口默认无头运行；--rviz 才启用可视化。
# service 模式下 RViz 由 host-network sidecar 启动，采集容器保持无头。
if [ "$RVIZ" -eq 1 ]; then
    export VISUALIZATION_MODE=local
else
    export VISUALIZATION_MODE=off
fi

RVIZ_EXTERNAL=0
CONTAINER_VIS_MODE="$VISUALIZATION_MODE"
if [ "$VISUALIZATION_MODE" = "local" ]; then
    RVIZ_EXTERNAL=1
    CONTAINER_VIS_MODE="off"
fi
CONTAINER_IP=""
RVIZ_SIDECAR_NAME=""

case "$COLLECTION_CONFIG" in
    "$COLLECTION_ROOT"/configs/*) ;;
    *)
        echo "错误: 配置文件必须位于 $COLLECTION_ROOT/configs" >&2
        exit 2
        ;;
esac

SCENE_NAME="${SCENE_ARG:-$TARGET_SCENE_NAME}"
if [ -z "$SCENE_NAME" ]; then
    echo "错误: 需要 --scene NAME，或在 YAML 设置 TARGET_SCENE_NAME" >&2
    exit 2
fi

SCENE_DIR="$DATASETS_DIR/$DATASET_NAME/$SCENE_NAME"
if [ ! -d "$SCENE_DIR" ]; then
    echo "错误: 场景目录不存在: $SCENE_DIR" >&2
    exit 16
fi

# 已完成/失败场景不创建容器，也不启动 RViz sidecar。
SCENE_STATUS="$(python3 "$TOOLS_ROOT/data_collection/scene_state.py" status \
    --scene-dir "$DATA_OUTPUT_DIR/$DATASET_NAME/$SCENE_NAME" \
    --target-type "$TARGET_TYPE" 2>/dev/null || true)"
if [ "$SCENE_STATUS" = "finished" ] || [ "$SCENE_STATUS" = "failed" ]; then
    echo "[skip] 场景 $SCENE_NAME 状态为 $SCENE_STATUS，跳过采集"
    exit 10
fi

require_free_space() {
    local dir="$1" min_gb="$2" avail_kb
    avail_kb=$(df -Pk "$dir" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -z "$avail_kb" ] || [ "$avail_kb" -lt $((min_gb * 1024 * 1024)) ]; then
        echo "错误: $dir 可用空间不足 ${min_gb}GB" >&2
        exit 2
    fi
}

mkdir -p "$DATA_OUTPUT_DIR" || exit 20
require_free_space "$DATA_OUTPUT_DIR" 5

# 采集容器没有 Docker socket，预处理必须在宿主机、创建容器之前完成
REQUIRED_FILES=(
    3dgs.ply
    output/mesh_surface.pcd
    output/3dgs.collision.glb
)

scene_ready() {
    local rel
    for rel in "${REQUIRED_FILES[@]}"; do
        [ -s "$SCENE_DIR/$rel" ] || return 1
    done
}

ensure_output_ply_link() {
    local scene_ply="$SCENE_DIR/3dgs.ply"
    local output_ply="$SCENE_DIR/output/3dgs.ply"
    if [ ! -s "$scene_ply" ]; then
        if [ -s "$output_ply" ] && [ ! -L "$output_ply" ]; then
            mv "$output_ply" "$scene_ply" || return 1
        else
            return 0
        fi
    fi
    mkdir -p "$SCENE_DIR/output"
    if [ ! -e "$output_ply" ]; then
        ln -sfn ../3dgs.ply "$output_ply" || return 1
    fi
}

# 采集会话和清理：容器创建、采集、中断路径统一走这里
SESSION_SCRIPT="/workspace/ZeroFoundry/pipelines/scene2data/runtime/session.sh"
ATTACH_PID=""
COLLECT_PID=""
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
    # 只清理本进程真正创建/接管的容器；create 被“采集仍在运行”守卫拒绝时不能误杀
    if [ "$CONTAINER_OWNED" -eq 1 ]; then
        if [ -n "${RVIZ_SIDECAR_NAME:-}" ]; then
            bash "$RUNTIME_ROOT/utils/rviz_sidecar.sh" stop \
                --name "$RVIZ_SIDECAR_NAME" >/dev/null 2>&1 || true
        fi
        docker exec "$CONTAINER_NAME" bash "$SESSION_SCRIPT" stop >/dev/null 2>&1 || true
        bash "$RUNTIME_ROOT/utils/container.sh" stop --container "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
    if [ "$CLEAN_TMP" -eq 1 ] && [ "$rc" -eq 0 ]; then
        output_ply="$SCENE_DIR/output/3dgs.ply"
        scene_ply="$SCENE_DIR/3dgs.ply"
        if [ -s "$output_ply" ] && [ ! -L "$output_ply" ] \
            && [ ! -s "$scene_ply" ]; then
            mv "$output_ply" "$scene_ply"
        fi
        rm -rf "$SCENE_DIR/output"
        echo "[clean_tmp] 已删除预处理产物: $SCENE_DIR/output（保留 $scene_ply）"
    fi
    exit "$rc"
}

trap cleanup EXIT
trap 'SIGNAL_EXIT_CODE=130; exit 130' INT
trap 'SIGNAL_EXIT_CODE=143; exit 143' TERM HUP

if ! ensure_output_ply_link; then
    echo "错误: 无法创建 output/3dgs.ply 兼容软链" >&2
    exit 20
fi

if ! scene_ready; then
    echo "[preprocess] 场景 $SCENE_NAME 产物不齐，开始预处理 ..."
    bash "$RUNTIME_ROOT/utils/preprocess.sh" --scene "$SCENE_NAME"
    preprocess_rc=$?
    if ! ensure_output_ply_link; then
        echo "错误: 无法创建 output/3dgs.ply 兼容软链" >&2
        exit 20
    fi
    if ! scene_ready; then
        echo "错误: 场景预处理未完成 (preprocess exit $preprocess_rc)，不创建采集容器" >&2
        exit 20
    fi
fi

# 确保常驻渲染服务与私有网络存在；采集容器随后加入同一网络。
if ! bash "$RUNTIME_ROOT/utils/renderer_service.sh" ensure; then
    echo "错误: 渲染服务启动失败" >&2
    exit 22
fi

# 初始化 Docker 容器环境
CONTAINER_ARGS=(create --image "$CONTAINER_IMAGE" --visualization-mode "$CONTAINER_VIS_MODE" --datasets-dir "$DATASETS_DIR")
bash "$RUNTIME_ROOT/utils/container.sh" "${CONTAINER_ARGS[@]}"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 21
fi
CONTAINER_OWNED=1

if [ "$RVIZ_EXTERNAL" -eq 1 ]; then
    CONTAINER_IP="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$RENDERER_NETWORK\").IPAddress}}" "$CONTAINER_NAME" 2>/dev/null)"
    if [ -z "$CONTAINER_IP" ]; then
        echo "错误: 无法获取采集容器在 $RENDERER_NETWORK 上的 IP" >&2
        exit 23
    fi
    RVIZ_SIDECAR_NAME="zero-foundry-rviz-${CONTAINER_NAME}"
fi

# 渲染器状态目录放在 temp 的兄弟目录，scene.sh 清空 temp 时不会删掉 bridge 状态。
RENDERER_DIR="$COLLECTION_ROOT/renderer"
rm -rf "$RENDERER_DIR/status"

echo "[renderer] service: $RENDERER_SERVICE_URL"

# 容器就绪后回车确认，才开始采集
echo ""
if [ "$ASSUME_YES" -eq 0 ] && [ -t 0 ]; then
    read -p "Press 'Enter' to collect data." _ || true
else
    echo "非交互模式：跳过确认，直接启动"
fi
echo -e ""

# 采集节点跑在容器内的 tmux 会话里；这里在宿主机弹一个终端接管该会话。
# 会话由 group.sh 创建，必须先等它出现再 attach，不能用固定 sleep。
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
    export TEMP_DIR='${TEMP_DIR:-}'
    export DATASET_NAME='$DATASET_NAME'
    export TARGET_SCENE_NAME='$SCENE_NAME'
    export TARGET_TYPE='$TARGET_TYPE'
    export TASK_GROUPS_NUM=$TASK_GROUPS_NUM
    export TARGETS_NUM="${TARGETS_NUM:-}"
    export MAX_SCENES_NUM=1
    export VISUALIZATION_MODE='$CONTAINER_VIS_MODE'
    export ROS_IP='${CONTAINER_IP:-}'
    export COLLECTION_CONFIG='$COLLECTION_CONFIG'
    export LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'
    export RECORD_COLOR='$RECORD_COLOR'
    export RECORD_DEPTH='$RECORD_DEPTH'
    export DEPTH_WIDTH='$DEPTH_WIDTH'
    export DEPTH_HEIGHT='$DEPTH_HEIGHT'
    export V_CMD_MPS='$V_CMD_MPS'
    export SCENE_RETRY_BUDGET='${SCENE_RETRY_BUDGET:-}'
    export GOAL_NO_MOTION_TIMEOUT='${GOAL_NO_MOTION_TIMEOUT:-}'
    export GOAL_STALL_TIMEOUT='${GOAL_STALL_TIMEOUT:-}'
    export GOAL_MOVEMENT_EPS='${GOAL_MOVEMENT_EPS:-}'
    export GOAL_PROGRESS_EPS='${GOAL_PROGRESS_EPS:-}'
    export GOAL_STALL_SPEED='${GOAL_STALL_SPEED:-}'
    export TARGET_EXCLUDE_RADIUS='${TARGET_EXCLUDE_RADIUS:-}'
    export NAV_EVAL_DIR='${NAV_EVAL_DIR:-}'
    export GROUP_TIMEOUT='${GROUP_TIMEOUT:-}'
    export RENDERER_SERVICE_URL='$RENDERER_SERVICE_URL'
    export RENDERER_SERVICE_CONTAINER='$RENDERER_SERVICE_CONTAINER'
    export RENDERER_NETWORK='$RENDERER_NETWORK'
    export RENDERER_READY_TIMEOUT='${RENDERER_READY_TIMEOUT:-}'
    cd /workspace/ZeroFoundry/pipelines/scene2data/runtime && exec bash session.sh start
" <&3 &
COLLECT_PID=$!

if [ "$RVIZ_EXTERNAL" -eq 1 ]; then
    if ! bash "$RUNTIME_ROOT/utils/rviz_sidecar.sh" start \
        --name "$RVIZ_SIDECAR_NAME" \
        --ros-master-uri "http://$CONTAINER_IP:11311" \
        --rviz-config "$REPO_ROOT/pipelines/scene2data/vendor/SUPER/src/super_planner/rviz/collect.rviz" \
        --image "$CONTAINER_IMAGE" \
        --display "${DISPLAY:-}" \
        --repo-root "$REPO_ROOT"; then
        echo "[rviz] 警告: RViz sidecar 启动失败，采集继续" >&2
    fi
fi

COLLECT_EXIT_CODE=0
while true; do
    wait "$COLLECT_PID"
    COLLECT_EXIT_CODE=$?
    kill -0 "$COLLECT_PID" 2>/dev/null || break
done
exec 3<&-
trap - INT TERM HUP

exit "${SIGNAL_EXIT_CODE:-$COLLECT_EXIT_CODE}"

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
    enrich)
        shift
        # 默认读 .envs/vllm.env; --env <name> 可选切到 .envs/<name>.env (多服务器时用)
        # ssh / api 由文件里的 MODE 参数决定: ssh=建隧道, api=直连 INFERENCE_BASE_URL
        ENV_NAME="vllm"
        PY_ARGS=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --env) ENV_NAME="$2"; shift 2 ;;
                *) PY_ARGS+=("$1"); shift ;;
            esac
        done

        PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
        ENV_FILE="$PROJECT_ROOT/.envs/${ENV_NAME}.env"
        if [ -f "$ENV_FILE" ]; then
            echo "[enrich] 读取配置: $ENV_FILE (MODE=${MODE:-ssh})"
            set -a; source "$ENV_FILE"; set +a
            export NO_PROXY="localhost,127.0.0.1,$NO_PROXY"

            if [ "${MODE:-ssh}" = "ssh" ]; then
                # 自建 vllm: 建 SSH 隧道, Python 连本地转发口
                if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
                    echo "[tunnel] 本地端口 ${PORT} 已在监听，复用已有隧道"
                else
                    echo "[tunnel] ${SSH_USER}@${SSH_HOST}: 本地 ${PORT} → 远程 ${PORT}"
                    if [ -n "$SSH_PASS" ]; then
                        sshpass -p "$SSH_PASS" ssh -fN -L "${PORT}:localhost:${PORT}" "${SSH_USER}@${SSH_HOST}" || echo "[tunnel] 建立失败，将跳过丰富化"
                    else
                        ssh -fN -L "${PORT}:localhost:${PORT}" "${SSH_USER}@${SSH_HOST}" || echo "[tunnel] 建立失败，将跳过丰富化"
                    fi
                fi
                export INFERENCE_HOST="localhost"
                export INFERENCE_PORT="${PORT}"
            else
                # api 模式: 直连云端 (走 INFERENCE_BASE_URL), 不建隧道
                echo "[enrich] api 模式，直连云端: ${INFERENCE_BASE_URL:-(未设置 INFERENCE_BASE_URL)}"
            fi
        else
            echo "[enrich] 未找到 $ENV_FILE，跳过隧道 (服务不可用则沿用原始 prompts)"
        fi

        PY="${PYTHON_DIR:-python3}"
        env http_proxy="" https_proxy="" "$PY" "$TOOLS_DIR/prompts_enricher.py" "${PY_ARGS[@]}"
        ;;
    *)
        echo "用法: data_manager.sh {scan|move|update|organize|index|check|enrich} [参数...]" >&2
        exit 1
        ;;
esac

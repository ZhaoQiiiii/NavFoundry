#!/bin/bash
set -euo pipefail

# 查看数据集预览页；本地直接起静态服务，远端通过 SSH 端口转发访问。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLLECTION_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$COLLECTION_ROOT/../.." && pwd)"
RUNTIME_ROOT="$COLLECTION_ROOT/runtime"

# 远端 SSH 主机；需要换机器时只改这一行。
REMOTE_HOST="2a100"

usage() {
    cat <<'EOF'
用法: view.sh [选项]

远端查看:
  bash pipelines/scene2data/scripts/view.sh --remote \
    --config pipelines/scene2data/configs/zerowam.yaml

本地查看:
  bash pipelines/scene2data/scripts/view.sh --local \
    --config pipelines/scene2data/configs/base.yaml

选项:
  --remote            远端模式；SSH 主机使用脚本内 REMOTE_HOST="2a100"
  --local             本地模式；不启动 SSH，也不访问远端
  --port PORT         首选本地/远端端口，默认 8765；被占用时自动顺延
  --dataset-dir DIR   数据集目录；默认从 --config 的 data_output_dir/dataset.name 推导
  --source-dir DIR    3dgs.ply 源数据集目录；默认从 --config 的 collection.dataset_path 推导
  --serve-root DIR    HTTP 根目录；默认取 dataset-dir 与 source-dir 的公共父目录
  --config FILE       采集 YAML（必须在 pipelines/scene2data/configs/ 下）
  --no-open           不自动打开浏览器
  --dry-run           只打印 serve_root 和首选 review.html URL
  -h, --help          显示本帮助

目录下必须有 review.html；生成方式:
  python pipelines/scene2data/tools/data_manager/preview_builder.py \
    --dataset-dir DIR --source-dir SRC --output DIR/review.html
EOF
}

die() {
    echo "错误: $*" >&2
    exit 2
}

shell_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

CONFIG_FILE=""
HOST=""
MODE=""
PORT=8765
DATASET_DIR=""
SOURCE_DIR=""
SERVE_ROOT=""
NO_OPEN=0
DRY_RUN=0
ORIGINAL_ARGS=("$@")

while [ "$#" -gt 0 ]; do
    case "$1" in
        --remote)
            [ "$MODE" = "local" ] && die "--remote 与 --local 互斥"
            MODE="remote"
            shift
            ;;
        --local)
            [ "$MODE" = "remote" ] && die "--remote 与 --local 互斥"
            MODE="local"
            shift
            ;;
        --port)
            [ "$#" -ge 2 ] || die "--port 需要端口号"
            PORT="$2"
            shift 2
            ;;
        --dataset-dir)
            [ "$#" -ge 2 ] || die "--dataset-dir 需要目录"
            DATASET_DIR="$2"
            shift 2
            ;;
        --source-dir)
            [ "$#" -ge 2 ] || die "--source-dir 需要目录"
            SOURCE_DIR="$2"
            shift 2
            ;;
        --serve-root)
            [ "$#" -ge 2 ] || die "--serve-root 需要目录"
            SERVE_ROOT="$2"
            shift 2
            ;;
        --config)
            [ "$#" -ge 2 ] || die "--config 需要文件路径"
            CONFIG_FILE="$2"
            shift 2
            ;;
        --no-open)
            NO_OPEN=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "未知参数: $1（用 --help 查看用法）"
            ;;
    esac
done

case "$PORT" in
    ''|*[!0-9]*) die "--port 必须是数字: $PORT" ;;
esac

[ -n "$MODE" ] || MODE="local"

if [ -z "$CONFIG_FILE" ]; then
    if [ "$MODE" = "remote" ]; then
        default_config="$COLLECTION_ROOT/configs/zerowam.yaml"
    else
        default_config="$COLLECTION_ROOT/configs/base.yaml"
    fi
    if [ -f "$default_config" ]; then
        CONFIG_FILE="$default_config"
    fi
fi

if [ -n "$CONFIG_FILE" ]; then
    source "$RUNTIME_ROOT/utils/entry_config.sh"
    parse_collect_config --config "$CONFIG_FILE"
    if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
        exec bash "$REPO_ROOT/pipelines/scene2data/runtime/utils/config_entry.sh" exec "$0" "${ORIGINAL_ARGS[@]}"
    fi
    DATASET_DIR="${DATASET_DIR:-$DATA_OUTPUT_DIR/$DATASET_NAME}"
    if [ -z "$SOURCE_DIR" ] && [ -n "${DATASETS_DIR:-}" ]; then
        SOURCE_DIR="$DATASETS_DIR/$DATASET_NAME"
    fi
fi

if [ "$MODE" = "remote" ]; then
    HOST="$REMOTE_HOST"
fi

[ -n "$DATASET_DIR" ] || die "需要 --dataset-dir，或用 --config 推导数据集目录"
DATASET_DIR="$(realpath -m "$DATASET_DIR")"
if [ -n "$SOURCE_DIR" ]; then
    SOURCE_DIR="$(realpath -m "$SOURCE_DIR")"
fi

review_file="$DATASET_DIR/review.html"
if [ "$MODE" = "remote" ]; then
    if ! ssh "$HOST" "test -f $(shell_quote "$review_file")"; then
        die "远端找不到 $review_file；先运行 preview_builder.py 生成"
    fi
else
    if [ ! -f "$review_file" ]; then
        die "找不到 $review_file；先运行 preview_builder.py 生成"
    fi
fi

if [ -z "$SERVE_ROOT" ]; then
    if [ -n "$SOURCE_DIR" ]; then
        SERVE_ROOT="$(python3 - "$DATASET_DIR" "$SOURCE_DIR" <<'PY'
import os
import sys
print(os.path.commonpath([os.path.abspath(path) for path in sys.argv[1:]]))
PY
)"
    else
        SERVE_ROOT="$DATASET_DIR"
    fi
else
    SERVE_ROOT="$(realpath -m "$SERVE_ROOT")"
fi

case "$DATASET_DIR" in
    "$SERVE_ROOT"/*) url_path="${DATASET_DIR#"$SERVE_ROOT"/}/review.html" ;;
    *) die "dataset-dir 必须位于 serve-root 下: $DATASET_DIR" ;;
esac

make_url() {
    printf 'http://127.0.0.1:%s/%s' "$1" "$url_path"
}

url="$(make_url "$PORT")"
if [ "$DRY_RUN" = 1 ]; then
    echo "mode: $MODE"
    if [ "$MODE" = "remote" ]; then
        echo "host: $HOST"
    fi
    echo "serve_root: $SERVE_ROOT"
    echo "dataset_dir: $DATASET_DIR"
    echo "url: $url"
    exit 0
fi

url_has_preview() {
    local candidate="$1"
    curl -fsS --max-time 2 "$candidate" >/dev/null 2>&1 || return 1
    curl -fsS --max-time 2 -X OPTIONS "$candidate" >/dev/null 2>&1
}

pick_local_port() {
    python3 - "$1" <<'PY'
import socket
import sys

start = int(sys.argv[1])
for port in range(start, start + 200):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        continue
    sock.close()
    print(port)
    raise SystemExit(0)
raise SystemExit(1)
PY
}

pick_remote_port() {
    ssh "$HOST" "python3 -" "$1" <<'PY'
import socket
import sys

start = int(sys.argv[1])
for port in range(start, start + 200):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        continue
    sock.close()
    print(port)
    raise SystemExit(0)
raise SystemExit(1)
PY
}

remote_url_ready() {
    local candidate_port="$1"
    ssh "$HOST" "python3 -" "$candidate_port" "$url_path" <<'PY' >/dev/null 2>&1
import sys
import urllib.request

base = "http://127.0.0.1:%s/%s" % (sys.argv[1], sys.argv[2].lstrip("/"))
try:
    with urllib.request.urlopen(base, timeout=2) as response:
        if response.status != 200:
            raise SystemExit(1)
    request = urllib.request.Request(base, method="OPTIONS")
    with urllib.request.urlopen(request, timeout=2) as response:
        if response.status not in (200, 204):
            raise SystemExit(1)
except Exception:
    raise SystemExit(1)
PY
}

open_browser() {
    if [ "$NO_OPEN" = 1 ]; then
        return 0
    fi
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$url" >/dev/null 2>&1 &
    elif command -v open >/dev/null 2>&1; then
        open "$url" >/dev/null 2>&1 || true
    else
        echo "请手动在浏览器打开: $url"
    fi
}

wait_for_url() {
    local attempt
    for attempt in $(seq 1 40); do
        if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 0.25
    done
    return 1
}

TUNNEL_PID=""
SERVER_PID=""
REMOTE_PID=""
REMOTE_SERVER_FILE=""
STARTED_REMOTE=0

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [ -n "$TUNNEL_PID" ]; then
        kill "$TUNNEL_PID" 2>/dev/null || true
    fi
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
    fi
    if [ -n "$REMOTE_PID" ]; then
        ssh "$HOST" "kill $(shell_quote "$REMOTE_PID") 2>/dev/null; rm -f $(shell_quote "$REMOTE_SERVER_FILE")" >/dev/null 2>&1 || true
    fi
    exit "$status"
}
trap cleanup EXIT INT TERM

local_server="$COLLECTION_ROOT/tools/data_manager/preview_server.py"
[ -f "$local_server" ] || die "找不到 $local_server"

if [ "$MODE" = "remote" ]; then
    if url_has_preview "$(make_url "$PORT")"; then
        url="$(make_url "$PORT")"
        echo "远端预览已在运行: $url"
        open_browser
        exit 0
    fi

    local_port="$(pick_local_port "$PORT")" || die "从 $PORT 起没有可用本地端口"
    if remote_url_ready "$PORT"; then
        remote_port="$PORT"
    else
        remote_port="$(pick_remote_port "$PORT")" || die "从 $PORT 起没有可用远端端口"
        remote_log="/tmp/scene2data-view-$remote_port.log"
        REMOTE_SERVER_FILE="/tmp/scene2data-preview-server-$remote_port.py"
        ssh "$HOST" "cat > $(shell_quote "$REMOTE_SERVER_FILE")" < "$local_server"
        REMOTE_PID="$(ssh "$HOST" \
            "setsid python3 $(shell_quote "$REMOTE_SERVER_FILE") --directory $(shell_quote "$SERVE_ROOT") --port $(shell_quote "$remote_port") --bind 127.0.0.1 >$(shell_quote "$remote_log") 2>&1 </dev/null & echo \$!")"
        STARTED_REMOTE=1
        remote_ready=0
        for _ in $(seq 1 40); do
            if remote_url_ready "$remote_port"; then
                remote_ready=1
                break
            fi
            sleep 0.25
        done
        if [ "$remote_ready" = 0 ]; then
            die "远端静态服务启动失败，查看 $remote_log"
        fi
    fi

    url="$(make_url "$local_port")"
    if ! curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
        ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
            -L "127.0.0.1:$local_port:127.0.0.1:$remote_port" "$HOST" &
        TUNNEL_PID=$!
        if ! wait_for_url; then
            die "SSH 端口转发未就绪: $url"
        fi
    fi

    echo "远端预览: $url"
    open_browser
    if [ -n "$TUNNEL_PID" ]; then
        echo "按 Ctrl-C 停止端口转发"
        wait "$TUNNEL_PID"
    elif [ "$STARTED_REMOTE" = 1 ]; then
        echo "按 Ctrl-C 停止远端静态服务"
        while :; do sleep 3600; done
    fi
    exit 0
fi

if [ "$MODE" = "local" ]; then
if url_has_preview "$(make_url "$PORT")"; then
    url="$(make_url "$PORT")"
    echo "本地预览已在运行: $url"
    open_browser
    exit 0
fi

PORT="$(pick_local_port "$PORT")" || die "从 $PORT 起没有可用本地端口"
url="$(make_url "$PORT")"
python3 "$local_server" --directory "$SERVE_ROOT" --port "$PORT" \
    --bind 127.0.0.1 >"/tmp/scene2data-view-$PORT.log" 2>&1 &
SERVER_PID=$!
if ! wait_for_url; then
    die "本地静态服务启动失败，查看 /tmp/scene2data-view-$PORT.log"
fi

echo "本地预览: $url"
open_browser
echo "按 Ctrl-C 停止本地静态服务"
wait "$SERVER_PID"
fi

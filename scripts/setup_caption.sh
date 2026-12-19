#!/usr/bin/env bash
# 配置自动 caption 使用的 VLM endpoint/model 与 API key。
# 非敏感配置写入 .envs/caption_vlm.json；API key 只写入 Git ignored 的
# .envs/caption.env（chmod 600），不会进入 YAML/JSON/日志。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="$REPO_ROOT/.envs"
VLM_CONFIG="$ENV_DIR/caption_vlm.json"
CAPTION_ENV="$ENV_DIR/caption.env"
API_KEY_ENV="NAV_FOUNDRY_CAPTION_API_KEY"

usage() {
    cat <<'EOF'
用法: scripts/setup_caption.sh [--non-interactive | --check | --help]

  --non-interactive  不提示输入，读取环境变量或已有配置：
                     NAV_FOUNDRY_CAPTION_ENDPOINT
                     NAV_FOUNDRY_CAPTION_MODEL
                     NAV_FOUNDRY_CAPTION_API_KEY
  --check            检查 .envs/caption_vlm.json 与 .envs/caption.env 是否有效
  --help             显示帮助

默认交互式运行：询问 VLM endpoint、model 和 API key（隐藏输入）。
生成文件：
  .envs/caption_vlm.json  （非敏感配置，Git ignored）
  .envs/caption.env       （API key 环境变量，chmod 600，Git ignored）
EOF
}

resolve_python() {
    if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
        printf '%s\n' "$REPO_ROOT/.venv/bin/python"
    elif [ -x "$REPO_ROOT/pipelines/scene2data/.venv/bin/python" ]; then
        printf '%s\n' "$REPO_ROOT/pipelines/scene2data/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        command -v python3
    elif command -v python >/dev/null 2>&1; then
        command -v python
    else
        return 1
    fi
}

read_json_string() {
    local key="$1"
    if [ ! -f "$VLM_CONFIG" ]; then
        return 0
    fi
    "$PYTHON" - "$VLM_CONFIG" "$key" <<'PY'
import json
import sys
from pathlib import Path

try:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(0)
value = payload.get(sys.argv[2]) if isinstance(payload, dict) else None
if isinstance(value, str):
    print(value)
PY
}

read_existing_key() {
    if [ ! -f "$CAPTION_ENV" ]; then
        return 0
    fi
    (
        set +u
        set -a
        # shellcheck disable=SC1090
        . "$CAPTION_ENV" >/dev/null 2>&1 || true
        set +a
        printf '%s' "${!API_KEY_ENV:-}"
    )
}

check_caption_config() {
    if [ ! -f "$VLM_CONFIG" ]; then
        echo "错误: 缺少 $VLM_CONFIG；请先运行 scripts/setup_caption.sh" >&2
        return 1
    fi
    if [ ! -f "$CAPTION_ENV" ]; then
        echo "错误: 缺少 $CAPTION_ENV；请先运行 scripts/setup_caption.sh" >&2
        return 1
    fi
    if ! PYTHON="$(resolve_python)"; then
        echo "错误: 未找到 Python 3 解释器" >&2
        return 1
    fi
    (
        set -a
        # shellcheck disable=SC1090
        . "$CAPTION_ENV"
        set +a
        PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
            "$PYTHON" - "$VLM_CONFIG" <<'PY'
import os
import sys
from pathlib import Path

from shared.sequence_caption import load_vlm_config

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
config = load_vlm_config(path)
key = os.environ.get(config.get("api_key_env")
                     or "NAV_FOUNDRY_CAPTION_API_KEY", "").strip()
if not key:
    raise SystemExit("caption API key missing")
if key in text:
    raise SystemExit("API key must not be stored in caption_vlm.json")
print("caption config OK: %s (%s)" % (config["model"], config["endpoint"]))
PY
    )
}

NON_INTERACTIVE=0
CHECK_ONLY=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --non-interactive) NON_INTERACTIVE=1; shift ;;
        --check) CHECK_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "错误: 未知参数 $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$CHECK_ONLY" -eq 1 ]; then
    check_caption_config
    exit $?
fi

if ! PYTHON="$(resolve_python)"; then
    echo "错误: 未找到 Python 3 解释器" >&2
    exit 2
fi

mkdir -p "$ENV_DIR"
chmod 700 "$ENV_DIR"

EXISTING_ENDPOINT="$(read_json_string endpoint)"
EXISTING_MODEL="$(read_json_string model)"
EXISTING_KEY="$(read_existing_key)"
DEFAULT_ENDPOINT="${NAV_FOUNDRY_CAPTION_ENDPOINT:-$EXISTING_ENDPOINT}"
DEFAULT_MODEL="${NAV_FOUNDRY_CAPTION_MODEL:-$EXISTING_MODEL}"
DEFAULT_KEY="${NAV_FOUNDRY_CAPTION_API_KEY:-$EXISTING_KEY}"

if [ "$NON_INTERACTIVE" -eq 1 ]; then
    endpoint="$DEFAULT_ENDPOINT"
    model="$DEFAULT_MODEL"
    api_key="$DEFAULT_KEY"
else
    if [ -n "$DEFAULT_ENDPOINT" ]; then
        read -r -p "VLM endpoint [$DEFAULT_ENDPOINT]: " input
    else
        read -r -p "VLM endpoint (e.g. https://host/v1/chat/completions): " input
    fi
    endpoint="${input:-$DEFAULT_ENDPOINT}"

    if [ -n "$DEFAULT_MODEL" ]; then
        read -r -p "VLM model [$DEFAULT_MODEL]: " input
    else
        read -r -p "VLM model (e.g. qwen3-30b-a3b): " input
    fi
    model="${input:-$DEFAULT_MODEL}"

    if [ -n "$DEFAULT_KEY" ]; then
        read -r -s -p "API key [Enter keeps existing]: " input
    else
        read -r -s -p "API key: " input
    fi
    echo
    api_key="${input:-$DEFAULT_KEY}"
fi

if [ -z "$endpoint" ]; then
    echo "错误: VLM endpoint 不能为空" >&2
    exit 2
fi
case "$endpoint" in
    http://*|https://*) ;;
    *)
        echo "错误: VLM endpoint 必须以 http:// 或 https:// 开头" >&2
        exit 2
        ;;
esac
if [ -z "$model" ]; then
    echo "错误: VLM model 不能为空" >&2
    exit 2
fi
if [ -z "$api_key" ]; then
    echo "错误: API key 不能为空" >&2
    exit 2
fi

CAPTION_ENDPOINT_VALUE="$endpoint" \
CAPTION_MODEL_VALUE="$model" \
"$PYTHON" - "$VLM_CONFIG" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
existing = {}
if path.is_file():
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict):
        existing = payload

config = {}
for key in ("frame_count", "max_side", "temperature", "timeout",
            "disable_thinking"):
    if key in existing:
        config[key] = existing[key]
config.setdefault("frame_count", 6)
config.setdefault("max_side", 640)
config.setdefault("temperature", 0.0)
config.setdefault("timeout", 120)
payload = {
    "endpoint": os.environ["CAPTION_ENDPOINT_VALUE"].strip(),
    "model": os.environ["CAPTION_MODEL_VALUE"].strip(),
    "api_key_env": "NAV_FOUNDRY_CAPTION_API_KEY",
}
for key in ("frame_count", "max_side", "temperature", "timeout",
            "disable_thinking"):
    if key in config:
        payload[key] = config[key]
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8")
os.replace(temporary, path)
PY
chmod 600 "$VLM_CONFIG"

(
    umask 077
    temporary="$CAPTION_ENV.tmp.$$"
    write_env_py="$(cat <<'PY'
import sys
from pathlib import Path

key = sys.stdin.read()
escaped = key.replace("'", "'\\''")
Path(sys.argv[1]).write_text(
    "export %s='%s'\n" % (sys.argv[2], escaped), encoding="utf-8")
PY
)"
    printf '%s' "$api_key" | "$PYTHON" -c "$write_env_py" \
        "$temporary" "$API_KEY_ENV"
    chmod 600 "$temporary"
    mv -f "$temporary" "$CAPTION_ENV"
)

echo "已写入:"
echo "  $VLM_CONFIG"
echo "  $CAPTION_ENV (chmod 600)"
echo "环境文件已由 collect.sh / run.sh 自动加载。"
echo "可用 scripts/setup_caption.sh --check 校验。"

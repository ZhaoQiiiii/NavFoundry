#!/bin/bash

# 派生路径：不来自 YAML，按仓库布局计算。
CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../.." && pwd)"
COLLECTION_ROOT="$CONFIG_DIR"
SCRIPTS_ROOT="$COLLECTION_ROOT/scripts"
RUNTIME_ROOT="$COLLECTION_ROOT/runtime"
TOOLS_ROOT="$COLLECTION_ROOT/tools"
REPO_MOUNT_TARGET="/workspace/ZeroFoundry"
COLLECTION_VENV="/opt/zero-foundry"
export REPO_ROOT COLLECTION_ROOT SCRIPTS_ROOT RUNTIME_ROOT TOOLS_ROOT CONFIG_DIR
export REPO_MOUNT_TARGET COLLECTION_VENV

# 配置文件选择器；默认 base.yaml。跨进程传递时不参与字段级取值。
COLLECTION_CONFIG="$(realpath -m "${COLLECTION_CONFIG:-$CONFIG_DIR/configs/base.yaml}")"
export COLLECTION_CONFIG

CONFIGS_ROOT="$CONFIG_DIR/configs"
WITHIN_ARGS=()
case "$COLLECTION_CONFIG" in
    "$CONFIGS_ROOT"/*) WITHIN_ARGS=(--within "$CONFIGS_ROOT") ;;
esac

COLLECTION_PYTHON_BIN=""
if [ -x "$COLLECTION_ROOT/.venv/bin/python3" ] \
    && "$COLLECTION_ROOT/.venv/bin/python3" -c 'import yaml' >/dev/null 2>&1; then
    COLLECTION_PYTHON_BIN="$COLLECTION_ROOT/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1 \
    && python3 -c 'import yaml' >/dev/null 2>&1; then
    COLLECTION_PYTHON_BIN="python3"
elif [ -x "$COLLECTION_VENV/bin/python3" ] \
    && "$COLLECTION_VENV/bin/python3" -c 'import yaml' >/dev/null 2>&1; then
    COLLECTION_PYTHON_BIN="$COLLECTION_VENV/bin/python3"
else
    echo "错误: 需要 PyYAML（python3 -m pip install pyyaml 或 python3-yaml）" >&2
    exit 2
fi

# 可选字段不写时必须保持未设置，不能继承调用者的同名环境变量。
unset TARGETS_NUM

if ! config_output="$("$COLLECTION_PYTHON_BIN" "$RUNTIME_ROOT/utils/read_config.py" \
    "${WITHIN_ARGS[@]+"${WITHIN_ARGS[@]}"}" "$COLLECTION_CONFIG")"; then
    exit 2
fi
eval "$config_output"

# YAML 值统一导出为 CFG_*；这里展开为无前缀的生效变量。
# 只有明确允许运行时覆盖的变量保留调用者已设置的同名环境变量，其余以 YAML 为准。
CONFIG_RUNTIME_OVERRIDES=" VISUALIZATION_MODE LIDAR_RENDER_ENABLED TARGET_SCENE_NAME RECORD_COLOR RECORD_DEPTH CAPTURE_FPS MAX_SCENES_NUM TARGET_TYPE TARGETS_NUM TASK_GROUPS_NUM GSPLAT_PARAMS "
for cfg_name in $(compgen -v CFG_); do
    name="${cfg_name#CFG_}"
    if [[ " $CONFIG_RUNTIME_OVERRIDES " == *" $name "* ]] && [[ -n "${!name:-}" ]]; then
        :
    else
        printf -v "$name" '%s' "${!cfg_name}"
    fi
    export "$name"
done
unset CONFIG_RUNTIME_OVERRIDES

# 深度是必需数据；运行时的 RECORD_DEPTH=False 覆盖必须在启动容器前被拒绝。
case "${RECORD_DEPTH:-}" in
    True|true|1) ;;
    *)
        echo "错误: RECORD_DEPTH 只能为 True/true/1（深度是必需数据）" >&2
        exit 2
        ;;
esac

# data_output_dir 为空时落到 collection 根目录下的 data。
if [ -z "${DATA_OUTPUT_DIR:-}" ]; then
    DATA_OUTPUT_DIR="$COLLECTION_ROOT/data"
fi
export DATA_OUTPUT_DIR

# 渲染器服务（service 是唯一模式）。
RENDERER_NETWORK="${RENDERER_NETWORK:-zero-foundry-render}"
RENDERER_SERVICE_CONTAINER="${RENDERER_SERVICE_CONTAINER:-zero-foundry-robokit-service}"
RENDERER_LOG_DIR="${RENDERER_LOG_DIR:-$COLLECTION_ROOT/logs/renderer-service}"
RENDERER_SERVICE_PORT="${RENDERER_SERVICE_PORT:-8080}"
RENDERER_SERVICE_MAX_SESSIONS="${RENDERER_SERVICE_MAX_SESSIONS:-2}"
RENDERER_SERVICE_URL="${RENDERER_SERVICE_URL:-http://${RENDERER_SERVICE_CONTAINER}:${RENDERER_SERVICE_PORT}}"
export RENDERER_NETWORK RENDERER_SERVICE_CONTAINER
export RENDERER_LOG_DIR RENDERER_SERVICE_PORT RENDERER_SERVICE_MAX_SESSIONS
export RENDERER_SERVICE_URL

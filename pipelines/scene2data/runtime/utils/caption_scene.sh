#!/bin/bash

# 对一个已完成场景调用 shared.sequence_caption；由调用方决定是否忽略失败。
run_scene_caption() {
    local scene_dir="$1"
    local rc=0
    if [ -z "${CAPTION_VLM_CONFIG:-}" ]; then
        echo "[Caption] 警告: CAPTION_VLM_CONFIG 未配置；请运行 scripts/setup_caption.sh" >&2
        return 2
    fi
    if [ ! -d "$scene_dir" ]; then
        return 0
    fi
    local args=()
    case "${CAPTION_FORCE:-False}" in
        True|true|1) args+=(--force) ;;
    esac
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
        "$COLLECTION_PYTHON_BIN" -m shared.sequence_caption generate \
        --dataset-dir "$scene_dir" \
        --vlm-config "$CAPTION_VLM_CONFIG" \
        "${args[@]+"${args[@]}"}" \
        || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "[Caption] 警告: 场景 caption 生成失败 (exit $rc): $scene_dir" >&2
    fi
    return "$rc"
}

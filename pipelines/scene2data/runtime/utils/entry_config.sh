#!/bin/bash

# --config 解析供 collect.sh 使用；调用方需先设置 REPO_ROOT。
# 解析结果留在 COLLECT_ARGS；指定 --config 时导出 COLLECTION_CONFIG。

parse_collect_config() {
    local config_file=""
    COLLECT_ARGS=()
    COLLECT_BATCH_MODE=0
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --batch)
                COLLECT_BATCH_MODE=1
                shift
                ;;
            --config)
                if [ "$#" -lt 2 ]; then
                    echo "错误: --config 需要文件路径" >&2
                    return 2
                fi
                config_file="$2"
                shift 2
                ;;
            --config=*)
                config_file="${1#--config=}"
                shift
                ;;
            *)
                COLLECT_ARGS+=("$1")
                shift
                ;;
        esac
    done

    if [ -n "$config_file" ]; then
        local candidate="$config_file"
        config_file="$(realpath "$candidate" 2>/dev/null)" || {
            echo "错误: 配置文件不存在: $candidate" >&2
            return 2
        }
        local configs_root="$REPO_ROOT/pipelines/scene2data/configs"
        case "$config_file" in
            "$configs_root"/*) ;;
            *)
                echo "错误: 配置文件必须位于 $configs_root 下: $config_file" >&2
                return 2
                ;;
        esac
        export COLLECTION_CONFIG="$config_file"
    fi
}

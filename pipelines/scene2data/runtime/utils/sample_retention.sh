#!/bin/bash

# 只保留已发布成功的样本；失败轮次不能把前面成功的目录一起删掉。
remove_incomplete_samples() {
    local collect_dir="${1:-}"
    local dir name
    [ -d "$collect_dir" ] || return 0
    for dir in "$collect_dir"/*; do
        [ -d "$dir" ] || continue
        name="$(basename "$dir")"
        [[ "$name" =~ ^[0-9]+$ ]] || continue
        if [ -f "$dir/saver_result.json" ] && \
           grep -q '"status":"ok"' "$dir/saver_result.json" 2>/dev/null; then
            continue
        fi
        echo "[$(date)] 删除未完成样本: $dir"
        rm -rf "$dir"
    done
}

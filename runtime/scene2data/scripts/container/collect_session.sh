#!/bin/bash
set -euo pipefail
# 独立进程组使无 TTY 场景也能将中断传递到整个采集脚本树
STATE="/tmp/zero-foundry-collection-$(id -u)"
[[ ! -L "$STATE" ]] || { echo "错误: 采集状态目录不能是符号链接" >&2; exit 1; }
umask 077
mkdir -p "$STATE"
[[ -O "$STATE" ]] || exit 1
chmod 700 "$STATE"
alive() {
    local stat
    [[ -r "$STATE/process" ]] || return 1
    read -r pid stamp < "$STATE/process"
    [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
    stat=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1
    [[ "$(awk '{print $22}' <<< "$stat")" == "$stamp" && "$(awk '{print $3}' <<< "$stat")" != Z ]]
}
case "${1:-}" in
    start)
        if alive; then echo "错误: 采集进程仍在运行" >&2; exit 1; fi
        SCRIPTS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
        # 后台 shell 可能继承 SIGINT=IGNORE，必须在 exec bash 前恢复默认处理
        exec setsid --wait python3 -c '
import os, pathlib, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGQUIT, signal.SIG_DFL)
stamp = pathlib.Path("/proc/self/stat").read_text().split()[21]
pathlib.Path(sys.argv[1], "process").write_text(f"{os.getpid()} {stamp}\n")
os.execvp("bash", ["bash", sys.argv[2] + "/container/collect_dataset.sh"])
' "$STATE" "$SCRIPTS_ROOT"
        ;;
    stop)
        # 启动早期信号可能先于 PID 文件，短暂等待避免遗漏中断
        for attempt in {1..20}; do alive && break; sleep 0.1; done
        if alive; then
            kill -INT -- "-$pid" 2>/dev/null || true
            for attempt in {1..150}; do alive || break; sleep 0.1; done
            if alive; then
                kill -TERM -- "-$pid" 2>/dev/null || true
                for attempt in {1..30}; do alive || break; sleep 0.1; done
            fi
            if alive; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
        fi
        # 采集节点在 tmux 中，不属于脚本进程组
        tmux kill-session -t zero-foundry 2>/dev/null || true
        rm -f "$STATE/process"
        ;;
    is-running)
        if alive; then
            read -r pid stamp < "$STATE/process"
            echo "$pid"
            exit 0
        fi
        exit 1
        ;;
    *) echo "用法: collect_session.sh start|stop|is-running" >&2; exit 2 ;;
esac

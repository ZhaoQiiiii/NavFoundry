#!/bin/bash
# port_alloc.sh — renderer/bridge TCP 端口探测与预留。
# 只定义函数；source 时不产生副作用。
#
# 预留通过每端口一个 flock 文件实现，fd 留在当前 shell 中，进程退出即释放。
# 必须在当前 shell 调用分配函数，不能放进 $(...) / <(...)，否则子 shell 退出会释放锁。

ROBOKIT_PORT_LOCK_DIR="${ROBOKIT_PORT_LOCK_DIR:-${TMPDIR:-/tmp}/robokit-port-locks}"
ROBOKIT_PORT_SEARCH_LIMIT="${ROBOKIT_PORT_SEARCH_LIMIT:-100}"
ROBOKIT_RESERVED_FDS=()
ROBOKIT_PORTS=()

robokit_port_in_use() {
    local port="$1"
    timeout 1 bash -c "exec 3<>/dev/tcp/127.0.0.1/$port" >/dev/null 2>&1
}

robokit__close_fds() {
    local fd
    for fd in "$@"; do
        eval "exec ${fd}>&-" 2>/dev/null || true
    done
}

# robokit_reserve_ports PORT... — 显式预留给定端口；成功时设置 ROBOKIT_PORTS。
robokit_reserve_ports() {
    local -a granted_fds=()
    local -a granted_ports=()
    local port fd
    mkdir -p "$ROBOKIT_PORT_LOCK_DIR" 2>/dev/null || return 1
    for port in "$@"; do
        if ! [[ "$port" =~ ^[0-9]+$ ]] || [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
            robokit__close_fds "${granted_fds[@]}"
            return 1
        fi
        if robokit_port_in_use "$port"; then
            robokit__close_fds "${granted_fds[@]}"
            return 1
        fi
        if ! exec {fd}>"$ROBOKIT_PORT_LOCK_DIR/port-$port.lock"; then
            robokit__close_fds "${granted_fds[@]}"
            return 1
        fi
        if ! flock -n "$fd"; then
            robokit__close_fds "$fd" "${granted_fds[@]}"
            return 1
        fi
        granted_fds+=("$fd")
        granted_ports+=("$port")
    done
    ROBOKIT_RESERVED_FDS+=("${granted_fds[@]}")
    ROBOKIT_PORTS=("${granted_ports[@]}")
    return 0
}

# robokit_reserve_auto BASE COUNT — 从 BASE 起向上找一段空闲且未被锁定的端口。
robokit_reserve_auto() {
    local base="$1"
    local count="$2"
    local offset index
    local -a candidate=()
    [[ "$count" =~ ^[0-9]+$ ]] && [ "$count" -gt 0 ] || return 1
    for ((offset = 0; offset < ROBOKIT_PORT_SEARCH_LIMIT; offset++)); do
        [ $((base + offset + count - 1)) -le 65535 ] || break
        candidate=()
        for ((index = 0; index < count; index++)); do
            candidate+=("$((base + offset + index))")
        done
        if robokit_reserve_ports "${candidate[@]}"; then
            return 0
        fi
    done
    return 1
}

# robokit_hold_reservations CONTAINER — detach 模式：后台等待容器结束，继承并保持锁 fd。
robokit_hold_reservations() {
    local container="$1"
    [ "${#ROBOKIT_RESERVED_FDS[@]}" -gt 0 ] || return 0
    setsid bash -c 'while [ "$(docker inspect -f "{{.State.Running}}" "$1" 2>/dev/null)" = "true" ]; do sleep 2; done' _ "$container" >/dev/null 2>&1 &
}

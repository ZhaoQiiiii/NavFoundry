#!/bin/bash
# Test the renderer port allocator with real listeners and concurrent reservations.
set -uo pipefail

LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/port_alloc.sh"
[ -f "$LIB" ] || { echo "FAIL: missing $LIB"; exit 1; }
# shellcheck source=port_alloc.sh
source "$LIB"

LISTENERS=()
OUT1="/tmp/robokit_port_alloc_test.out1"
cleanup() {
    local pid
    for pid in "${LISTENERS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    rm -f "$OUT1"
}
trap cleanup EXIT

fail() {
    echo "FAIL: $*"
    exit 1
}

listen() {
    python3 -m http.server "$1" --bind 127.0.0.1 >/dev/null 2>&1 &
    LISTENERS+=("$!")
    sleep 0.5
}

echo "== probe =="
robokit_port_in_use 19190 && fail "19190 unexpectedly in use"
listen 19190
robokit_port_in_use 19190 || fail "19190 should be in use"

echo "== auto allocation skips occupied port =="
listen 19191
robokit_reserve_auto 19191 2 || fail "auto allocation failed"
[ "${ROBOKIT_PORTS[*]}" = "19192 19193" ] || fail "expected 19192 19193, got ${ROBOKIT_PORTS[*]}"

echo "== explicit busy port fails =="
listen 19194
robokit_reserve_ports 19194 19195 && fail "explicit busy port should fail"

echo "== concurrent allocation is disjoint =="
bash -c 'source "$1"; robokit_reserve_auto 19200 2 || exit 1; echo "${ROBOKIT_PORTS[*]}"; sleep 3' _ "$LIB" >"$OUT1" &
holder=$!
sleep 0.5
robokit_reserve_auto 19200 2 || fail "second concurrent allocation failed"
second=" ${ROBOKIT_PORTS[*]} "
wait "$holder" || fail "holder allocation failed"
first=" $(cat "$OUT1") "
[ "$second" != "$first" ] || fail "concurrent allocations overlapped: $first"

echo "PASS"

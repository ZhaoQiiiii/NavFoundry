#!/bin/bash

# record.json 发布状态判定；retention、scene 统计和 group 完成检查共用。
record_is_ok() {
    [ -n "${1:-}" ] || return 1
    python3 - "$1" <<'PY'
import json
import sys

try:
    payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(
    0 if isinstance(payload, dict) and payload.get("status") == "ok" else 1)
PY
}

count_published_samples() {
    local root="${1:-}"
    if [ ! -d "$root" ]; then
        printf '0\n'
        return 0
    fi
    python3 - "$root" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
count = 0
for result in root.rglob("record.json"):
    try:
        payload = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if isinstance(payload, dict) and payload.get("status") == "ok":
        count += 1
print(count)
PY
}

#!/bin/bash
# 定位可用的 Python（需要 PyYAML），把配置加载交给 config_entry.py。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLLECTION_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

for python_bin in "$COLLECTION_ROOT/.venv/bin/python3" python3 /opt/zero-foundry/bin/python3; do
    if command -v "$python_bin" >/dev/null 2>&1 \
        && "$python_bin" -c 'import yaml' >/dev/null 2>&1; then
        exec "$python_bin" "$SCRIPT_DIR/config_entry.py" "$@"
    fi
done

echo "错误: 需要 PyYAML（python3 -m pip install pyyaml 或 python3-yaml）" >&2
exit 2

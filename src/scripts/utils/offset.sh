#!/bin/bash

# 从 task.txt 第一个 target 行的 disturb 生成统一扰动文件 offset.txt
# 用法: offset.sh <task_file>
# 输出文件: $OFFSET_FILE (默认 /tmp/offset.txt)
# 退出码: 0=成功, 1=参数不足/文件不存在

TASK_FILE="$1"

OFFSET_FILE="${OFFSET_FILE:-/tmp/offset.txt}"
rm -f "$OFFSET_FILE"

if [ -z "$TASK_FILE" ] || [ ! -f "$TASK_FILE" ]; then
    echo "[$(date)] offset.sh: task 文件不存在: $TASK_FILE" >&2
    exit 1
fi

# 检测 #C 头行, 确定第一个 target 的行号
DATA_OFFSET=1
FIRST_LINE=$(head -n 1 "$TASK_FILE")
if [[ "$FIRST_LINE" == "#C"* ]]; then
    DATA_OFFSET=2
fi

TARGET_LINE=$(sed -n "$((DATA_OFFSET + 1))p" "$TASK_FILE")
if [ -z "$TARGET_LINE" ]; then
    echo "[$(date)] offset.sh: task 文件行数不足" >&2
    exit 1
fi

# 从第一个 target 行取 disturb 生成随机偏移
DX=$(echo "$TARGET_LINE" | awk '{print $4}')
DY=$(echo "$TARGET_LINE" | awk '{print $5}')
DZ=$(echo "$TARGET_LINE" | awk '{print $6}')

OFF_X=$(python3 -c "import random; print(round(random.uniform(-$DX, $DX), 3))")
OFF_Y=$(python3 -c "import random; print(round(random.uniform(-$DY, $DY), 3))")
OFF_Z=$(python3 -c "import random; print(round(random.uniform(-$DZ, $DZ), 3))")

echo "$OFF_X $OFF_Y $OFF_Z" > "$OFFSET_FILE"
echo "[$(date)] offset.sh: 扰动 ($OFF_X, $OFF_Y, $OFF_Z)" >&2

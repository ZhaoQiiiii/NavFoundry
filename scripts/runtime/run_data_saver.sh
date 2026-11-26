#!/bin/bash

KEEP_ALIVE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --keep-alive)
            KEEP_ALIVE=true
            shift
            ;;
        *)
            break
            ;;
    esac
done

SAVE_DIR="${1:-./temp/collect_data}" # 设置数据保存路径（可通过参数传入）
mkdir -p "$SAVE_DIR"

LAST_NUM=0
for dir in "$SAVE_DIR"/*; do # 查找现有记录的最大编号
    if [[ -d "$dir" ]]; then
        dir_num=${dir##*/}
        if [[ $dir_num =~ ^[0-9]+$ ]]; then
            if (( dir_num > LAST_NUM )); then
                LAST_NUM=$dir_num
            fi
        fi
    fi
done

NEW_NUM=$((LAST_NUM + 1))
OUTPUT_DIR="$SAVE_DIR/$NEW_NUM"
mkdir -p "$OUTPUT_DIR"

IMAGE_DIR="$OUTPUT_DIR/images"
mkdir -p "$IMAGE_DIR"

DATA_FILE="$OUTPUT_DIR/data.csv"


echo "=========================================="
echo "  无人机位置和图像记录脚本"
echo "=========================================="
echo "记录编号: $NEW_NUM"
echo "输出目录: $OUTPUT_DIR"
echo "图像保存: $IMAGE_DIR"
echo "数据文件: $DATA_FILE"
echo "等待目标点触发..."
echo "=========================================="


echo "启动位置和图像记录器..."
echo "等待接收目标点触发信号..."

KEEP_ALIVE_FLAG=""
if [ "$KEEP_ALIVE" = true ]; then
    KEEP_ALIVE_FLAG="--keep-alive"
    echo "连续记录模式 (--keep-alive)"
fi

python3 "$(dirname "$0")/../../runtime/ros_utils/scripts/data_collection/data_saver.py" \
    $KEEP_ALIVE_FLAG "$OUTPUT_DIR" "$IMAGE_DIR" "$DATA_FILE"


echo "=========================================="
echo "位置和图像记录已完成!"
echo "记录编号: $NEW_NUM"
echo "数据目录: $OUTPUT_DIR"
echo "图像数量: $(ls -1 "$IMAGE_DIR" | wc -l)"
echo "记录行数: $(wc -l < "$DATA_FILE")"
echo "=========================================="

cat > "$OUTPUT_DIR/README.txt" << EOL
记录编号: $NEW_NUM
记录时间: $(date)
EOL

echo "已创建README文件: $OUTPUT_DIR/README.txt"

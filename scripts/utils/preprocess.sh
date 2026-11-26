#!/bin/bash
set -uo pipefail

# 基本参数
DATASET_NAME="${DATASET_NAME:-InteriorGS_0001_0200}"
PLY_NAME="${PLY_NAME:-3dgs.ply}"
DENOISE_MAX_SIZE="${DENOISE_MAX_SIZE:-3.0}"
DENOISE_MIN_OPACITY="${DENOISE_MIN_OPACITY:-0.1}"
DENOISE_SOR_NEIGHBORS="${DENOISE_SOR_NEIGHBORS:-20}"
DENOISE_SOR_STD_RATIO="${DENOISE_SOR_STD_RATIO:-2.0}"

# 项目路径推导
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC_DIR="$PROJECT_ROOT/runtime"
DATASETS_DIR="${DATASETS_DIR:-$PROJECT_ROOT/datasets}"
DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
LOGS_DIR="$PROJECT_ROOT/logs"

# 创建运行日志目录
LOG_DIR="$LOGS_DIR/preprocess/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
export LOG_DIR
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

# 工具路径
GS_DENOISE="$SRC_DIR/tools/splat-transform_tools/gs_denoise.py"
VOXELIZE_TOOL="$PROJECT_ROOT/scripts/utils/splat-transform_tools.sh"
VOXEL_OCTREE="$SRC_DIR/tools/splat-transform_tools/voxel_octree.py"
PLY_TO_PCD="$SRC_DIR/tools/splat-transform_tools/ply_to_pcd.py"

PLY_BASE="${PLY_NAME%.ply}"
export PYTHONUNBUFFERED=1

if ! command -v docker &>/dev/null; then
    echo "错误：未找到 docker 命令，preprocess 依赖 splat-transform 镜像！"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误：数据集目录不存在: $DATASET_DIR"
    exit 1
fi

echo "====================================================="
echo "                  数据集预处理"
echo "====================================================="

VENV_PY="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "错误：未找到虚拟环境！"
    echo "创建方式：bash $PROJECT_ROOT/scripts/utils/setup_venv.sh"
    exit 1
fi

TOTAL=0
OK=0

while read -r SCENE_DIR; do
    SCENE_NAME=$(basename "$SCENE_DIR")

    if [ -n "${TARGET_SCENE_NAME:-}" ] && [ "$SCENE_NAME" != "$TARGET_SCENE_NAME" ]; then
        continue
    fi

    OUTPUT_DIR="$SCENE_DIR/output"
    mkdir -p "$OUTPUT_DIR"

    # ---- 阶段 1: 解压 ----
    COMPRESSED_FILE="$SCENE_DIR/3dgs_compressed.ply"
    PLY_FILE="$OUTPUT_DIR/$PLY_NAME"
    echo -n "[$SCENE_NAME] 解压 ... "
    echo "===== $SCENE_NAME =====" >> "$LOG_DIR/decompress.log"
    if [ -f "$PLY_FILE" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/decompress.log"
    elif [ -f "$COMPRESSED_FILE" ]; then
        if docker run --rm \
            --gpus all \
            -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
            --user "$(id -u):$(id -g)" \
            -v "$(realpath "$SCENE_DIR"):/workspace" \
            splat-transform \
            /workspace/3dgs_compressed.ply \
            /workspace/output/3dgs.ply >> "$LOG_DIR/decompress.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
            rm -f "$PLY_FILE"
        fi
    else
        echo "跳过 (无 compressed.ply)" | tee -a "$LOG_DIR/decompress.log"
    fi

    # ---- 阶段 2: 去噪 ----
    DENOISED_PLY="$OUTPUT_DIR/${PLY_BASE}_denoised.ply"
    echo -n "[$SCENE_NAME] 去噪 ... "
    echo "===== $SCENE_NAME =====" >> "$LOG_DIR/denoise.log"
    if [ -f "$DENOISED_PLY" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/denoise.log"
    elif [ -f "$PLY_FILE" ]; then
        if "$VENV_PY" "$GS_DENOISE" \
            --scene-path "$OUTPUT_DIR" --ply-name "$PLY_NAME" \
            --max-size "$DENOISE_MAX_SIZE" --min-opacity "$DENOISE_MIN_OPACITY" \
            --sor-neighbors "$DENOISE_SOR_NEIGHBORS" --sor-std-ratio "$DENOISE_SOR_STD_RATIO" >> "$LOG_DIR/denoise.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 $PLY_NAME)" | tee -a "$LOG_DIR/denoise.log"
    fi

    # ---- 阶段 3: 体素化 ----
    VOXEL_JSON="$OUTPUT_DIR/${PLY_BASE}.voxel.json"
    echo -n "[$SCENE_NAME] 体素化 ... "
    echo "===== $SCENE_NAME =====" >> "$LOG_DIR/voxelize.log"
    if [ -f "$VOXEL_JSON" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/voxelize.log"
    elif [ -f "$DENOISED_PLY" ]; then
        bash "$VOXELIZE_TOOL" voxelize \
            "$DENOISED_PLY" \
            "--surface" \
            --out-name "$PLY_BASE" >> "$LOG_DIR/voxelize.log" 2>&1
        if [ -f "$VOXEL_JSON" ]; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 denoised PLY)" | tee -a "$LOG_DIR/voxelize.log"
    fi

    # ---- 阶段 4: 建图 ----
    OCC_FILE="$OUTPUT_DIR/3dgs.occ"
    OCC_INFLATED="$OUTPUT_DIR/3dgs_inflated.occ"
    echo -n "[$SCENE_NAME] 建图 ... "
    echo "===== $SCENE_NAME =====" >> "$LOG_DIR/mapping.log"
    if [ -f "$OCC_FILE" ] && [ -f "$OCC_INFLATED" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/mapping.log"
    elif [ -f "$VOXEL_JSON" ]; then
        if python3 "$VOXEL_OCTREE" --scene-path "$OUTPUT_DIR" --resolution 0.1 --inflate-radius 0.3 >> "$LOG_DIR/mapping.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 voxel.json)" | tee -a "$LOG_DIR/mapping.log"
    fi

    # ---- 阶段 5: PCD（SUPER 的 marsim LiDAR 渲染输入）----
    PCD_FILE="$OUTPUT_DIR/${PLY_BASE}.pcd"
    echo -n "[$SCENE_NAME] PCD 转换 ... "
    echo "===== $SCENE_NAME =====" >> "$LOG_DIR/pcd.log"
    if [ -f "$PCD_FILE" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/pcd.log"
    elif [ -f "$DENOISED_PLY" ]; then
        if "$VENV_PY" "$PLY_TO_PCD" --ply "$DENOISED_PLY" --out "$PCD_FILE" --voxel 0.05 >> "$LOG_DIR/pcd.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 denoised PLY)" | tee -a "$LOG_DIR/pcd.log"
    fi

    TOTAL=$((TOTAL + 1))
    if [ -f "$OCC_INFLATED" ]; then
        OK=$((OK + 1))
    fi
    echo
done < <(find "$DATASET_DIR" -mindepth 1 -maxdepth 1 -type d | sort)

echo "完成：$OK/$TOTAL 个场景预处理！"

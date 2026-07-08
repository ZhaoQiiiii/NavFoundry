#!/bin/bash
set -uo pipefail

# 基本参数
DATASET_NAME="${DATASET_NAME:-InteriorGS_0001_0200}"
SCENE_TYPE="${SCENE_TYPE:-surface}"
MAX_JOBS="${MAX_JOBS:-4}"
OCC_RESOLUTION="${OCC_RESOLUTION:-0.1}"
INFLATE_RADIUS="${INFLATE_RADIUS:-0.3}"
PLY_NAME="${PLY_NAME:-3dgs.ply}"
DENOISE_MAX_SIZE="${DENOISE_MAX_SIZE:-3.0}"
DENOISE_MIN_OPACITY="${DENOISE_MIN_OPACITY:-0.1}"
DENOISE_SOR_NEIGHBORS="${DENOISE_SOR_NEIGHBORS:-20}"
DENOISE_SOR_STD_RATIO="${DENOISE_SOR_STD_RATIO:-2.0}"

# 项目路径推导
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SRC_DIR="$PROJECT_ROOT/src"
DATASETS_DIR="${DATASETS_DIR:-$PROJECT_ROOT/datasets}"
DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
LOGS_DIR="$PROJECT_ROOT/logs"

# 创建运行日志目录
LOG_DIR="$LOGS_DIR/preprocessing/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
export LOG_DIR
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

# 工具路径
DECOMPRESS_TOOL="$SRC_DIR/tools/splat-transform_tools/decompress.sh"
GS_DENOISE="$SRC_DIR/tools/splat-transform_tools/gs_denoise.py"
VOXELIZE_TOOL="$SRC_DIR/scripts/utils/splat-transform_tools.sh"
VOXEL_OCTREE="$SRC_DIR/tools/splat-transform_tools/voxel_octree.py"

export PYTHONUNBUFFERED=1

if ! command -v docker &>/dev/null; then
    echo "错误: 未找到 docker 命令。preprocess 依赖 splat-transform 镜像"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: 数据集目录不存在: $DATASET_DIR"
    exit 1
fi

echo "====================================================="
echo "                  数据集批量预处理"
echo "====================================================="
echo "数据集: $DATASET_NAME"
echo "场景类型: $SCENE_TYPE   体素化并发: $MAX_JOBS   体素分辨率: $OCC_RESOLUTION   膨胀半径: $INFLATE_RADIUS"
echo "输入 PLY: $PLY_NAME   去噪尺寸上限: ${DENOISE_MAX_SIZE}m"
echo


echo "==================== 阶段 1/4: 解压 ===================="
bash "$DECOMPRESS_TOOL" "$DATASET_DIR" "$MAX_JOBS"
echo


echo "==================== 阶段 2/4: 高斯去噪 ===================="
VENV_PY="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "错误: 未找到虚拟环境: $VENV_PY"
    echo "请先创建:"
    echo "   uv venv $PROJECT_ROOT/.venv"
    echo "   uv pip install --python $VENV_PY numpy scipy"
    exit 1
fi
for scene_dir in "$DATASET_DIR"/*/; do
    [ -d "$scene_dir" ] || continue
    [ -f "$scene_dir/$PLY_NAME" ] || continue
    "$VENV_PY" "$GS_DENOISE" \
        --scene-path "$scene_dir" --ply-name "$PLY_NAME" \
        --max-size "$DENOISE_MAX_SIZE" --min-opacity "$DENOISE_MIN_OPACITY" \
        --sor-neighbors "$DENOISE_SOR_NEIGHBORS" --sor-std-ratio "$DENOISE_SOR_STD_RATIO"
done
echo


echo "==================== 阶段 3/4: 体素化 ===================="
PLY_BASE="${PLY_NAME%.ply}"
bash "$VOXELIZE_TOOL" voxelize \
    --batch "$DATASET_DIR" \
    "--$SCENE_TYPE" \
    --ply-name "${PLY_BASE}_denoised.ply" \
    --out-name "$PLY_BASE" \
    --max-jobs "$MAX_JOBS"
echo


echo "==================== 阶段 4/4: 占据栅格建图 ===================="
TOTAL=0
OK=0
for scene_dir in "$DATASET_DIR"/*/; do
    [ -d "$scene_dir" ] || continue

    scene_name="$(basename "$scene_dir")"

    if [ ! -f "$scene_dir/3dgs.voxel.json" ]; then
        echo "[$scene_name] 建图: 跳过 (无 3dgs.voxel.json, 体素化未成功?)"
        continue
    fi

    if [ -f "$scene_dir/3dgs.occ" ] && [ -f "$scene_dir/3dgs_inflated.occ" ]; then
        echo "[$scene_name] 建图: 跳过 (已处理)"
        continue
    fi

    TOTAL=$((TOTAL + 1))
    if python3 "$VOXEL_OCTREE" --scene-path "$scene_dir" --resolution "$OCC_RESOLUTION" --inflate-radius "$INFLATE_RADIUS"; then
        OK=$((OK + 1))
    fi
done
echo
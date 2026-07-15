#!/bin/bash
set -uo pipefail

# 基本参数
DATASET_NAME="${DATASET_NAME:-InteriorGS_0001_0200}"
PLY_NAME="${PLY_NAME:-3dgs.ply}"
OCC_RESOLUTION="${OCC_RESOLUTION:-0.1}"
INFLATE_RADIUS="${INFLATE_RADIUS:-0.3}"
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
GS_DENOISE="$SRC_DIR/tools/splat-transform_tools/gs_denoise.py"
VOXELIZE_TOOL="$SRC_DIR/scripts/utils/splat-transform_tools.sh"
VOXEL_OCTREE="$SRC_DIR/tools/splat-transform_tools/voxel_octree.py"

PLY_BASE="${PLY_NAME%.ply}"
export PYTHONUNBUFFERED=1

if ! command -v docker &>/dev/null; then
    echo "错误: 未找到 docker 命令，preprocess 依赖 splat-transform 镜像！"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: 数据集目录不存在: $DATASET_DIR"
    exit 1
fi

echo "====================================================="
echo "                  数据集预处理"
echo "====================================================="

VENV_PY="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "错误: 未找到虚拟环境: $VENV_PY"
    echo "请先创建:"
    echo "   uv venv $PROJECT_ROOT/.venv"
    echo "   uv pip install --python $VENV_PY numpy scipy"
    exit 1
fi

TOTAL=0
OK=0

while read -r SCENE_DIR; do
    SCENE_NAME=$(basename "$SCENE_DIR")

    if [ -n "${TARGET_SCENE_NAME:-}" ] && [ "$SCENE_NAME" != "$TARGET_SCENE_NAME" ]; then
        continue
    fi

    if [ -f "$SCENE_DIR/3dgs.occ" ] && [ -f "$SCENE_DIR/3dgs_inflated.occ" ]; then
        echo "[$SCENE_NAME] ✓ 已预处理, 跳过"
        continue
    fi

    # 阶段 1: 解压
    COMPRESSED_FILE="$SCENE_DIR/3dgs_compressed.ply"
    PLY_FILE="$SCENE_DIR/$PLY_NAME"
    if [ -f "$COMPRESSED_FILE" ] && [ ! -f "$PLY_FILE" ]; then
        if docker run --rm \
            --gpus all \
            -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
            --user "$(id -u):$(id -g)" \
            -v "$(realpath "$SCENE_DIR"):/workspace" \
            splat-transform \
            /workspace/3dgs_compressed.ply \
            /workspace/3dgs.ply &>/dev/null; then
            echo "[$SCENE_NAME] 解压 ... 完成"
        else
            echo "[$SCENE_NAME] 解压 ... 失败"
            rm -f "$PLY_FILE"
            continue
        fi
    elif [ -f "$PLY_FILE" ]; then
        echo "[$SCENE_NAME] 解压 ... 跳过 (已处理)"
    else
        echo "[$SCENE_NAME] 解压 ... 跳过 (无 compressed.ply)"
    fi

    # 阶段 2: 去噪
    echo -n "[$SCENE_NAME] 去噪 ... "
    if [ -f "$SCENE_DIR/$PLY_NAME" ]; then
        if "$VENV_PY" "$GS_DENOISE" \
            --scene-path "$SCENE_DIR" --ply-name "$PLY_NAME" \
            --max-size "$DENOISE_MAX_SIZE" --min-opacity "$DENOISE_MIN_OPACITY" \
            --sor-neighbors "$DENOISE_SOR_NEIGHBORS" --sor-std-ratio "$DENOISE_SOR_STD_RATIO" &>/dev/null; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 $PLY_NAME)"
    fi

    # 阶段 3: 体素化
    echo -n "[$SCENE_NAME] 体素化 ... "
    DENOISED_PLY="$SCENE_DIR/${PLY_BASE}_denoised.ply"
    if [ -f "$DENOISED_PLY" ]; then
        bash "$VOXELIZE_TOOL" voxelize \
            "$DENOISED_PLY" \
            "--surface" \
            --out-name "$PLY_BASE" &>/dev/null
        if [ -f "$SCENE_DIR/${PLY_BASE}.voxel.json" ]; then
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 ${PLY_BASE}_denoised.ply)"
    fi

    # 阶段 4: 占据栅格建图
    echo -n "[$SCENE_NAME] 建图 ... "
    if [ -f "$SCENE_DIR/3dgs.voxel.json" ]; then
        TOTAL=$((TOTAL + 1))
        if python3 "$VOXEL_OCTREE" --scene-path "$SCENE_DIR" --resolution "$OCC_RESOLUTION" --inflate-radius "$INFLATE_RADIUS" &>/dev/null; then
            OK=$((OK + 1))
            echo "完成"
        else
            echo "失败"
        fi
    else
        echo "跳过 (无 voxel.json)"
    fi
    echo

    # 阶段 5: SFC 全局多面体生成 (可选)
    SFC_GENERATE_BIN="$SRC_DIR/tools/sfc_generator/bin/sfc_generate"
    if [ -f "$SCENE_DIR/3dgs_inflated.occ" ] && [ -x "$SFC_GENERATE_BIN" ]; then
        echo -n "[$SCENE_NAME] SFC 生成 ... "
        if "$SFC_GENERATE_BIN" --occ "$SCENE_DIR/3dgs_inflated.occ" --output "$SCENE_DIR/scene_sfc.bin" --seed-step 2.0 --quiet 2>/dev/null; then
            echo "完成"
        else
            echo "失败 (将继续使用纯局部规划)"
        fi
    fi
done < <(find "$DATASET_DIR" -mindepth 1 -maxdepth 1 -type d | sort)


echo "  完成: $OK/$TOTAL 个场景预处理！"

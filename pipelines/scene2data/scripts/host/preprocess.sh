#!/bin/bash
set -uo pipefail

# 基本参数
PLY_NAME="3dgs.ply"

SCENE_ARG=""
CONFIG_ARG=""

usage() {
    echo "用法: preprocess.sh [--scene NAME] [--config FILE] [--help]"
    echo "  --scene NAME  只处理指定场景"
    echo "  --config FILE collection YAML（默认 configs/base.yaml）"
    echo "  --help        显示帮助"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --scene) SCENE_ARG="${2:?missing value for --scene}"; shift 2 ;;
        --config) CONFIG_ARG="${2:?missing value for --config}"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "错误: 未知参数 $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 项目路径推导
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "$CONFIG_ARG" ]; then
    export COLLECTION_CONFIG="$CONFIG_ARG"
fi
source "$SCRIPT_DIR/../../config.sh"
SCENE_FILTER="${SCENE_ARG:-$TARGET_SCENE_NAME}"
PROJECT_ROOT="$COLLECTION_ROOT"
SRC_DIR="$TOOLS_ROOT"
DATASET_DIR="$DATASETS_DIR/$DATASET_NAME"
LOGS_DIR="$REPO_ROOT/pipelines/scene2data/logs"

make_log_dir() {
    local root="$1"
    mkdir -p "$root"
    local base="$root/$(date +%Y%m%d_%H%M%S)"
    local dir="$base" n=1
    while ! mkdir "$dir" 2>/dev/null; do
        dir="${base}_${n}"
        n=$((n + 1))
    done
    printf '%s\n' "$dir"
}

# 创建运行日志目录
LOG_DIR="$(make_log_dir "$LOGS_DIR")"
export LOG_DIR
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

# 工具路径
GS_DENOISE="$SRC_DIR/splat-transform_tools/gs_denoise.py"
VOXELIZE_TOOL="$SCRIPTS_ROOT/shared/splat-transform_tools.sh"
MESH_TO_PCD="$SRC_DIR/splat-transform_tools/mesh_to_pcd.py"

PLY_BASE="${PLY_NAME%.ply}"
export PYTHONUNBUFFERED=1

ply_is_compressed() {
    head -c 4096 "$1" | grep -aq '^element chunk ' \
        && head -c 4096 "$1" | grep -aq '^property uint packed_position'
}

ply_is_plain() {
    head -c 4096 "$1" | grep -aq '^element vertex ' \
        && ! head -c 4096 "$1" | grep -aq '^property uint packed_position'
}

resolve_scene_input_ply() {
    local scene_dir="$1"
    local inputs=() base root
    shopt -s nullglob
    inputs=("$scene_dir"/*.ply)
    shopt -u nullglob

    if [ "${#inputs[@]}" -eq 0 ]; then
        echo "错误: 场景目录没有 .ply 文件: $scene_dir" >&2
        return 1
    fi
    if [ "${#inputs[@]}" -gt 1 ]; then
        base="$(basename -a "${inputs[@]}" | paste -sd ', ' -)"
        echo "错误: 场景目录发现多个 .ply 文件: $base；请只保留一个 3DGS 的 .ply 文件" >&2
        return 1
    fi

    INPUT_PLY="${inputs[0]}"
    root="$(realpath "$scene_dir")"
    case "$(realpath "$INPUT_PLY")" in
        "$root"/*) ;;
        *)
            echo "错误: 输入 PLY 必须位于场景目录 $root 内: $INPUT_PLY" >&2
            return 1
            ;;
    esac

    if ply_is_compressed "$INPUT_PLY"; then
        INPUT_KIND="compressed"
    elif ply_is_plain "$INPUT_PLY"; then
        INPUT_KIND="plain"
    else
        echo "错误: 无法识别的 PLY 格式: $INPUT_PLY" >&2
        return 1
    fi
    return 0
}

if ! command -v docker &>/dev/null; then
    echo "错误：未找到 docker 命令，preprocess 依赖 splat-transform 镜像！"
    exit 1
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "错误：数据集目录不存在: $DATASET_DIR"
    exit 1
fi

if [ -n "$SCENE_FILTER" ]; then
    SCENE_DIR="$DATASET_DIR/$SCENE_FILTER"
    if [ ! -d "$SCENE_DIR" ]; then
        echo "错误：场景目录不存在: $SCENE_DIR"
        exit 1
    fi
    SCENE_DIRS=("$SCENE_DIR")
else
    mapfile -t SCENE_DIRS < <(find "$DATASET_DIR" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | sort)
fi

echo "====================================================="
echo "                  数据集预处理"
echo "====================================================="

VENV_PY="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "错误：未找到虚拟环境！"
    echo "创建方式：bash $SCRIPTS_ROOT/host/setup_venv.sh"
    exit 1
fi

TOTAL=0
OK=0
FAILED_SCENES=0

for SCENE_DIR in "${SCENE_DIRS[@]}"; do
    SCENE_NAME=$(basename "$SCENE_DIR")
    SCENE_FAILED=0

    OUTPUT_DIR="$SCENE_DIR/output"
    mkdir -p "$OUTPUT_DIR"

    # ---- 阶段 1: 输入 PLY ----
    PLY_FILE="$OUTPUT_DIR/$PLY_NAME"
    echo -n "[$SCENE_NAME] 输入 ... "
    echo "===== $SCENE_NAME [输入] =====" >> "$LOG_DIR/preprocess.log"
    if [ -s "$PLY_FILE" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/preprocess.log"
    elif resolve_scene_input_ply "$SCENE_DIR"; then
        if [ "$INPUT_KIND" = "compressed" ]; then
            # 断链/空文件不会被 -s 判为已存在；先删除，避免容器写穿旧软链
            rm -f "$PLY_FILE"
            if docker run --rm \
                --gpus all \
                -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
                --user "$(id -u):$(id -g)" \
                -v "$(realpath "$SCENE_DIR"):/workspace" \
                splat-transform \
                "/workspace/$(basename "$INPUT_PLY")" \
                "/workspace/output/$PLY_NAME" >> "$LOG_DIR/preprocess.log" 2>&1; then
                echo "完成 (解压 $(basename "$INPUT_PLY"))"
            else
                echo "失败"
                rm -f "$PLY_FILE"
                SCENE_FAILED=1
            fi
        else
            if ln -sfn "$(realpath --relative-to="$OUTPUT_DIR" "$INPUT_PLY")" "$PLY_FILE"; then
                echo "完成 (软链 $(basename "$INPUT_PLY") → $PLY_NAME)" \
                    | tee -a "$LOG_DIR/preprocess.log"
            else
                echo "失败"
                SCENE_FAILED=1
            fi
        fi
    else
        echo "失败 (输入 PLY 不明确)" | tee -a "$LOG_DIR/preprocess.log"
        SCENE_FAILED=1
    fi
    [ -s "$PLY_FILE" ] || SCENE_FAILED=1

    # ---- 阶段 2: 去噪 ----
    DENOISED_PLY="$OUTPUT_DIR/${PLY_BASE}_denoised.ply"
    echo -n "[$SCENE_NAME] 去噪 ... "
    echo "===== $SCENE_NAME [去噪] =====" >> "$LOG_DIR/preprocess.log"
    if [ -s "$DENOISED_PLY" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/preprocess.log"
    elif [ -s "$PLY_FILE" ]; then
        if "$VENV_PY" "$GS_DENOISE" \
            --scene-path "$OUTPUT_DIR" --ply-name "$PLY_NAME" \
            --max-size "$DENOISE_MAX_SIZE" --min-opacity "$DENOISE_MIN_OPACITY" \
            --sor-neighbors "$DENOISE_SOR_NEIGHBORS" --sor-std-ratio "$DENOISE_SOR_STD_RATIO" >> "$LOG_DIR/preprocess.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
            rm -f "$DENOISED_PLY"
            SCENE_FAILED=1
        fi
    else
        echo "失败 (无 $PLY_NAME)" | tee -a "$LOG_DIR/preprocess.log"
    fi
    [ -s "$DENOISED_PLY" ] || SCENE_FAILED=1

    # ---- 阶段 3: 体素化 (目标生成必需的 collision GLB) ----
    COLLISION_GLB="$OUTPUT_DIR/${PLY_BASE}.collision.glb"
    SURFACE_PCD="$OUTPUT_DIR/mesh_surface.pcd"
    echo -n "[$SCENE_NAME] 体素化 ... "
    echo "===== $SCENE_NAME [体素化] =====" >> "$LOG_DIR/preprocess.log"
    # GLB 是目标点生成的必需输入；已有最终 PCD 也不能省略缺失的 GLB
    if [ -s "$COLLISION_GLB" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/preprocess.log"
    elif [ -s "$DENOISED_PLY" ]; then
        if bash "$VOXELIZE_TOOL" voxelize \
            "$DENOISED_PLY" \
            "--surface" \
            --collision-mesh \
            --out-name "$PLY_BASE" >> "$LOG_DIR/preprocess.log" 2>&1 \
            && [ -s "$COLLISION_GLB" ]; then
            echo "完成"
        else
            echo "失败"
            rm -f "$COLLISION_GLB"
            SCENE_FAILED=1
        fi
    else
        echo "失败 (无 denoised PLY)" | tee -a "$LOG_DIR/preprocess.log"
    fi
    [ -s "$COLLISION_GLB" ] || SCENE_FAILED=1

    # ---- 阶段 4: 唯一导航地图（mesh 表面 PCD）----
    echo -n "[$SCENE_NAME] mesh 地图 ... "
    echo "===== $SCENE_NAME [mesh 地图] =====" >> "$LOG_DIR/preprocess.log"
    if [ -s "$SURFACE_PCD" ]; then
        echo "跳过 (已存在)" | tee -a "$LOG_DIR/preprocess.log"
    elif [ -s "$COLLISION_GLB" ]; then
        if "$VENV_PY" "$MESH_TO_PCD" \
            --mesh "$COLLISION_GLB" --out "$SURFACE_PCD" \
            --frame splat-transform --spacing 0.03 --seed 0 >> "$LOG_DIR/preprocess.log" 2>&1; then
            echo "完成"
        else
            echo "失败"
            rm -f "$SURFACE_PCD" "${SURFACE_PCD%.pcd}.meta.json"
            SCENE_FAILED=1
        fi
    else
        echo "失败 (无 collision GLB)" | tee -a "$LOG_DIR/preprocess.log"
    fi
    [ -s "$SURFACE_PCD" ] || SCENE_FAILED=1

    TOTAL=$((TOTAL + 1))
    if [ "$SCENE_FAILED" -eq 0 ]; then
        OK=$((OK + 1))
    else
        FAILED_SCENES=$((FAILED_SCENES + 1))
    fi
    echo
done

echo "完成：$OK/$TOTAL 个场景预处理！"
if [ "$FAILED_SCENES" -gt 0 ]; then
    echo "失败：$FAILED_SCENES/$TOTAL 个场景产物不完整" >&2
    exit 1
fi
exit 0

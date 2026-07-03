#!/bin/bash

# 作用:
#   从 3DGS PLY 文件生成体素地图 & 碰撞 mesh

# 用法:
#   voxelize.sh <input.ply> [选项]
#   voxelize.sh --batch <数据集目录> [选项]
#
# 选项:
#   --indoor             室内场景（默认）: 使用 external-fill 密封外部体素
#   --outdoor            室外场景: 使用 floor-fill 从地面向上填充
#   --carve [h,r]        挖空可导航空间（胶囊体 flood fill），默认 h=1.6 r=0.2
#   --collision-mesh     同时输出碰撞 mesh (.collision.glb)
#   --mesh-style STYLE   碰撞 mesh 风格: smooth(默认) | faces
#   --voxel-size SIZE    体素尺寸，默认 0.05
#   --opacity-thresh T   不透明度阈值，默认 0.1
#   --seed x,y,z         种子点位置，默认 0,0,0
#   --fill-size SIZE     External/Floor fill 膨胀距离，默认 1.6
#   --output-dir DIR     输出目录，默认与输入文件同目录
#   --max-jobs N         批量模式下并发数，默认 4

set -euo pipefail


# 参数解析
SCENE_TYPE="indoor"
CARVE_ENABLED=false
CARVE_HEIGHT="1.6"
CARVE_RADIUS="0.2"
COLLISION_MESH=false
MESH_STYLE="smooth"
VOXEL_SIZE="0.05"
OPACITY_THRESH="0.1"
SEED_POS="0,0,0"
FILL_SIZE="1.6"
OUTPUT_DIR=""
MAX_JOBS="4"
BATCH_MODE=false
INPUT_PLY=""

usage() {
    echo "用法: voxelize.sh <input.ply> [选项]" >&2
    echo "       voxelize.sh --batch <数据集目录> [选项]" >&2
    echo "" >&2
    echo "场景类型:" >&2
    echo "  --indoor             室内场景（默认）: external-fill 密封外部体素" >&2
    echo "  --outdoor            室外场景: floor-fill 从地面向上填充" >&2
    echo "" >&2
    echo "可选功能:" >&2
    echo "  --carve [h,r]        挖空可导航空间，默认 h=1.6 r=0.2" >&2
    echo "  --collision-mesh     同时输出碰撞 mesh (.collision.glb)" >&2
    echo "  --mesh-style STYLE   smooth(默认) | faces" >&2
    echo "" >&2
    echo "体素参数:" >&2
    echo "  --voxel-size SIZE    体素尺寸，默认 0.05" >&2
    echo "  --opacity-thresh T   不透明度阈值，默认 0.1" >&2
    echo "  --seed x,y,z         种子点，默认 0,0,0" >&2
    echo "  --fill-size SIZE     填充膨胀距离，默认 1.6" >&2
    echo "" >&2
    echo "其他:" >&2
    echo "  --output-dir DIR     输出目录，默认与输入同目录" >&2
    echo "  --max-jobs N         批量并发数，默认 4" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch)
            BATCH_MODE=true
            INPUT_PLY="${2:-}"
            [[ -z "$INPUT_PLY" ]] && usage
            shift 2
            ;;
        --indoor)   SCENE_TYPE="indoor"; shift ;;
        --outdoor)  SCENE_TYPE="outdoor"; shift ;;
        --carve)
            CARVE_ENABLED=true
            if [[ "${2:-}" =~ ^[0-9] ]]; then
                CARVE_HEIGHT="${2%%,*}"
                CARVE_RADIUS="${2##*,}"
                shift
            fi
            shift
            ;;
        --collision-mesh) COLLISION_MESH=true; shift ;;
        --mesh-style)     MESH_STYLE="${2:-smooth}"; shift 2 ;;
        --voxel-size)     VOXEL_SIZE="${2:-0.05}"; shift 2 ;;
        --opacity-thresh) OPACITY_THRESH="${2:-0.1}"; shift 2 ;;
        --seed)           SEED_POS="${2:-0,0,0}"; shift 2 ;;
        --fill-size)      FILL_SIZE="${2:-1.6}"; shift 2 ;;
        --output-dir)     OUTPUT_DIR="${2:-}"; shift 2 ;;
        --max-jobs)       MAX_JOBS="${2:-4}"; shift 2 ;;
        -h|--help)        usage ;;
        -*)
            echo "未知选项: $1" >&2
            usage
            ;;
        *)
            if [ -z "$INPUT_PLY" ]; then
                INPUT_PLY="$1"
            else
                echo "多余的参数: $1" >&2
                usage
            fi
            shift
            ;;
    esac
done


if ! docker image inspect splat-transform &>/dev/null; then
    echo "错误: splat-transform 镜像不存在，请先构建！" >&2
    exit 1
fi


build_args() {
    local scene_dir="$1"
    local ply_name="$2"
    local out_dir="${3:-$scene_dir}"

    local ARGS=()
    ARGS+=("--voxel-params" "$VOXEL_SIZE,$OPACITY_THRESH")
    ARGS+=("--filter-cluster")
    ARGS+=("--seed-pos" "$SEED_POS")

    case "$SCENE_TYPE" in
        indoor)  ARGS+=("--voxel-external-fill" "$FILL_SIZE") ;;
        outdoor) ARGS+=("--voxel-floor-fill" "$FILL_SIZE") ;;
    esac

    if [ "$CARVE_ENABLED" = true ]; then
        ARGS+=("--voxel-carve" "$CARVE_HEIGHT,$CARVE_RADIUS")
    fi

    if [ "$COLLISION_MESH" = true ]; then
        ARGS+=("-K" "$MESH_STYLE")
    fi

    # 输出路径
    local base_name="${ply_name%.ply}"
    ARGS+=("$out_dir/${base_name}.voxel.json")

    echo "${ARGS[@]}"
}


process_single() {
    local input="$1"
    if [ ! -f "$input" ]; then
        echo "错误: 文件不存在: $input" >&2
        exit 1
    fi

    local scene_dir
    scene_dir="$(dirname "$(realpath "$input")")"
    local ply_name
    ply_name="$(basename "$input")"
    local out_dir="${OUTPUT_DIR:-$scene_dir}"

    local scene_name="${ply_name%.ply}"
    echo "[体素化] $scene_name"
    echo "  场景类型: $SCENE_TYPE"
    echo "  体素尺寸: $VOXEL_SIZE  不透明度阈值: $OPACITY_THRESH"

    local args
    args="$(build_args "$scene_dir" "$ply_name" "$out_dir")"

    # shellcheck disable=SC2086
    if docker run --rm \
        --user "$(id -u):$(id -g)" \
        -v "$scene_dir:/workspace:ro" \
        -v "$out_dir:/output" \
        splat-transform \
        "/workspace/$ply_name" \
        $args \
        &>/tmp/splat-voxelize.log; then
        echo "  ✓ 体素地图: ${out_dir}/${scene_name}.voxel.json + .voxel.bin"
        if [ "$COLLISION_MESH" = true ]; then
            echo "  ✓ 碰撞 mesh: ${out_dir}/${scene_name}.collision.glb"
        fi
    else
        echo "  ✗ 失败！日志: /tmp/splat-voxelize.log"
        return 1
    fi
}


process_batch() {
    local dataset_dir="$1"
    if [ ! -d "$dataset_dir" ]; then
        echo "错误: 目录不存在: $dataset_dir" >&2
        exit 1
    fi

    echo "[批量体素化] 数据集: $dataset_dir"
    echo "  场景类型: $SCENE_TYPE  体素尺寸: $VOXEL_SIZE"

    local running=0
    local total=0
    local ok=0

    for scene_dir in "$dataset_dir"/*/; do
        [ -d "$scene_dir" ] || continue

        local scene_name
        scene_name="$(basename "$scene_dir")"
        local ply_file="$scene_dir/3dgs.ply"

        if [ ! -f "$ply_file" ]; then
            echo "[跳过] $scene_name — 无 3dgs.ply"
            continue
        fi

        total=$((total + 1))

        # 并发控制
        while [ $running -ge "$MAX_JOBS" ]; do
            wait -n 2>/dev/null || true
            running=$((running - 1))
        done

        (
            out_dir="${OUTPUT_DIR:-$scene_dir}"
            args="$(build_args "$scene_dir" "3dgs.ply" "$out_dir")"
            if docker run --rm \
                --user "$(id -u):$(id -g)" \
                -v "$scene_dir:/workspace:ro" \
                -v "$out_dir:/output" \
                splat-transform \
                "/workspace/3dgs.ply" \
                $args \
                &>/dev/null; then
                echo "[完成] $scene_name"
            else
                echo "[失败] $scene_name"
            fi
        ) &

        running=$((running + 1))
    done

    wait
    echo "全部完成！"
}

# 入口
if [ -z "$INPUT_PLY" ]; then
    usage
fi

if [ "$BATCH_MODE" = true ]; then
    process_batch "$INPUT_PLY"
else
    process_single "$INPUT_PLY"
fi

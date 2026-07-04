#!/bin/bash

# voxelize.sh — 从 3DGS PLY 生成稀疏体素八叉树 (& 可选碰撞 mesh)

# 产物 (与输入同目录, 或 --output-dir 指定):
#   <name>.voxel.json   八叉树元数据 (gridBounds / voxelResolution / treeDepth ...)
#   <name>.voxel.bin    八叉树二进制 (Laine-Karras 节点 + 叶掩码)
#   <name>.collision.glb 碰撞 mesh   (仅 --collision-mesh 时生成)

# 用法:
#   voxelize.sh <input.ply> [选项]
#   voxelize.sh --batch <数据集目录> [选项]

# ---------------------------------------------------------------------------
# splat-transform 体素化流水线 (官方顺序):
#   input → filter-floaters → filter-cluster → voxelize → fill → [carve] → [collision mesh]
# ---------------------------------------------------------------------------

set -euo pipefail


# ===========================================================================
#  默认配置
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- 场景类型 (决定 fill 策略) ---
# surface: 仅体素化表面, 不做任何 fill。无人机 3D 规划 (gcopter) 与目标点生成
#          (navigation_target 的可视性射线) 均需要「稀疏表面图」: external-fill 会把
#          外壳之外的空间密封成近实心 (占据 ~80%), 射线几乎全被挡 → 可视性检查全灭
#          → 目标点无法生成。故无人机管线默认 surface。
SCENE_TYPE="surface"        # surface: 仅表面 (无人机规划) | indoor: external-fill 密封 | outdoor: floor-fill

# --- 主体素化参数 ---
VOXEL_SIZE="0.05"           # 体素边长 (m); 越小越精细、文件越大
OPACITY_THRESH="0.1"        # 高斯不透明度阈值, 低于此视为空; 薄墙漏填时可调低
FILL_SIZE="1.6"             # external/floor fill 的膨胀密封距离
SEED_POS="0,0,0"            # 种子点 (连通性判定起点); 落在墙内/地下会导致 fill 跳过

# --- 离群飞点过滤 (默认开启) ---
# 移除不构成实心体素的飞点高斯。离群飞点会把场景包围盒撑大 (可达数百米),
# 导致 external-fill 泛洪队列爆内存而崩溃。开启后自动裁掉这类飞点, 内存可控。
FILTER_FLOATERS=true

# --- 连通簇过滤 (默认关闭) ---
# 仅保留 --seed-pos 所在的连通簇。问题: seed 默认 (0,0,0), 若原点落在场景几何外
# (如地板以下), 会解析到孤立碎块 → 整场景仅剩几十个高斯 → 空八叉树。
# filter-floaters 已独立清理飞点; 实测开启与否对正常场景占据完全一致, 故默认关闭。
FILTER_CLUSTER=false

# --- 可选: 挖空可导航空间 ---
# 警告: --carve 会把地图语义从「障碍占据」翻转为「贴地可行走空间」,
#      仅适用于角色贴地行走碰撞。无人机 3D 规划 (gcopter) 切勿开启,
#      否则高空自由飞行空间会被当作不可导航而丢弃。
CARVE_ENABLED=false
CARVE_HEIGHT="1.6"          # 胶囊体高度 ≈ agent 身高
CARVE_RADIUS="0.2"          # 胶囊体半径 ≈ agent 半径

# --- 可选: 碰撞 mesh ---
COLLISION_MESH=false
MESH_STYLE="smooth"         # smooth: marching-cubes 低面数 | faces: 体素面 高面数

# --- 输出 / 批量 ---
OUTPUT_DIR=""               # 默认与输入同目录
MAX_JOBS="4"               # 批量模式并发数
PLY_NAME="${PLY_NAME:-3dgs.ply}"   # 批量模式下的 PLY 文件名
OUT_NAME=""                 # 输出基名, 默认取输入 PLY 基名; 用于输入去噪 ply 但输出仍为 3dgs.*

# --- 运行时状态 ---
BATCH_MODE=false
INPUT_PLY=""


usage() {
    cat >&2 <<'EOF'
用法: voxelize.sh <input.ply> [选项]
       voxelize.sh --batch <数据集目录> [选项]

场景类型:
  --surface            仅表面 (默认): 不 fill, 无人机 3D 规划 / 目标点生成推荐
  --indoor             室内: external-fill 密封外壳 (密封实心, 无人机勿用)
  --outdoor            室外: floor-fill 从地面逐列向上填充

体素参数:
  --voxel-size SIZE    体素边长, 默认 0.05
  --opacity-thresh T   不透明度阈值, 默认 0.1 (薄墙漏填时调低)
  --seed x,y,z         种子点, 默认 0,0,0
  --fill-size SIZE     fill 密封距离, 默认 1.6

可选功能:
  --carve [h,r]        挖空可导航空间, 默认 h=1.6 r=0.2 
                       无人机规划(gcopter)勿用! 仅限角色贴地行走碰撞
  --collision-mesh     额外输出碰撞 mesh (.collision.glb)
  --mesh-style STYLE   smooth(默认) | faces

输出 / 批量:
  --output-dir DIR     输出目录, 默认与输入同目录
  --max-jobs N         批量并发数, 默认 4
  --ply-name NAME      批量模式 PLY 文件名, 默认 3dgs.ply
  --out-name BASE      输出基名, 默认取输入 PLY 基名
                       (输入去噪 ply 但仍输出 3dgs.* 时用: --out-name 3dgs)
EOF
    exit 1
}


# ===========================================================================
#  参数解析
# ===========================================================================

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch)
            BATCH_MODE=true
            INPUT_PLY="${2:-}"
            [[ -z "$INPUT_PLY" ]] && usage
            shift 2
            ;;
        --surface)        SCENE_TYPE="surface"; shift ;;
        --indoor)         SCENE_TYPE="indoor"; shift ;;
        --outdoor)        SCENE_TYPE="outdoor"; shift ;;
        --voxel-size)     VOXEL_SIZE="${2:-0.05}"; shift 2 ;;
        --opacity-thresh) OPACITY_THRESH="${2:-0.1}"; shift 2 ;;
        --seed)           SEED_POS="${2:-0,0,0}"; shift 2 ;;
        --fill-size)      FILL_SIZE="${2:-1.6}"; shift 2 ;;
        --carve)
            CARVE_ENABLED=true
            # 可选紧跟 "h,r" (需以数字开头, 否则视为无参)
            if [[ "${2:-}" =~ ^[0-9] ]]; then
                CARVE_HEIGHT="${2%%,*}"
                CARVE_RADIUS="${2##*,}"
                shift
            fi
            shift
            ;;
        --collision-mesh) COLLISION_MESH=true; shift ;;
        --mesh-style)     MESH_STYLE="${2:-smooth}"; shift 2 ;;
        --output-dir)     OUTPUT_DIR="${2:-}"; shift 2 ;;
        --max-jobs)       MAX_JOBS="${2:-4}"; shift 2 ;;
        --ply-name)       PLY_NAME="${2:-$PLY_NAME}"; shift 2 ;;
        --out-name)       OUT_NAME="${2:-}"; shift 2 ;;
        -h|--help)        usage ;;
        -*)
            echo "未知选项: $1" >&2
            usage
            ;;
        *)
            if [[ -z "$INPUT_PLY" ]]; then
                INPUT_PLY="$1"
            else
                echo "多余的参数: $1" >&2
                usage
            fi
            shift
            ;;
    esac
done


# ===========================================================================
#  构建 splat-transform CLI 参数
# ===========================================================================
#
# 输出路径统一走容器内 /output 挂载点。
# 输出以 .voxel.json 结尾时, splat-transform 自动启用体素化。

build_args() {
    local ply_name="$1"

    local args=()
    args+=("--voxel-params" "$VOXEL_SIZE,$OPACITY_THRESH")
    [[ "$FILTER_FLOATERS" == true ]] && args+=("--filter-floaters")
    [[ "$FILTER_CLUSTER" == true ]] && args+=("--filter-cluster")
    args+=("--seed-pos" "$SEED_POS")

    case "$SCENE_TYPE" in
        surface) ;;                                         # 仅表面, 不做 fill (无人机 3D 规划)
        indoor)  args+=("--voxel-external-fill" "$FILL_SIZE") ;;
        outdoor) args+=("--voxel-floor-fill" "$FILL_SIZE") ;;
    esac

    if [[ "$CARVE_ENABLED" == true ]]; then
        args+=("--voxel-carve" "$CARVE_HEIGHT,$CARVE_RADIUS")
    fi

    if [[ "$COLLISION_MESH" == true ]]; then
        args+=("-K" "$MESH_STYLE")
    fi

    local base_name="${OUT_NAME:-${ply_name%.ply}}"
    args+=("/output/${base_name}.voxel.json")

    echo "${args[@]}"
}


# 在容器内对单个 PLY 运行 splat-transform。
# 返回 splat-transform 的退出码; 日志写入 $log_file。
run_docker() {
    local scene_dir="$1" ply_name="$2" out_dir="$3" log_file="$4"

    local args
    args="$(build_args "$ply_name")"

    # shellcheck disable=SC2086
    docker run --rm \
        --gpus all \
        -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
        --user "$(id -u):$(id -g)" \
        -v "$scene_dir:/workspace:ro" \
        -v "$out_dir:/output" \
        splat-transform \
        "/workspace/$ply_name" \
        $args \
        &>"$log_file"
}


# ===========================================================================
#  单场景处理
# ===========================================================================

process_single() {
    local input="$1"
    if [[ ! -f "$input" ]]; then
        echo "错误: 文件不存在: $input" >&2
        exit 1
    fi

    local scene_dir ply_name out_dir scene_name
    scene_dir="$(dirname "$(realpath "$input")")"
    ply_name="$(basename "$input")"
    out_dir="${OUTPUT_DIR:-$scene_dir}"
    scene_name="${OUT_NAME:-${ply_name%.ply}}"

    echo "[体素化] $scene_name"
    echo "  场景类型: $SCENE_TYPE   体素尺寸: $VOXEL_SIZE   不透明度阈值: $OPACITY_THRESH"
    [[ "$CARVE_ENABLED" == true ]] && echo "  ⚠️ carve 已启用 (h=$CARVE_HEIGHT r=$CARVE_RADIUS) — 无人机规划勿用"

    if run_docker "$scene_dir" "$ply_name" "$out_dir" /tmp/splat-voxelize.log; then
        echo "  ✓ 体素地图: ${out_dir}/${scene_name}.voxel.json + .voxel.bin"
        [[ "$COLLISION_MESH" == true ]] && echo "  ✓ 碰撞 mesh: ${out_dir}/${scene_name}.collision.glb"
    else
        echo "  ✗ 失败! 日志: /tmp/splat-voxelize.log" >&2
        return 1
    fi
}


# 批量处理
process_batch() {
    local dataset_dir="$1"
    if [[ ! -d "$dataset_dir" ]]; then
        echo "错误: 目录不存在: $dataset_dir" >&2
        exit 1
    fi

    local running=0

    for scene_dir in "$dataset_dir"/*/; do
        [[ -d "$scene_dir" ]] || continue

        local scene_name ply_file out_dir
        scene_name="$(basename "$scene_dir")"
        ply_file="$scene_dir/$PLY_NAME"

        if [[ ! -f "$ply_file" ]]; then
            echo "[$scene_name] 体素化: 跳过 (无 $PLY_NAME)"
            continue
        fi

        # 幂等: 已体素化则跳过 (重跑需先删除 .voxel.json)
        if [[ -f "$scene_dir/${OUT_NAME:-${PLY_NAME%.ply}}.voxel.json" ]]; then
            echo "[$scene_name] 体素化: 跳过 (已处理)"
            continue
        fi

        # 并发控制
        while (( running >= MAX_JOBS )); do
            wait -n 2>/dev/null || true
            running=$((running - 1))
        done

        (
            out_dir="${OUTPUT_DIR:-$scene_dir}"
            if run_docker "$scene_dir" "$PLY_NAME" "$out_dir" /dev/null; then
                echo "[$scene_name] 体素化: 完成"
            else
                echo "[$scene_name] 体素化: 失败 (日志: 容器 stderr)"
            fi
        ) &
        running=$((running + 1))
    done

    wait
}


#  主入口
[[ -z "$INPUT_PLY" ]] && usage

if [[ "$BATCH_MODE" == true ]]; then
    process_batch "$INPUT_PLY"
else
    process_single "$INPUT_PLY"
fi

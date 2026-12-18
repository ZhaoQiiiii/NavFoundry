#!/bin/bash
# Shared host-side scene asset readiness and preprocessing helpers.

REQUIRED_FILES=(
    3dgs.ply
    output/mesh_surface.pcd
    output/3dgs.collision.glb
)

scene_assets_ready() {
    local scene_dir="$1"
    local rel
    for rel in "${REQUIRED_FILES[@]}"; do
        [ -s "$scene_dir/$rel" ] || return 1
    done
}

ensure_scene_output_ply_link() {
    local scene_dir="$1"
    local scene_ply="$scene_dir/3dgs.ply"
    local output_ply="$scene_dir/output/3dgs.ply"
    if [ ! -s "$scene_ply" ]; then
        if [ -s "$output_ply" ] && [ ! -L "$output_ply" ]; then
            mv "$output_ply" "$scene_ply" || return 1
        else
            return 0
        fi
    fi
    mkdir -p "$scene_dir/output"
    if [ ! -e "$output_ply" ]; then
        ln -sfn ../3dgs.ply "$output_ply" || return 1
    fi
}

ensure_scene_preprocessed() {
    local scene_dir="$1"
    local scene_name="$2"
    local preprocess_script="$3"
    if ! ensure_scene_output_ply_link "$scene_dir"; then
        echo "错误: 无法创建 output/3dgs.ply 兼容软链" >&2
        return 20
    fi
    if scene_assets_ready "$scene_dir"; then
        return 0
    fi
    local lock_file="$scene_dir/.preprocess.lock"
    exec 9>"$lock_file" || return 20
    flock 9
    if ! ensure_scene_output_ply_link "$scene_dir"; then
        echo "错误: 无法创建 output/3dgs.ply 兼容软链" >&2
        exec 9>&-
        return 20
    fi
    if scene_assets_ready "$scene_dir"; then
        exec 9>&-
        return 0
    fi
    echo "[preprocess] 场景 $scene_name 产物不齐，开始预处理 ..."
    local preprocess_rc=0
    bash "$preprocess_script" --scene "$scene_name" || preprocess_rc=$?
    if ! ensure_scene_output_ply_link "$scene_dir"; then
        echo "错误: 无法创建 output/3dgs.ply 兼容软链" >&2
        exec 9>&-
        return 20
    fi
    if ! scene_assets_ready "$scene_dir"; then
        echo "错误: 场景预处理未完成 (preprocess exit $preprocess_rc)，不创建采集容器" >&2
        exec 9>&-
        return 20
    fi
    exec 9>&-
    return 0
}

#!/bin/bash
# Splat-Transform 工具集 — 统一调度入口

# 用法: 
#   bash splat-transform_tools.sh {decompress|voxelize} [参数...]

# 示例:
#   bash splat-transform_tools.sh decompress /path/to/dataset 8
#   bash splat-transform_tools.sh voxelize scene.ply --indoor --collision-mesh


if ! docker image inspect splat-transform &>/dev/null; then
    echo "错误: splat-transform 镜像不存在，请先构建！" >&2
    exit 1
fi


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi
TOOLS_DIR="$TOOLS_ROOT/splat-transform_tools"


case "${1:-}" in
    decompress)
        shift
        bash "$TOOLS_DIR/decompress.sh" "$@"
        ;;
    voxelize)
        shift
        bash "$TOOLS_DIR/voxelize.sh" "$@"
        ;;
    *)
        echo "用法: splat-transform_tools.sh {decompress|voxelize} [参数...]" >&2
        echo "" >&2
        echo "子命令:" >&2
        echo "  decompress  批量解压数据集中的压缩 splat 文件" >&2
        echo "  voxelize    从 PLY 生成体素地图 & 碰撞 mesh" >&2
        exit 1
        ;;
esac

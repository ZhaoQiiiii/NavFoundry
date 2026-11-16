#!/bin/bash
set -euo pipefail

# 构建项目用到的两个镜像：
#   docker/Dockerfile.base            -> zero-foundry:latest（collection / planning，Ubuntu 20.04 + ROS Noetic）
#   docker/Dockerfile.splat-transform -> splat-transform:latest（PLY 解压 / 体素化，Ubuntu 22.04 + CUDA）
# 用法：bash scripts/build_image.sh [base|splat-transform|all] [--force]
#   默认构建全部；镜像已存在则跳过，--force 强制重建。
#   构建期需要联网，代理默认走本机 7890，换机器时 export http_proxy / https_proxy 覆盖，
#   置空（http_proxy=）则不带代理；大写 HTTP_PROXY 优先于小写 http_proxy。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(realpath "$SCRIPT_DIR/..")"
DOCKERFILES_DIR="$REPO_ROOT/docker"

BASE_IMAGE="zero-foundry:latest"
SPLAT_IMAGE="splat-transform:latest"

usage() {
    echo "Usage: build_image.sh [base|splat-transform|all] [--force]" >&2
    exit 1
}

FORCE=0
TARGETS=()
for arg in "$@"; do
    case "$arg" in
        base|splat-transform) TARGETS+=("$arg") ;;
        all) TARGETS=(base splat-transform) ;;
        --force|-f) FORCE=1 ;;
        --help|-h) usage ;;
        *) echo "错误: 未知参数 '$arg'" >&2; usage ;;
    esac
done
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(base splat-transform)

command -v docker >/dev/null 2>&1 || { echo "错误: 没有可用的 docker" >&2; exit 1; }

# 构建期需要联网（GitHub 下载 CMake、uv 安装 Python 与依赖、npm 安装 splat-transform）。
HTTP_PROXY_ARG="${HTTP_PROXY-${http_proxy-http://127.0.0.1:7890}}"
HTTPS_PROXY_ARG="${HTTPS_PROXY-${https_proxy-http://127.0.0.1:7890}}"
BUILD_ARGS=()
[ -n "$HTTP_PROXY_ARG" ] && BUILD_ARGS+=(
    --build-arg "http_proxy=$HTTP_PROXY_ARG"
    --build-arg "HTTP_PROXY=$HTTP_PROXY_ARG"
)
[ -n "$HTTPS_PROXY_ARG" ] && BUILD_ARGS+=(
    --build-arg "https_proxy=$HTTPS_PROXY_ARG"
    --build-arg "HTTPS_PROXY=$HTTPS_PROXY_ARG"
)

# 代理端口不通时尽早告警：否则每条 RUN 各自超时，看起来就像构建"卡住"。
if [ -n "$HTTP_PROXY_ARG" ]; then
    proxy_hostport="${HTTP_PROXY_ARG#*://}"
    proxy_hostport="${proxy_hostport%%/*}"
    if ! timeout 3 bash -c "exec 3<>/dev/tcp/${proxy_hostport%:*}/${proxy_hostport##*:}" 2>/dev/null; then
        echo "警告: 代理 ${HTTP_PROXY_ARG} 连不上，构建会反复超时" >&2
    fi
fi

build_image() {
    local image="$1" dockerfile="$2"
    [ -f "$DOCKERFILES_DIR/$dockerfile" ] || { echo "错误: 找不到 $DOCKERFILES_DIR/$dockerfile" >&2; exit 1; }

    # 已构建过就跳过，避免重复跑几十分钟的构建。
    if docker image inspect "$image" >/dev/null 2>&1; then
        if [ "$FORCE" -eq 0 ]; then
            echo "==> 已存在 $image，跳过（需要重建请加 --force）"
            return 0
        fi
        echo "==> 已存在 $image，--force: 重建，旧镜像变为 <none>"
    fi

    echo "==> 构建 $image"
    echo "==> Dockerfile $DOCKERFILES_DIR/$dockerfile"
    echo "==> 代理 ${HTTP_PROXY_ARG:-（不使用）}"

    # 两个 Dockerfile 都没有从上下文 COPY 文件，上下文用 docker/ 即可，
    # 避免把整个仓库（含 .git、子模块）打包给 daemon。
    (
        cd "$DOCKERFILES_DIR"
        docker build \
            --network host \
            "${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}" \
            -t "$image" \
            -f "$dockerfile" .
    )
    echo "==> 构建完成: $image"
}

for target in "${TARGETS[@]}"; do
    case "$target" in
        base)            build_image "$BASE_IMAGE"  Dockerfile.base ;;
        splat-transform) build_image "$SPLAT_IMAGE" Dockerfile.splat-transform ;;
    esac
done

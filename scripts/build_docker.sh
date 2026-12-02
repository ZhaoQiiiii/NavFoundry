#!/bin/bash
# build_docker.sh — 构建 ZeroFoundry 的两个 Docker 镜像。
#
# 用法: bash scripts/build_docker.sh [base|splat-transform|all] [--force] [--no-proxy]
#
#   base             只构建 Dockerfile.base（zero-foundry:latest）
#   splat-transform  只构建 Dockerfile.splat-transform（splat-transform:latest）
#   all / 缺省       两个都构建
#   --force, -f      已存在的镜像也重建
#   --no-proxy       直连构建，不使用代理
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(realpath "$SCRIPT_DIR/..")"
DOCKERFILES_DIR="$REPO_ROOT/docker"

BASE_IMAGE="zero-foundry:latest"
SPLAT_IMAGE="splat-transform:latest"

usage() {
    sed -n '/^# 用法:/,/^#   --no-proxy/p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

FORCE=0
NO_PROXY_FLAG=0
TARGETS=()
for arg in "$@"; do
    case "$arg" in
        base|splat-transform) TARGETS+=("$arg") ;;
        all) TARGETS=(base splat-transform) ;;
        --force|-f) FORCE=1 ;;
        --no-proxy) NO_PROXY_FLAG=1 ;;
        --help|-h) usage 0 ;;
        *) echo "错误: 未知参数 '$arg'" >&2; usage ;;
    esac
done
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(base splat-transform)

command -v docker >/dev/null 2>&1 || { echo "错误: 没有可用的 docker" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "错误: Docker daemon 不可用（docker info 失败）" >&2; exit 1; }

# 构建期需要联网（GitHub 下载 CMake、uv 安装 Python 与依赖、npm 安装 splat-transform）。
HTTP_PROXY_ARG=""
HTTPS_PROXY_ARG=""
if [ "$NO_PROXY_FLAG" -eq 0 ]; then
    # 按协议分别记录是否由用户显式设置：默认值不可达只警告，显式值不可达才失败
    HTTP_EXPLICIT=0
    HTTPS_EXPLICIT=0
    if [ -n "${HTTP_PROXY-}" ] || [ -n "${http_proxy-}" ]; then
        HTTP_EXPLICIT=1
    fi
    if [ -n "${HTTPS_PROXY-}" ] || [ -n "${https_proxy-}" ]; then
        HTTPS_EXPLICIT=1
    fi
    HTTP_PROXY_ARG="${HTTP_PROXY-${http_proxy-http://127.0.0.1:7890}}"
    HTTPS_PROXY_ARG="${HTTPS_PROXY-${https_proxy-http://127.0.0.1:7890}}"

    # 代理端口不通时尽早失败：否则每条 RUN 各自超时，看起来就像构建"卡住"。
    probe_proxy() {
        local url="$1" hostport host port
        hostport="${url#*://}"
        hostport="${hostport%%/*}"
        hostport="${hostport##*@}"  # 去掉 user:pass@
        if [[ "$hostport" == *:* && "${hostport##*:}" =~ ^[0-9]+$ ]]; then
            host="${hostport%:*}"
            port="${hostport##*:}"
        else
            host="$hostport"
            port=80
            case "$url" in
                https://*) port=443 ;;
            esac
        fi
        timeout 3 bash -c "exec 3<>/dev/tcp/${host}/${port}" 2>/dev/null
    }

    # 返回 0=可直接使用；1=默认代理不可达、调用方应清空；显式代理不可达则直接退出
    resolve_proxy() {
        local url="$1" explicit="$2"
        [ -n "$url" ] || return 0
        probe_proxy "$url" && return 0
        if [ "$explicit" -eq 1 ]; then
            echo "错误: 代理 $url 连不上；请检查代理服务，或用 --no-proxy 直连构建" >&2
            exit 1
        fi
        echo "警告: 默认代理 $url 连不上，本次不使用代理（直连构建）" >&2
        return 1
    }

    if [ "$HTTP_PROXY_ARG" = "$HTTPS_PROXY_ARG" ]; then
        # 同一 URL 只探测一次；任一协议显式设置即按显式处理
        if ! resolve_proxy "$HTTP_PROXY_ARG" "$(( HTTP_EXPLICIT | HTTPS_EXPLICIT ))"; then
            HTTP_PROXY_ARG=""
            HTTPS_PROXY_ARG=""
        fi
    else
        resolve_proxy "$HTTP_PROXY_ARG" "$HTTP_EXPLICIT" || HTTP_PROXY_ARG=""
        resolve_proxy "$HTTPS_PROXY_ARG" "$HTTPS_EXPLICIT" || HTTPS_PROXY_ARG=""
    fi
fi

BUILD_ARGS=()
[ -n "$HTTP_PROXY_ARG" ] && BUILD_ARGS+=(
    --build-arg "http_proxy=$HTTP_PROXY_ARG"
    --build-arg "HTTP_PROXY=$HTTP_PROXY_ARG"
)
[ -n "$HTTPS_PROXY_ARG" ] && BUILD_ARGS+=(
    --build-arg "https_proxy=$HTTPS_PROXY_ARG"
    --build-arg "HTTPS_PROXY=$HTTPS_PROXY_ARG"
)

# zero-foundry:latest 通过 `COPY --from=robokit` 引用 RoboKit 镜像，
# 所以重建 base 前必须先用子模块里记录的版本构建 robokit:latest。
# 默认跳过已存在的 zero-foundry:latest 时，这里也同步跳过。
build_robokit_prerequisite() {
    if docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 && [ "$FORCE" -eq 0 ]; then
        return 0
    fi

    local robokit_build="$REPO_ROOT/runtime/RoboKit/scripts/build.sh"
    [ -f "$robokit_build" ] || {
        echo "错误: 找不到 $robokit_build" >&2
        echo "      请先初始化子模块: git submodule update --init runtime/RoboKit" >&2
        exit 1
    }

    echo "==> 构建前置镜像 robokit:latest（runtime/RoboKit）"
    local -a robokit_args=()
    [ "$NO_PROXY_FLAG" -eq 1 ] && robokit_args+=(--no-proxy)
    # RoboKit build.sh 以 HTTP 代理是否存在决定是否走代理；只设置 HTTPS 代理时
    # 它会继承 HTTPS_PROXY 后回退探测默认 HTTP 代理并失败。这里显式覆盖四个
    # 变量，并在没有可用 HTTP 代理时让 RoboKit 直接 --no-proxy。
    local -a robokit_env=(
        "HTTP_PROXY=$HTTP_PROXY_ARG" "HTTPS_PROXY=$HTTPS_PROXY_ARG"
        "http_proxy=$HTTP_PROXY_ARG" "https_proxy=$HTTPS_PROXY_ARG"
    )
    if [ -z "$HTTP_PROXY_ARG" ] && [ "$NO_PROXY_FLAG" -eq 0 ]; then
        robokit_args+=(--no-proxy)
    fi
    env "${robokit_env[@]}" \
        bash "$robokit_build" "${robokit_args[@]+"${robokit_args[@]}"}"
}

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

    # Dockerfile 均在 docker/，仅使用该目录作为上下文，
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
        base)
            build_robokit_prerequisite
            build_image "$BASE_IMAGE" Dockerfile.base
            ;;
        splat-transform) build_image "$SPLAT_IMAGE" Dockerfile.splat-transform ;;
    esac
done

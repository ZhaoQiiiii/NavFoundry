#!/bin/bash
# setup.sh — 构建 ZeroFoundry 的三个 Docker 镜像。
#
# 用法: bash pipelines/scene2data/scripts/setup.sh [scene2data|robokit|splat-transform|all] [--force] [--no-proxy]
#
#   scene2data       构建 Dockerfile.scene2data（zero-foundry:scene2data）
#   robokit          构建渲染服务镜像 robokit:latest
#   splat-transform  构建 Dockerfile.splat-transform（splat-transform:latest）
#   all / 缺省       三个都构建（scene2data → robokit → splat-transform）
# 镜像构建完成后，最后创建/更新宿主机 .venv（preprocess 需要）。
#   --force, -f      已存在的镜像也重建，并重建宿主机 .venv
#   --no-proxy       直连构建，不使用代理
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$REPO_ROOT/pipelines/scene2data/runtime/utils/config_entry.sh" exec "$0" "$@"
fi
DOCKERFILES_DIR="$REPO_ROOT/docker"

BASE_IMAGE="zero-foundry:scene2data"
ROBOKIT_IMAGE="robokit:latest"
SPLAT_IMAGE="splat-transform:latest"

usage() {
    sed -n '/^# 用法:/,/^#   --no-proxy/p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

skip_build() {
    echo "⏭️ 跳过构建: $1（已存在，需要重建请加 --force）"
    echo
}

start_build() {
    echo "🚀 开始构建: $1"
}

finish_build() {
    echo "⭐ 完成构建: $1"
    echo
}

FORCE=0
NO_PROXY_FLAG=0
TARGETS=()
for arg in "$@"; do
    case "$arg" in
        scene2data|robokit|splat-transform) TARGETS+=("$arg") ;;
        all) TARGETS=(scene2data robokit splat-transform) ;;
        --force|-f) FORCE=1 ;;
        --no-proxy) NO_PROXY_FLAG=1 ;;
        --help|-h) usage 0 ;;
        *) echo "错误: 未知参数 '$arg'" >&2; usage ;;
    esac
done
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(scene2data robokit splat-transform)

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

# 渲染服务镜像由 renderer_service.sh 在运行时使用，不参与 scene2data 镜像构建。
build_robokit() {
    if docker image inspect "$ROBOKIT_IMAGE" >/dev/null 2>&1 && [ "$FORCE" -eq 0 ]; then
        skip_build "$ROBOKIT_IMAGE"
        return 0
    fi

    local robokit_build="$COLLECTION_ROOT/vendor/RoboKit/scripts/build.sh"
    [ -f "$robokit_build" ] || {
        echo "错误: 找不到 $robokit_build" >&2
        echo "      请确认 pipelines/scene2data/vendor/RoboKit 已随仓库提供" >&2
        exit 1
    }

    start_build "$ROBOKIT_IMAGE"
    echo "==> 来源: pipelines/scene2data/vendor/RoboKit"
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
    finish_build "$ROBOKIT_IMAGE"
}

build_image() {
    local image="$1" dockerfile="$2"
    [ -f "$DOCKERFILES_DIR/$dockerfile" ] || { echo "错误: 找不到 $DOCKERFILES_DIR/$dockerfile" >&2; exit 1; }

    # 已构建过就跳过，避免重复跑几十分钟的构建。
    if docker image inspect "$image" >/dev/null 2>&1; then
        if [ "$FORCE" -eq 0 ]; then
            skip_build "$image"
            return 0
        fi
        echo "==> --force 重建，旧镜像将变为 <none>"
    fi

    start_build "$image"
    echo "==> Dockerfile $DOCKERFILES_DIR/$dockerfile"
    echo "==> 代理 ${HTTP_PROXY_ARG:-（不使用）}"

    # Dockerfile 均在 docker/，仅使用该目录作为上下文，
    # 避免把整个仓库（含 .git 等无关内容）打包给 daemon。
    (
        cd "$DOCKERFILES_DIR"
        docker build \
            --network host \
            "${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}" \
            -t "$image" \
            -f "$dockerfile" .
    )
    finish_build "$image"
}

setup_host_venv() {
    local venv_dir="$COLLECTION_ROOT/.venv"
    local -a deps=(
        numpy==2.2.6
        scipy==1.15.3
        trimesh==5.2.2
        rtree==1.4.1
        matplotlib
        "openai>=1.0"
        "Pillow>=9.0"
        plyfile
        pyyaml
        tqdm
    )
    local -a mirrors=()
    if [ -n "${SCENE2DATA_PIP_INDEX_URL:-}" ]; then
        mirrors=("$SCENE2DATA_PIP_INDEX_URL")
    elif [ -n "${PIP_INDEX_URL:-}" ]; then
        mirrors=("$PIP_INDEX_URL")
    else
        mirrors=(
            "https://pypi.tuna.tsinghua.edu.cn/simple"
            "https://mirrors.aliyun.com/pypi/simple"
            "https://pypi.org/simple"
        )
    fi

    echo "🚀 准备宿主机 Python 环境: $venv_dir"
    if ! command -v uv &>/dev/null; then
        echo "[info] 未找到 uv，自动安装..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        if ! command -v uv &>/dev/null; then
            echo "错误: uv 安装失败，请手动安装" >&2
            echo " curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
            exit 1
        fi
    fi

    if [ "$FORCE" -eq 1 ] && [ -d "$venv_dir" ]; then
        echo "[info] --force: 删除旧虚拟环境"
        rm -rf "$venv_dir"
    fi

    if [ -d "$venv_dir" ] && [ ! -x "$venv_dir/bin/python" ]; then
        echo "错误: $venv_dir 已存在但不是有效虚拟环境，请加 --force 删除重建" >&2
        exit 1
    fi

    if [ -x "$venv_dir/bin/python" ]; then
        echo "[info] 复用已有虚拟环境: $venv_dir"
    else
        echo "[info] 创建虚拟环境: $venv_dir"
        uv venv --python "$(command -v python3)" "$venv_dir"
    fi

    local mirror installed=0
    for mirror in "${mirrors[@]}"; do
        echo "[info] 安装依赖 (镜像: $mirror)"
        if VIRTUAL_ENV="$venv_dir" uv pip install \
            --index-url "$mirror" \
            "${deps[@]}"; then
            installed=1
            break
        fi
        echo "警告: 镜像 $mirror 安装失败，尝试下一个镜像" >&2
    done
    if [ "$installed" -ne 1 ]; then
        echo "错误: 所有 PyPI 镜像均安装失败" >&2
        exit 1
    fi
    echo "⭐ 完成宿主机 Python 环境"
    echo
}

for target in "${TARGETS[@]}"; do
    case "$target" in
        scene2data) build_image "$BASE_IMAGE" Dockerfile.scene2data ;;
        robokit) build_robokit ;;
        splat-transform) build_image "$SPLAT_IMAGE" Dockerfile.splat-transform ;;
    esac
done

setup_host_venv

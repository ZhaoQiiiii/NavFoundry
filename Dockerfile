FROM nvidia/cuda:12.8.1-devel-ubuntu20.04

LABEL maintainer="iinnoovo123@gmail.com"
ENV DEBIAN_FRONTEND=noninteractive

# =======================================================
# 1. 网络代理与镜像源替换
# =======================================================
ARG PROXY_URL="http://127.0.0.1:7890"
ENV http_proxy=${PROXY_URL} \
    https_proxy=${PROXY_URL} \
    HTTP_PROXY=${PROXY_URL} \
    HTTPS_PROXY=${PROXY_URL} \
    no_proxy="localhost,127.0.0.1,mirrors.aliyun.com,registry.npmmirror.com,pypi.nvidia.com" \
    NO_PROXY="localhost,127.0.0.1,mirrors.aliyun.com,registry.npmmirror.com,pypi.nvidia.com"

# 替换 Ubuntu 源为阿里云镜像（清华源 CDN 对 .deb 文件 GET 请求有 403 bug）
RUN sed -i 's|http://archive.ubuntu.com/ubuntu/|http://mirrors.aliyun.com/ubuntu/|g' /etc/apt/sources.list && \
    sed -i 's|http://security.ubuntu.com/ubuntu/|http://mirrors.aliyun.com/ubuntu/|g' /etc/apt/sources.list && \
    sed -i 's|http://ports.ubuntu.com/ubuntu-ports/|http://mirrors.aliyun.com/ubuntu-ports/|g' /etc/apt/sources.list && \
    echo 'Acquire::http::Proxy::mirrors.aliyun.com "DIRECT";'  > /etc/apt/apt.conf.d/99no-proxy && \
    echo 'Acquire::https::Proxy::mirrors.aliyun.com "DIRECT";' >> /etc/apt/apt.conf.d/99no-proxy


# =======================================================
# 2. 系统基础工具与语言环境
# =======================================================
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && \
    apt-get update && \
    apt-get install -q -y --no-install-recommends \
        locales \
        tzdata \
        ca-certificates \
        gnupg2 \
        lsb-release \
        software-properties-common \
        build-essential \
        ninja-build \
        git \
        curl \
        wget \
        tmux \
        pkg-config \
        ccache && \
    echo 'Etc/UTC' > /etc/timezone && \
    ln -sf /usr/share/zoneinfo/Etc/UTC /etc/localtime && \
    locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8 && \
    rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8


# =======================================================
# 3. 开发库与 GUI 组件
# =======================================================
RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && \
    apt-get update && \
    apt-get install -q -y --no-install-recommends \
        python3 \
        python3-dev \
        python3-pip \
        python3-empy \
        libffi-dev \
        libjpeg-dev \
        libpng-dev \
        libgl1 \
        libglib2.0-0 \
        libx11-dev \
        libglfw3-dev \
        libglm-dev \
        libomp-dev \
        libglvnd-dev \
        libgl1-mesa-dev \
        libegl1-mesa-dev \
        libarmadillo-dev \
        qtbase5-dev \
        xdotool \
        dbus \
        fontconfig \
        fonts-wqy-zenhei && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 4. 安装 Node.js 20.x 与 splat-transform
# =======================================================
RUN curl -fsSL https://deb.nodesource.com/setup_20.x -o /tmp/setup_node.sh && \
    bash /tmp/setup_node.sh && \
    rm /tmp/setup_node.sh && \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && \
    apt-get update && \
    apt-get install -y --no-install-recommends nodejs && \
    npm config set registry https://registry.npmmirror.com && \
    npm install -g @playcanvas/splat-transform && \
    splat-transform --help >/dev/null 2>&1 || true && \
    npm cache clean --force && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 5. 安装 CMake 3.23.5
# =======================================================
RUN wget \
        https://github.com/Kitware/CMake/releases/download/v3.23.5/cmake-3.23.5-linux-x86_64.sh && \
    mkdir -p /opt/cmake && \
    sh cmake-3.23.5-linux-x86_64.sh --prefix=/opt/cmake --skip-license && \
    ln -sf /opt/cmake/bin/cmake /usr/local/bin/cmake && \
    cmake --version && \
    rm cmake-3.23.5-linux-x86_64.sh


# =======================================================
# 6. 安装 ROS Noetic
# =======================================================
ENV ROS_DISTRO=noetic

RUN mkdir -p /usr/share/keyrings && \
    curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc \
        | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] https://mirrors.aliyun.com/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1-latest.list && \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ros-noetic-desktop \
        ros-noetic-pcl-ros \
        ros-noetic-pcl-conversions \
        ros-noetic-catkin \
        python3-rosdep \
        python3-rosinstall \
        python3-rosinstall-generator \
        python3-wstool && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 7. 安装 uv，并创建 Python 3.10 虚拟环境
# =======================================================
RUN curl -fsSL https://github.com/astral-sh/uv/releases/download/0.11.18/uv-x86_64-unknown-linux-gnu.tar.gz -o uv.tar.gz && \
    tar -xzf uv.tar.gz && \
    mv uv-x86_64-unknown-linux-gnu/uv /bin/ && \
    mv uv-x86_64-unknown-linux-gnu/uvx /bin/ && \
    rm -rf uv.tar.gz uv-x86_64-unknown-linux-gnu

RUN uv python install 3.10 && \
    uv venv --python=3.10 /opt/gscollv1

ENV PATH="/opt/gscollv1/bin:$PATH" \
    CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    MAX_JOBS=8 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"

# GPU 架构参考：
# RTX 20 / T4: 7.5
# A100: 8.0
# RTX 30 / A10 / A40: 8.6
# RTX 40 / L4 / L40 / L40S: 8.9
# H100 / H200: 9.0
# RTX 50 / Blackwell: 10.0 或 12.0+PTX


# =======================================================
# 8. 安装 PyTorch cu128 与常用 Python 依赖
# =======================================================
RUN uv pip install --no-cache \
        pip setuptools wheel ninja && \
    uv pip install --no-cache \
        torch==2.7.0 \
        --extra-index-url https://download.pytorch.org/whl/cu128 && \
    uv pip install --no-cache \
        numpy==1.26.4 \
        scipy \
        opencv-python==4.10.0.84 \
        plyfile \
        rospkg \
        catkin_pkg \
        empy==3.3.4 \
        defusedxml \
        trimesh \
        usd-core \
        shapely \
        rtree \
        matplotlib \
        pandas \
        catkin-tools


# =======================================================
# 9. 从源码编译安装 gsplat
# =======================================================
RUN uv pip install --no-cache \
        --no-binary gsplat \
        --no-build-isolation \
        gsplat


# =======================================================
# 10. 设置容器启动环境
# =======================================================
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc && \
    echo "source /opt/gscollv1/bin/activate" >> /root/.bashrc

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,display,compute,utility
ENV DISABLE_ROS1_EOL_WARNINGS=1
ENV CCACHE_DIR=/workspace/.ccache
ENV CCACHE_MAXSIZE=10G

WORKDIR /workspace
CMD ["/bin/bash"]
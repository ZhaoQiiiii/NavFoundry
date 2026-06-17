FROM nvidia/cuda:12.8.1-devel-ubuntu20.04

LABEL maintainer="iinnoovo123@gmail.com"
ENV DEBIAN_FRONTEND=noninteractive

# =====================================
# 1. 网络代理与镜像源替换
# =====================================
ARG PROXY_URL="http://127.0.0.1:7890"
ENV http_proxy=${PROXY_URL} \
    https_proxy=${PROXY_URL} \
    HTTP_PROXY=${PROXY_URL} \
    HTTPS_PROXY=${PROXY_URL} \
    no_proxy="localhost,127.0.0.1,::1" \
    NO_PROXY="localhost,127.0.0.1,::1"

RUN sed -i 's/archive.ubuntu.com/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list && \
    sed -i 's/security.ubuntu.com/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list


# =======================================================
# 2. 系统基础环境初始化
# =======================================================
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
    echo 'Etc/UTC' > /etc/timezone && \
    ln -sf /usr/share/zoneinfo/Etc/UTC /etc/localtime && \
    apt-get update && \
    apt-get install -q -y --no-install-recommends \
    tzdata \
    ca-certificates \
    gnupg2 \
    lsb-release \
    software-properties-common && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 3. 安装开发常用工具
# =======================================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    build-essential \
    ninja-build \
    git \
    git-lfs \
    curl \
    vim \
    tmux \
    wget \
    htop \
    net-tools \
    unzip \
    pkg-config \
    libjpeg-dev \
    libpng-dev \
    libglfw3-dev \
    libglm-dev \
    libx11-dev \
    libomp-dev \
    libglvnd-dev \
    libgl1-mesa-dev \
    libegl1-mesa-dev \
    libcgal-dev \
    libompl-dev \
    libzmqpp-dev \
    libxml2-dev \
    libarmadillo-dev \
    && rm -rf /var/lib/apt/lists/*


# =======================================================
# 4. 安装 Node.js (20.x) 和 npm
# =======================================================
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
    apt-get install -y --no-install-recommends nodejs && \
    npm config set registry https://registry.npmmirror.com && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 5. 安装 CMake (v3.23.5)
# =======================================================
RUN wget --no-check-certificate https://github.com/Kitware/CMake/releases/download/v3.23.5/cmake-3.23.5-linux-x86_64.sh \
    && mkdir -p /opt/cmake \
    && sh /cmake-3.23.5-linux-x86_64.sh --prefix=/opt/cmake --skip-license \
    && ln -s /opt/cmake/bin/cmake /usr/local/bin/cmake \
    && rm /cmake-3.23.5-linux-x86_64.sh


# =======================================================
# 6. 安装 igraph 0.10.16 (从源码编译)
# =======================================================
RUN wget https://github.com/igraph/igraph/releases/download/0.10.16/igraph-0.10.16.tar.gz \
    && tar -xzf igraph-0.10.16.tar.gz \
    && cd igraph-0.10.16 \
    && mkdir -p build && cd build \
    && cmake .. \
      -DBUILD_SHARED_LIBS=ON \
      -DIGRAPH_GLPK_SUPPORT=OFF \
      -DIGRAPH_GRAPHML_SUPPORT=OFF \
      -DIGRAPH_OPENMP_SUPPORT=OFF \
      -DIGRAPH_USE_INTERNAL_BLAS=ON \
      -DIGRAPH_USE_INTERNAL_LAPACK=ON \
      -DIGRAPH_USE_INTERNAL_ARPACK=ON \
      -DIGRAPH_USE_INTERNAL_GLPK=OFF \
      -DIGRAPH_USE_INTERNAL_GMP=ON \
      -DIGRAPH_WARNINGS_AS_ERRORS=OFF \
      -DCMAKE_BUILD_TYPE=Debug \
    && make -j$(nproc) \
    && make install \
    && ldconfig \
    && cd / \
    && rm -rf igraph-0.10.16 igraph-0.10.16.tar.gz
    
    
# =======================================================
# 7. 安装 ROS Noetic
# =======================================================
ENV ROS_DISTRO=noetic
RUN apt-key adv --keyserver 'hkp://keyserver.ubuntu.com:80' --recv-key C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654 && \
    echo "deb https://mirrors.tuna.tsinghua.edu.cn/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros1-latest.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    ros-noetic-desktop-full \
    python3-rosdep \
    python3-rosinstall \
    python3-rosinstall-generator \
    python3-wstool && \
    rm -rf /var/lib/apt/lists/*


# =======================================================
# 8. 安装 MAVROS & PlotJuggler
# =======================================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-mavros \
    ros-${ROS_DISTRO}-mavros-extras \
    ros-${ROS_DISTRO}-vision-msgs \
    ros-${ROS_DISTRO}-octomap-rviz-plugins \
    ros-${ROS_DISTRO}-plotjuggler-ros \
    ros-${ROS_DISTRO}-plotjuggler-msgs \
    && wget -e "https_proxy=${PROXY_URL}" https://raw.githubusercontent.com/mavlink/mavros/master/mavros/scripts/install_geographiclib_datasets.sh \
    && bash install_geographiclib_datasets.sh \
    && rm install_geographiclib_datasets.sh \
    && rm -rf /var/lib/apt/lists/*


# ==========================================
# 9. 配置虚拟环境 (Python 3.10)
# ==========================================
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN uv python install 3.10
RUN uv venv --python=3.10 /opt/diffrobot


# ==========================================
# 10. 设置容器环境变量
# ==========================================
RUN echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc && \
    echo "source /opt/diffrobot/bin/activate" >> ~/.bashrc

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,display,compute,utility
ENV DISABLE_ROS1_EOL_WARNINGS=1

WORKDIR /workspace
CMD ["/bin/bash"]


FROM nvidia/cuda:12.8.1-devel-ubuntu20.04

LABEL maintainer="iinnoovo123@gmail.com"
ENV DEBIAN_FRONTEND=noninteractive

# =======================================================
# 1. 网络配置：国内镜像源 + 代理
# =======================================================
ARG http_proxy
ARG https_proxy
ENV http_proxy=${http_proxy} \
  https_proxy=${https_proxy} \
  no_proxy=mirrors.aliyun.com,localhost,127.0.0.1,::1

RUN sed -i 's/archive.ubuntu.com/mirrors.aliyun.com/g' /etc/apt/sources.list && \
  sed -i 's/security.ubuntu.com/mirrors.aliyun.com/g' /etc/apt/sources.list


# =======================================================
# 2. 系统基础工具与语言环境
# =======================================================
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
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
  sshpass \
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
RUN apt-get update && \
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
  fonts-wqy-zenhei \
  ffmpeg \
  libusb-1.0-0-dev \
  && rm -rf /var/lib/apt/lists/*


# =======================================================
# 4. 安装 CMake 3.23.5
# =======================================================
RUN wget \
  https://github.com/Kitware/CMake/releases/download/v3.23.5/cmake-3.23.5-linux-x86_64.sh && \
  mkdir -p /opt/cmake && \
  sh cmake-3.23.5-linux-x86_64.sh --prefix=/opt/cmake --skip-license && \
  ln -sf /opt/cmake/bin/cmake /usr/local/bin/cmake && \
  cmake --version && \
  rm cmake-3.23.5-linux-x86_64.sh


# =======================================================
# 5. 安装 ROS Noetic
# =======================================================
ENV ROS_DISTRO=noetic

RUN mkdir -p /usr/share/keyrings && \
  curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc \
  | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg && \
  echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] https://mirrors.aliyun.com/ros/ubuntu focal main" \
  > /etc/apt/sources.list.d/ros1-latest.list && \
  apt-get update && \
  apt-get install -y --no-install-recommends \
  ros-noetic-desktop \
  ros-noetic-compressed-image-transport \
  ros-noetic-compressed-depth-image-transport \
  ros-noetic-pcl-ros \
  ros-noetic-pcl-conversions \
  ros-noetic-ompl \
  ros-noetic-catkin \
  python3-rosdep \
  python3-rosinstall \
  python3-rosinstall-generator \
  python3-wstool && \
  rm -rf /var/lib/apt/lists/*


# =======================================================
# 6. 安装 uv，并创建 Python 3.10 虚拟环境
# =======================================================
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

RUN uv python install 3.10 && \
  uv venv --python=3.10 /opt/diffrobot && \
  chmod -R a+rwX /opt/diffrobot && \
  chmod 755 /root && \
  chmod -R a+rX /root/.local

ENV PATH="/opt/diffrobot/bin:$PATH" \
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
# 7. 安装 PyTorch cu128 与常用 Python 依赖
# =======================================================
ENV UV_HTTP_TIMEOUT=300
RUN uv pip install --no-cache \
  torch==2.7.0 \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  --index-strategy unsafe-best-match

RUN UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
  uv pip install --no-cache \
  pip setuptools wheel ninja \
  numpy==1.26.4 \
  scipy \
  opencv-python==4.10.0.84 \
  plyfile \
  rospkg \
  catkin_pkg \
  empy==3.3.4 \
  defusedxml \
  trimesh \
  embreex \
  usd-core \
  shapely \
  rtree \
  matplotlib \
  pandas \
  openai \
  Pillow \
  catkin-tools \
  tqdm


# =======================================================
# 8. 从源码编译安装 gsplat
# =======================================================
RUN UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
  uv pip install --no-cache \
  --no-binary gsplat \
  --no-build-isolation \
  gsplat


# =======================================================
# 9. 设置容器启动环境
# =======================================================
RUN echo "source /opt/ros/noetic/setup.bash" >> /etc/bash.bashrc && \
  echo "source /opt/diffrobot/bin/activate" >> /etc/bash.bashrc && \
  echo 'export PATH=$HOME/.local/bin:$PATH' >> /etc/bash.bashrc && \
  sed -i 's/$(groups)/$(groups 2>\/dev\/null)/' /etc/bash.bashrc

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,display,compute,utility
ENV DISABLE_ROS1_EOL_WARNINGS=1
ENV CCACHE_MAXSIZE=10G

WORKDIR /workspace
CMD ["/bin/bash"]
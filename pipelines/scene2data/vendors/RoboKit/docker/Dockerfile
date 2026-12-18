# =====================================================================
# Stage 1: gsplat builder —— 编译 gsplat
# =====================================================================
FROM nvidia/cuda:12.8.1-devel-ubuntu20.04 AS gsplat-builder

LABEL maintainer="iinnoovo123@gmail.com"

ARG HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy
ARG UBUNTU_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN sed -i "s|archive.ubuntu.com|${UBUNTU_MIRROR}|g; s|security.ubuntu.com|${UBUNTU_MIRROR}|g" /etc/apt/sources.list && \
    rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      build-essential \
      ninja-build \
      pkg-config && \
    rm -rf /var/lib/apt/lists/*

# Python 3.10 由 uv 安装到固定路径，运行时阶段原样复制，venv 的符号链接不会断。
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

RUN uv python install 3.10 && \
    uv venv --python 3.10 /opt/gsplat-venv

ENV CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    MAX_JOBS=${MAX_JOBS} \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}

# renderer 运行时只需要 torch/gsplat + 数值/IO 依赖。
# 显式锁定 +cu128 本地版本，避免 uv 从 PyPI 解析到默认 CUDA 构建。
RUN uv pip install --python /opt/gsplat-venv/bin/python --no-cache \
      pip \
      setuptools \
      wheel \
      ninja \
      packaging && \
    uv pip install --python /opt/gsplat-venv/bin/python --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      torch==2.7.0+cu128 && \
    uv pip install --python /opt/gsplat-venv/bin/python --no-cache \
      jaxtyping \
      rich \
      plyfile \
      scipy==1.15.3 \
      numpy==1.26.4 \
      PyYAML && \
    uv pip install --python /opt/gsplat-venv/bin/python --no-cache \
      --no-binary gsplat \
      --no-build-isolation \
      gsplat==1.5.3

# 构建期断言，防止基础镜像或索引把版本悄悄换掉。
RUN /opt/gsplat-venv/bin/python -c "\
from importlib.metadata import version; \
import torch; \
torch_version = version('torch'); \
numpy_version = version('numpy'); \
assert torch_version == '2.7.0+cu128', torch_version; \
assert torch.version.cuda == '12.8', torch.version.cuda; \
assert int(numpy_version.split('.')[0]) < 2, numpy_version; \
import gsplat, scipy, plyfile, yaml, numpy; \
print('renderer deps ok:', torch_version, 'numpy', numpy_version)"

# =====================================================================
# Stage 2: sensor builder —— CUDA 12.8.1 devel + CMake >= 3.24
# =====================================================================
FROM nvidia/cuda:12.8.1-devel-ubuntu20.04 AS lidar-builder

ARG HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy
ARG UBUNTU_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG SENSOR_SIM_ENABLE_CUDA=ON
ARG SENSOR_SIM_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90"

ENV DEBIAN_FRONTEND=noninteractive

RUN sed -i "s|archive.ubuntu.com|${UBUNTU_MIRROR}|g; s|security.ubuntu.com|${UBUNTU_MIRROR}|g" /etc/apt/sources.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      build-essential \
      pkg-config \
      python3-pip \
      libeigen3-dev \
      libpcl-dev \
      libyaml-cpp-dev \
      libjsoncpp-dev && \
    pip3 install --no-cache-dir "cmake==3.28.3" && \
    cmake --version && \
    rm -rf /var/lib/apt/lists/*

# CMake >= 3.24 is required for CUDA language checks and architectures.
RUN cmake --version | head -1 | grep -Eq 'version (3\.(2[4-9]|[3-9][0-9])|[4-9])'

COPY tools/SensorSim /src/SensorSim
RUN cmake -S /src/SensorSim -B /build \
      -DLIDAR_RENDER_ROOT_DIR=/opt/sensor-sim/marsim_render/ \
      -DSENSOR_SIM_SHADER_DIR=/opt/sensor-sim/configs/shaders \
      -DSENSOR_SIM_ENABLE_CUDA=${SENSOR_SIM_ENABLE_CUDA} \
      "-DSENSOR_SIM_CUDA_ARCHITECTURES=${SENSOR_SIM_CUDA_ARCHITECTURES}" \
      -DSENSOR_SIM_BUILD_OPENGL_REFERENCE=OFF \
      -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /build -j"$(nproc)"

# =====================================================================
# Stage 3: runtime base —— CUDA runtime + ROS Noetic bridge + EGL/GL
# =====================================================================
FROM nvidia/cuda:12.8.1-runtime-ubuntu20.04 AS robokit-runtime-base

LABEL maintainer="iinnoovo123@gmail.com"

ARG HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy
ARG UBUNTU_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG ROS_APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros/ubuntu

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=noetic \
    DISABLE_ROS1_EOL_WARNINGS=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=graphics,display,compute,utility

RUN sed -i "s|archive.ubuntu.com|${UBUNTU_MIRROR}|g; s|security.ubuntu.com|${UBUNTU_MIRROR}|g" /etc/apt/sources.list && \
    rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      tzdata \
      ca-certificates \
      gnupg2 \
      lsb-release \
      curl \
      python3 \
      python3-numpy \
      python3-yaml \
      libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# bridge 需要 rospy / cv_bridge / sensor_msgs / nav_msgs，不需要 desktop/rviz。
# keyserver 不可达时回退到 rosdistro 的 ros.asc。
RUN (apt-key adv --keyserver 'hkp://keyserver.ubuntu.com:80' \
       --recv-key C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654 || \
     curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add -) && \
    echo "deb ${ROS_APT_MIRROR} $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros1-latest.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ros-noetic-ros-base \
      ros-noetic-cv-bridge \
      ros-noetic-tf2-ros && \
    rm -rf /var/lib/apt/lists/*

RUN /bin/bash -c 'source /opt/ros/noetic/setup.bash && \
    /usr/bin/python3 -c "import rospy, cv_bridge; from sensor_msgs.msg import Image; from nav_msgs.msg import Odometry; print(\"bridge deps ok\")"'

# SensorSim（LiDAR + 深度）的 C++ 渲染与全局点云 PCD 解析依赖。
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      libpcl-dev \
      libopencv-dev \
      libglfw3 \
      libyaml-cpp0.6 \
      libjsoncpp1 \
      libgl1 \
      libglx0 \
      libglvnd0 \
      libegl1 \
      libgl1-mesa-dri \
      libx11-6 \
      libxrandr2 \
      libxinerama1 \
      libxcursor1 \
      libxi6 \
      xvfb && \
    rm -rf /var/lib/apt/lists/*

# =====================================================================
# Stage 4: robokit:latest
# =====================================================================
FROM robokit-runtime-base AS robokit

COPY --from=gsplat-builder /opt/uv-python /opt/uv-python
COPY --from=gsplat-builder /opt/gsplat-venv /opt/gsplat-venv

WORKDIR /opt/gsplat-render
COPY tools/GsplatRender/ ./runtime/
# 工具默认配置由 scripts/build.sh 从 configs/robokit.yaml 生成。
COPY docker/generated-configs/gsplat.yaml ./config/params.yaml

COPY --from=lidar-builder /build/lidar_render_tcp /opt/sensor-sim/bin/lidar_render_tcp
COPY --from=lidar-builder /build/sensor_sim_tcp /opt/sensor-sim/bin/sensor_sim_tcp
COPY --from=lidar-builder /build/sensor_cuda_probe /opt/sensor-sim/bin/sensor_cuda_probe
COPY tools/SensorSim/marsim_render/config/ /opt/sensor-sim/marsim_render/config/
COPY tools/SensorSim/configs/ /opt/sensor-sim/configs/
COPY tools/SensorSim/runtime/ /opt/sensor-sim/runtime/
COPY docker/generated-configs/sensorsim.yaml /opt/robokit/config/sensorsim.yaml
# 旧路径保留为兼容链接；entrypoint 与旧脚本仍可访问 /opt/lidar-render。
RUN ln -sfn /opt/sensor-sim /opt/lidar-render

COPY docker/entrypoint.sh /opt/robokit/docker/entrypoint.sh
# 渲染器直接调用时用它分配空闲端口。
COPY scripts/lib/port_alloc.sh /opt/robokit/scripts/lib/port_alloc.sh
RUN chmod 0755 /opt/robokit/docker/entrypoint.sh

EXPOSE 19080 19081 19082 19083 19100 19101 19102
ENTRYPOINT ["/opt/robokit/docker/entrypoint.sh"]
CMD ["gsplat", "/data/scene.ply"]

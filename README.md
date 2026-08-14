# GS-Collection

3DGS(3D Gaussian Splatting)场景 + ROS 无人机数据采集流水线:对 InteriorGS 数据集(压缩高斯点云室内场景)进行预处理,在仿真中驾驶无人机飞行,并输出采集到的轨迹与传感器数据。

**本项目可 clone 到任意位置**,所有脚本会自动推导项目根目录,无需固定路径。

## 环境要求

- Ubuntu 20.04+ 宿主机(内核较新的发行版亦可,采集容器为 Ubuntu 20.04 镜像)
- NVIDIA GPU + 驱动(预处理与采集均使用 GPU)
- Docker + NVIDIA Container Toolkit(一次性安装:`sudo bash src/scripts/install_docker.sh`)
- 能访问 Docker Hub / 镜像源的网络

## 新用户安装流程

```bash
# 0. 前置: 安装 Docker + NVIDIA Container Toolkit (需要 sudo, 仅一次)
sudo bash src/scripts/install_docker.sh

# 1. clone 仓库 (任意位置均可, 路径不固定)
git clone <repo-url> && cd GS-Collection

# 2. 构建 (或导入) 两个容器镜像
#    方式 A: 本地构建 (Dockerfile 不依赖仓库内容, 在任意目录构建均可)
docker build -f Dockerfiles/Dockerfile -t gs-collection:latest .
docker build -f Dockerfiles/Dockerfile.splat-transform -t splat-transform .

#    方式 B: 从他人导出的镜像包加载
docker load -i gs-collection.tar.gz
docker load -i splat-transform.tar.gz

# 3. 修改 src/scripts/config.sh 中的数据集配置
#    DATASETS_DIR: 数据集根目录, 必须为宿主机真实存在的绝对路径
#                  (容器内以相同路径 1:1 挂载, 勿填相对路径)
#    DATASET_NAME / TARGET_SCENE_NAME / TARGET_TYPE 等按需修改

# 4. 创建宿主机虚拟环境 (预处理使用, Python 3.10)
bash src/scripts/setup_venv.sh

# 5. 在容器内构建 ROS 工作区 (planner + ros_utils)
bash src/scripts/run_build.sh

# 6. (可选, 仅 data_manager enrich 需要) 配置 VLM 推理连接
cp .envs/example_api.env .envs/vllm.env   # 或 example_ssh.env, 然后填写凭据
```

> 容器内路径固定为 `/workspace/GS-Collection`,由挂载保证,与宿主机 clone 位置无关,无需任何配置。
> 容器名自动带用户后缀(`gs-collection-<用户名>`),多用户 ssh 同一服务器时互不干扰(各自 clone 一份即可,可同时采集——ROS master 端口会自动错开)。

## 常用命令

| 命令 | 作用 |
|------|------|
| `bash src/scripts/run_preprocess.sh` | 预处理 3DGS 场景:解压 → 去噪 → 体素化 → 建图 |
| `bash src/scripts/run_collect.sh` | 飞行采集:任务组 × 执行次数 × 目标点 |
| `bash src/scripts/run_manager.sh [scan\|move\|all\|check [场景名]]` | 采集后数据管理:扫描 / 转移 / enrich / 索引 / 校验 |
| `bash src/scripts/run_build.sh [--clean\|--rebuild] [all\|gcopter\|ros-utils]` | 容器内构建 / 清理 ROS 工作区 |
| `bash src/scripts/container_bash.sh` | 进入 gs-collection 容器 |
| `bash src/scripts/setup_venv.sh [--force]` | 重建宿主机 .venv |

## 文档索引

- [src/ros_ws/planner/README.md](src/ros_ws/planner/README.md) — 规划器工作区(⚠️ 已过时,仍描述 ego-planner-v3;当前实际为统一 GCOPTER)
- [src/ros_ws/ros_utils/README.md](src/ros_ws/ros_utils/README.md) — 渲染 / 点云 / 采集节点
- [src/tools/targets_generator/README.md](src/tools/targets_generator/README.md) — 飞行目标生成
- [src/tools/data_manager/README.md](src/tools/data_manager/README.md) — 采集数据管理
- [src/tools/splat-transform_tools/README.md](src/tools/splat-transform_tools/README.md) — 点云预处理核心
- [src/tools/gs_metadata_generator/README.md](src/tools/gs_metadata_generator/README.md) — 语义标注副流水线
- [src/tools/inference_client/README.md](src/tools/inference_client/README.md) — 云端 VLM 推理客户端

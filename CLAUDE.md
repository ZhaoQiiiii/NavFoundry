# GS-Collection-V1 — 仓库理解总览

> 本文件是项目记忆入口(位于项目根,会话自动加载);分模块细节存于 `memory/` 下的其他 `.md`,**按下方索引，动手改某模块前先读对应文件**(非全部导入,按需查阅)。

## 这是什么

基于 **3DGS(3D Gaussian Splatting)场景 + ROS 的无人机数据采集流水线**。
输入 InteriorGS 数据集(压缩的高斯点云室内场景),让无人机在场景中飞行,产出采集的轨迹与传感数据。

## 顶层入口:四个 `run_*.sh`

`src/run_*.sh` 是四个主流程入口,对应工作流四阶段,顶部是"配置项",逻辑委托给 `src/scripts/` 下同名脚本:

- **`run_build.sh`** — 构建容器与 ROS 工作空间(gcopter、ros_utils 等)。
- **`run_preprocess.sh`** — 预处理:把原始 3DGS 场景加工成可采集/建图的形式(解压→去噪→体素化→建图)。
- **`run_generate.sh`** — 生成阶段(当前近乎占位,后续扩展,可能引入 torch)。
- **`run_collect.sh`** — 采集:在场景中按 任务组 × 执行 × 目标点 批量飞行采集。

## 分模块笔记索引(按需查阅：改哪个模块 → 读哪个文件)

- `memory/scripts.md` — `src/scripts/` 各调度脚本的理解。
- `memory/tools.splat-transform.md` — `src/tools/splat-transform_tools/` 点云加工(预处理核心)。
- `memory/tools.targets-generator.md` — `src/tools/targets_generator/` 飞行目标点生成。
- `memory/tools.data-manager.md` — `src/tools/data_manager/` 采集数据管理。
- `memory/tools.gs-metadata-generator.md` — `src/tools/gs_metadata_generator/` 语义元数据/标注支线。
- `memory/ros_ws.gcopter.md` — `src/ros_ws/gcopter` 轨迹优化与四旋翼仿真栈。
- `memory/ros_ws.ros_utils.md` — `src/ros_ws/ros_utils` 渲染/点云/桥接/采集节点。

## 顶层目录速览

- `src/scripts/` — 各阶段实现与调度脚本。
- `src/tools/` — 独立工具(点云处理、目标点生成、数据管理、元数据生成)。
- `src/ros_ws/` — ROS 工作空间:`gcopter`(轨迹优化)、`ego-planner-v3`(规划)、`ros_utils`(渲染/桥接/采集)。
- `Dockerfiles/` — 主 `Dockerfile`(ROS+采集)、`Dockerfile.splat-transform`(点云处理)。
- `datasets/` — 数据集(不入库),按 `InteriorGS_xxxx_yyyy/场景/` 组织。

## 容器架构(双镜像是必需,不能合并)

- **`gs-collection:v1`** — 主环境,绑定 **ROS Noetic → Ubuntu 20.04 (focal)**,采集/建图都在此。
- **`splat-transform`** — 专跑点云解压/体素化,基于较新系统 + GPU。

**为何不能合并**:splat-transform 的 GPU Dawn 原生模块要求 `GLIBC_2.32`,而 focal 锁死 2.31 不可升级 → 双镜像分立是物理约束,别再尝试合并。

两镜像运行方式相反(硬约束):
- `splat-transform` 必须 `--user $(id -u):$(id -g)`。
- `gs-collection:v1` **不能** `--user`(解释器会找不到模块),需以 root 跑。

## Python 环境约定

- 预处理用宿主机项目内 **`.venv`**(numpy/scipy),**预先手动创建**;脚本只检查+调用,缺失即报错(不自动创建)。
- 未来可能引入 torch,并把 generation 与 preprocess 合并到同一 `.venv`;倾向用 **uv** 管理。

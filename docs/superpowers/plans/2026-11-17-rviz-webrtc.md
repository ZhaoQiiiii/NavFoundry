# RViz WebRTC 服务器运行修改计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在无显示器的服务器上运行现有采集流程和 RViz，本地浏览器通过 WebRTC 查看画面、操作 RViz。

**Architecture:** 保留 zero-foundry 与 splat-transform 两种镜像及各自职责。在 zero-foundry 容器中提供专用 X11 图形会话、轻量窗口管理器和 WebRTC 远程桌面服务，RViz 保持随任务组启动，图形会话与串流服务独立常驻。默认本地显示模式，远程模式显式启用。

**Tech Stack:** ROS Noetic / Ubuntu 20.04、RViz / Qt / OpenGL、Docker NVIDIA runtime、X11、优先评估 Selkies WebRTC、HTTPS / ICE / 可选 TURN。

**Spec:** 本文“设计边界与接口”及本次对话中用户提出的服务器 RViz 经 WebRTC 转发需求。本文是待审阅的实施计划，不代表已验证部署方案。

## Global Constraints

- 所有 ROS、图形渲染和串流服务在容器内运行；宿主机只做容器编排及既有允许的预处理。
- 不合并 zero-foundry 与 splat-transform，不引入第三个必需业务容器。
- 保持 Ubuntu 20.04 / ROS Noetic；不升级系统 glibc。
- 不修改宿主机 .venv 或容器 /opt/diffrobot 的依赖；串流 Python 依赖放独立 /opt/remote-desktop 环境。
- 参数统一由 scripts/config.sh export；密码、TURN 凭据、证书私钥放 git-ignored 的 .envs，不写进配置或日志。
- 不改变任务类型、规划输入、数据格式、进度文件与 collect_dataset.sh 退出码语义。
- 不扩展 scenes/、data/、temp/ 等数据目录，不提交运行产物。
- 当前 .gitignore、scripts/run_collect.sh 已有用户修改，实施时基于现状做最小补丁，不覆盖或回退。
- 此次只编写计划；不构建、不安装、不启动服务、不提交代码。

## 设计边界与接口

### 使用范围

- 第一版面向单用户、单采集进程、单 RViz 桌面；多浏览器访问共享同一桌面，不提供独立视角。
- 保留完整 RViz 窗口及相机图像、轨迹、占据图和鼠标键盘操作。
- 浏览器断开不影响采集；重新连接恢复当前桌面。
- RViz 仍由 collect_group.sh 启动并继承该组 ROS_MASTER_URI；不另建远程 ROS 网络。
- 桌面可显示空背景等待下一组；串流服务不得放进被 reset_session_to_idle 清理的 tmux 窗口。
- 不自研网页三维可视化，不改 RViz 插件，不将有损视频写入采集数据。

### 拟新增参数

| 参数 | 默认值 | 约定 |
|---|---|---|
| VISUALIZATION_MODE | local | local / webrtc / off；local 保留当前显示行为，off 跳过 RViz |
| REMOTE_DISPLAY | :99 | 专用 X11 display；与已有 display 冲突时明确失败 |
| REMOTE_WIDTH / REMOTE_HEIGHT | 1280 / 720 | 第一版固定分辨率；均为正整数 |
| REMOTE_FPS | 30 | 串流目标帧率，不改变数据采集发布频率 |
| REMOTE_ENCODER | auto | auto / nvenc / software；auto 先探测再回退 |
| REMOTE_HTTPS_PORT | 8443 | 浏览器页面和信令服务端口 |
| REMOTE_ICE_PORT_MIN / REMOTE_ICE_PORT_MAX | 50000 / 50100 | 媒体端口范围；范围约束需在兼容性关卡验证 |
| REMOTE_ENV_FILE | 项目根目录/.envs/webrtc.env | 服务器地址、认证、TLS 和可选 TURN 配置 |

上述名称是项目接口，由适配脚本转换为已锁定串流版本的参数，不能直接假定是 Selkies 原生环境变量。端口需要同时检查占用及取值范围。部署文档明确公网地址、NAT 映射和防火墙规则；仅开放 8443 不保证媒体可达。

### 生命周期接口

- `scripts/run_remote.sh start|stop|status|check`：宿主机入口，source config.sh 后通过 docker exec 调用容器内服务脚本。
- `scripts/utils/remote_desktop.sh start|stop|status|check`：容器内控制入口，统一管理专用 X server、窗口管理器、串流服务。start 幂等，stop 只停止本服务进程；check 不启动采集、不重建容器。
- `start` 成功以实际 X11 / GLX 可用和串流服务就绪为准；输出浏览器地址、编码后端、显示号及日志位置，不输出凭据。
- `status` 返回 0 表示全套服务健康，非 0 表示停止或不健康，并区分原因。
- PID、状态和日志写入容器内用户可写的 `/tmp/zero-foundry-remote-<uid>/`，目录权限 0700；不放在 collect_scene.sh 会清空的项目 temp/ 下。
- `run_collect.sh` 在 webrtc 模式启动采集前保证服务就绪；采集结束不关闭串流，用户通过 stop 显式关闭。
- 不让 run_remote.sh 为检查状态而调用会删除旧容器的 container_create.sh；容器不存在时 start 明确要求先通过采集入口创建，status/check 返回原因。

## Review Focus

1. Ubuntu 20.04 的图形与串流依赖兼容性：必须实测 RViz 和浏览器视频，不以安装成功代替验证。
2. 有 CUDA 但无 NVENC / 图形能力受限：正确探测、可用时软件编码回退，不能默默进入不可用状态。
3. 每组清理、场景切换与浏览器重连：采集继续，桌面常驻，新 RViz 连接实际 ROS Master。
4. 无 TTY、无 DISPLAY、xhost 失败：远程模式可启动，本地模式错误可解释，不破坏已有入口。
5. HTTPS 正常但 ICE 不通、端口占用、缺少认证：给出明确诊断，远程控制入口不能无认证暴露。

## Task 1：完成兼容性验证并锁定实现组合

**Files:** Create `docs/remote-desktop-compatibility.md`。

**Interfaces:** 输入为目标服务器 GPU / 驱动 / 网络条件与现有基础镜像；输出为经过验证的 X11 渲染路径、串流版本及依赖锁定表，供 Task 2 使用。

- [ ] 在目标服务器的临时验证容器中记录 GPU 型号、驱动、架构和镜像版本；分别验证 CUDA、GLX/OpenGL、编码能力。
- [ ] 优先验证 headless NVIDIA Xorg；若需 Xvfb + VirtualGL，验证 RViz 的实际渲染器、捕获正确性和 CPU/GPU 开销，不把普通 Xvfb 视为自动 GPU 加速。
- [ ] 验证一个明确 tag/commit 的 Selkies WebRTC 发行版本及其浏览器客户端，在 focal 中完成画面捕获、鼠标键盘回传、认证和 TLS。
- [ ] 验证软件编码路径及 NVENC 可用时的硬件编码路径；记录各自可用的编码器及插件版本。不能只凭 nvidia-smi 判定编码支持。
- [ ] 验证可配置媒体端口范围、直连及 TURN 配置接口；确认传输实际为 WebRTC，不接受无提示切换到 WebSocket 视频。
- [ ] 在兼容性文档记录版本、安装源、固定校验值、依赖隔离方式、启动参数、实际 OpenGL renderer 和验证结果。

**关卡：** 若无法在保持 focal、双镜像及 Python 隔离的条件下完成上述验证，停止后续集成，提交具体不兼容证据及替代架构供审阅；不能偷偷升级系统、改用 VNC 或引入第三容器。本文不预先承诺最新版 Selkies 可用。

## Task 2：提供可独立运行的远程桌面服务

**Files:** Modify `docker/Dockerfile.base`；Create `scripts/utils/remote_desktop.sh`、`scripts/run_remote.sh`、`.envs/example_webrtc.env`；必要时仅追加 `.gitignore` 的远程凭据规则。

**Interfaces:** 实现前述 start/stop/status/check 协议；依赖 Task 1 锁定组合，后续采集入口只调用该协议。

- [ ] 将已验证的 X11 / 窗口管理器 / 编码依赖及锁定串流包写入基础镜像；使用独立 Python 环境和明确可执行路径，避免影响 ROS 与 gsplat。
- [ ] 创建不含真实凭据的环境模板，包含认证、证书路径、对外地址及 TURN 字段；缺少必需认证或 TLS 配置时 start 明确失败。
- [ ] 实现父服务管理与就绪检查；记录各子进程 PID，检测进程实际身份，避免旧 PID 或全局 pkill 误伤采集。
- [ ] 实现幂等 start、精确 stop 和部分启动失败清理；采集运行期间拒绝 stop，避免关闭 RViz 所依赖的 X server。
- [ ] 实现 check：校验依赖、认证/TLS 文件、display、OpenGL、编码器、端口；日志给出下一步诊断建议。
- [ ] 实现容器入口封装，准确匹配容器名称；容器未启动时不重建容器。

**验证：** 按现有流程在 scripts/ 下执行 `./build_image.sh base --force`，在适合验证的容器内启动服务；浏览器显示桌面、输入有效，重复 start 不新增进程；stop 后采集无关进程存活。模拟缺失证书、端口占用、无 NVENC 和部分服务退出，验证诊断及清理。

## Task 3：接入显示模式并修复 RViz 启动

**Files:** Modify `scripts/config.sh`、`scripts/container_create.sh`、`scripts/utils/rviz.sh`。

**Interfaces:** 实现 VISUALIZATION_MODE 及参数表；向所有容器内任务传递相同显示配置。

- [ ] 在 config.sh 新增参数、枚举和端口/尺寸校验，遵循环境覆盖优先的写法；认证信息从独立 env 文件读取。
- [ ] 在 container_create.sh 中独立校验显示模式，直接调用也能使用默认 local；webrtc 模式不调用宿主机 xhost、不复用宿主机 X socket，DISPLAY 指向专用显示会话。
- [ ] 按 Task 1 结果只添加必要 GPU 设备/驱动能力与证书挂载；为容器内用户设置所需权限，不靠 privileged 解决。
- [ ] local 模式继续使用现有显示路径，提供 xhost 无法连接时的明确错误；off 模式不要求图形服务。此模式只控制 RViz，不关闭 gsplat CUDA 渲染。
- [ ] 将 rviz.sh 工作区修正为 src/planner/GCOPTER，并在工作区或 setup 文件缺失时立即失败，避免 cd 失败后继续执行。
- [ ] 在 webrtc 模式验证显示就绪，随后使用继承的 ROS_MASTER_URI 启动既有 rviz.launch；保持配置文件和 ROS 话题不变。

**验证：** 分别运行 local/webrtc/off 的单组采集，确认显示目的地正确；模拟错误模式、display 冲突及未编译工作区，确保启动前输出明确原因。检查原有构建和预处理入口没有被迫启动桌面服务。

## Task 4：接入采集生命周期与无终端运行

**Files:** Modify `scripts/run_collect.sh`、`scripts/utils/collect_group.sh`。

**Interfaces:** 使用 Task 2 的 start/status；消费 Task 3 的显示模式，不更改数据管理接口。

- [ ] 基于 run_collect.sh 当前用户修改做补丁：容器创建后，webrtc 模式先启动远程桌面并等待就绪，失败则不进入采集。
- [ ] 显式传递显示参数到 docker exec 与 tmux；验证新 tmux server 继承环境，避免从旧会话继承错误 DISPLAY/ROS_MASTER_URI。
- [ ] 仅在有 TTY 时使用 docker exec 的 -t；无 TTY 时保持信号/退出码传递，采集结束清理不覆盖采集返回码。
- [ ] collect_group.sh 在 local/webrtc 模式保持每组启动 RViz，在 off 模式跳过；不把常驻服务加入组级 tmux 清理。
- [ ] 不自动发布交互目标；浏览器仅操作现有 RViz 功能，避免干扰 goal sender 的任务指令。
- [ ] 保持现有容器重建语义：文档说明重新运行 run_collect.sh 会重建容器，浏览器需重连；采集组切换则不重建桌面。

**验证：** 两个任务组连续运行，观察 RViz 更替及 WebRTC 连接保持；人为占用 11311，确认实际 Master 端口改变后 RViz 仍有数据；关闭并重开浏览器，采集继续；通过无 TTY 的 SSH/后台方式启动，确认无 ioctl 错误、输出可追踪、退出码保留。

## Task 5：端到端验收及部署文档

**Files:** Create `docs/remote-rviz-webrtc.md`；按项目现有主 README 语言添加文档链接。

**Interfaces:** 将 Task 1 锁定环境和 Task 2–4 的实际操作写成可复现步骤，不引入新的控制入口。

- [ ] 记录服务器准备、构建、数据路径、显示模式、启动采集、浏览器访问、status/check/stop 及恢复本地显示的步骤。远程 RViz 场景建议显式设置 UNITY_ENABLED=False，不修改全局默认值。
- [ ] 记录 HTTPS/信令与媒体端口的不同作用、NAT 公网地址、TURN 部署前提及实际锁定版本所需协议；不把 SSH 单端口转发描述成完整媒体链路。
- [ ] 在目标网络完成 WebRTC 直连；若交付网络需中继，另验 TURN 路径并记录浏览器选中的 candidate pair。
- [ ] 用单个小场景分别验收 point 和 pattern/orbit，确认 RGB/深度、占据图、机器人和轨迹均显示；鼠标旋转/缩放及面板切换有效。
- [ ] 首轮以 1280×720、30fps 配置运行至少 10 分钟并切换至少两组，记录实际帧率、码率、交互延迟、CPU/GPU/显存及每组采集耗时。以同场景关闭 RViz 与 local 模式作为对照；性能阈值按目标服务器实测后确定，不提前承诺固定延迟。
- [ ] 验证浏览器断线和串流服务故障不改写 finished/failed；故障日志可见，重启串流后可恢复。X server 故障可能导致 RViz 退出，恢复步骤需在当前 ROS Master 环境中重新启动 RViz。
- [ ] 检查 git diff，不纳入用户已有修改、凭据、证书私钥或数据产物；按任务分批提交 emoji 前缀 conventional commits。

**验证方式：** 使用项目现有 Docker 构建/采集脚本及浏览器端实测；不为本次编排改动引入 pytest/CI 框架。所有验收记录区分“已验证”“目标环境尚未验证”。

## 实施交付顺序

1. 先交付兼容性报告，确定是否能在约束内继续。
2. 交付不依赖采集的浏览器远程桌面。
3. 交付三种显示模式及 RViz 路径修复。
4. 交付采集集成和无 TTY 运行。
5. 交付目标服务器上的端到端验证结果和部署说明。

本文仅形成可审阅的修改计划，未选择或验证具体 Selkies 版本，也未执行任何部署步骤。

# Scene2Data 运行架构

主容器采集，robokit 副容器渲染，RViz 可选。单容器是多容器模型在 N=1 时的特例。

## 采集流程

```text
collect.sh                    # collection.mode: scene | dataset
  -> scene_entry.sh           # scene 模式
     -> renderer_service.sh ensure      # 启动/复用副容器
     -> container.sh create             # 主容器，zero-foundry-render
     -> group.sh
        -> client.py create             # 每组一个 session
        -> renderer_bridge.sh           # TCP 连接对应 gsplat/lidar
        -> ROS 话题 -> SUPER/Data Saver -> 归档
        -> client.py close              # 释放端口和进程
     -> rviz_sidecar.sh                 # collection.rviz: true

dataset 模式: collect.sh -> dataset_entry.sh -> scene_entry.sh（逐场景）
```

- dataset 模式只枚举包含 `.ply` 输入的场景；每个场景创建容器前先由 `scene_entry.sh` 执行预处理，采集成功后按 `clean_tmp` 删除该场景的 `output/`。解压后的 `3dgs.ply` 保留在场景根目录；`output/3dgs.ply` 只是采集期间的兼容软链。
- `collection.start_at: auto` 从第一个没有状态记录的场景开始，与场景命名格式无关；`finished` / `failed` / `partial` / `interrupted` 都视为已尝试。
- 渲染服务每组 create/close，session ready 后才开始采集。
- `collection.rviz: true` 启动 host-network RViz；采集容器保持无头。
- 离散任务每轮先由 `run_rotate.sh` 原地旋转；旋转成功后才启动 Goal Sender 和 Data Saver，旋转失败单独记为 `rotation_failed`。
- Goal Sender 有 3 秒起步无位移 / 10 秒进展停滞两级看门狗；目标不可达时组以 `partial` 结束，已成功样本保留。
- 目标失败区域写入场景目录的 `states.json`，下一次目标生成自动排除。
- 采集层通过目标距离上限、连续目标直线净空、两级 watchdog 和 partial/failed 自动重试兜底；续采完成前校验整个场景，避免只补完一个组就标记 `finished`；SUPER 的 SFC/优化器行为不变，根因修复属于后续独立任务。
- `depth.npy` 默认输出 `640×480`；FlowPilot 配置通过 `collection.gsplat_params: gsplat_params_flowpilot.yaml` 使用 `160×96`、90° 水平 FOV 的相机，并通过 `depth_width/depth_height` 保持输出尺寸一致。DataSaver 会在尺寸不一致时同步缩放 `meta.json` 的 `K/P`。
- finalize 在写盘前把序列重采样到固定 `capture_fps`（30Hz）网格：深度取最近真实帧，`p/v` 线性插值，`q` 用 SLERP，`a/j` 在均匀网格上由 `v` 重新差分；源最大间隔超过 `0.5s` 时保留原时间轴并告警。
- 采集端只落最小样本（`depth/trajectory/timestamps/goal/meta/record`）；窗口切分、`state_goal` 与动作拟合由下游训练预处理负责，采集端不导出 WAM 训练包。

## 文件结构

```text
scripts/collect.sh                  公开入口（按 collection.mode 分发）
runtime/utils/scene_entry.sh        单场景编排、service ensure、RViz
runtime/utils/dataset_entry.sh      数据集遍历调度
runtime/session.sh                  容器内会话 start/stop
runtime/dataset.sh                  数据集级场景循环
runtime/scene.sh                    场景级任务组循环
runtime/group.sh                    每组 session、bridge、ROS 控制
runtime/utils/container.sh          主容器与批量场景容器
runtime/utils/renderer_service.sh   渲染副容器生命周期
runtime/utils/renderer_bridge.sh    主容器内 ROS bridge
runtime/utils/run_rotate.sh         离散任务每轮的原地旋转
runtime/utils/run_scene.sh          批量场景容器宿主 worker
runtime/utils/batch_scene_entry.sh  批量场景容器内入口
runtime/utils/rviz_sidecar.sh       host-network RViz
runtime/renderer_service/           服务端、client、协议、渲染命令
```

## 单容器通信

单容器就是多容器模型在 **N=1** 时的特例：1 个采集容器、1 个渲染副容器、1 个 session。

统一模板：collector 本地 ROS + bridge；所有 collector 共用 renderer service。

```text
collector（ROS master :11311）
  ├─ renderer_bridge.sh ── TCP ──> session（gsplat/lidar）
  ├─ ROS 话题 ──> SUPER / Data Saver
  └─ rviz_sidecar.sh（可选，collection.rviz）── ROS ──> collector

collector ── HTTP create/heartbeat/close ──> renderer service
```

- 控制面：`http://zero-foundry-robokit-service:8080`。
- 数据面：session 动态分配 TCP 端口，不发布宿主机端口。
- bridge 发布 `/gsplat_render/...`、`/super/sim/cloud_registered`、`/super/sim/global_pc`。
- session 每组一个；TTL 300 秒，心跳 60 秒；默认最多 2 个并发。
- RViz 是可选旁路，不参与渲染通信；启动失败只警告。

## 多容器通信

与单容器使用同一套控制/数据面，只是采集容器和 session 数量增加。

```text
collector A（ROS master A）
  ├─ renderer_bridge.sh ── TCP ──> session A（gsplat/lidar）
  ├─ ROS 话题 ──> SUPER / Data Saver
  └─ rviz_sidecar.sh（可选，collection.rviz）── ROS ──> collector A

collector B（ROS master B）
  ├─ renderer_bridge.sh ── TCP ──> session B（gsplat/lidar）
  ├─ ROS 话题 ──> SUPER / Data Saver
  └─ rviz_sidecar.sh（可选，collection.rviz）── ROS ──> collector B

collector A / B ── HTTP create/heartbeat/close ──> 共享 renderer service
```

- N 个采集容器共享一个副容器；每个 session 端口独立。
- 每个采集容器有自己的 ROS master；topic 同名但互不干扰。
- batch：`collect.sh --batch`（或直接 `batch.sh --concurrency N`），参数来自 YAML 的 `batch` 段；每个场景一个一次性容器（`zf-<batch_id>-dataset_<dataset>-scene_<scene>`），成功或失败后销毁，不做 attempt 重试；同一 host 只运行一个 scheduler。
- 超过 `max_sessions` 返回 429；当前 session 默认使用 GPU 0。
- batch 继续 headless，不支持 `collection.rviz`。

> 控制面统一走 HTTP 创建 session，数据面各自走独立 TCP 端口，ROS 图在每个采集容器内隔离。

单容器和 batch 的区别只在编排入口与 collector 数量，不在通信架构。

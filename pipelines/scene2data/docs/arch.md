# Scene2Data 运行架构

主容器采集，robokit 副容器渲染，RViz 可选。单容器是多容器模型在 N=1 时的特例。

## 采集流程

```text
run_collect.sh
  -> scene.sh
     -> renderer_service.sh ensure      # 启动/复用副容器
     -> container.sh create             # 主容器，zero-foundry-render
     -> collect_group.sh
        -> client.py create             # 每组一个 session
        -> renderer_bridge.sh           # TCP 连接对应 gsplat/lidar
        -> ROS 话题 -> SUPER/Data Saver -> 归档
        -> client.py close              # 释放端口和进程
     -> rviz_sidecar.sh                 # 仅 --rviz
```

- 渲染服务每组 create/close，session ready 后才开始采集。
- `--rviz` 启动 host-network RViz；采集容器保持无头。

## 文件结构

```text
scripts/run_collect.sh              公开入口
runtime/utils/scene.sh              单场景编排、service ensure、RViz
runtime/utils/container.sh          主容器与 attempt 容器
runtime/utils/renderer_service.sh   渲染副容器生命周期
runtime/collect_group.sh            每组 session、bridge、ROS 控制
runtime/utils/renderer_bridge.sh    主容器内 ROS bridge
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
  └─ rviz_sidecar.sh（可选，--rviz）── ROS ──> collector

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
  └─ rviz_sidecar.sh（可选，--rviz）── ROS ──> collector A

collector B（ROS master B）
  ├─ renderer_bridge.sh ── TCP ──> session B（gsplat/lidar）
  ├─ ROS 话题 ──> SUPER / Data Saver
  └─ rviz_sidecar.sh（可选，--rviz）── ROS ──> collector B

collector A / B ── HTTP create/heartbeat/close ──> 共享 renderer service
```

- N 个采集容器共享一个副容器；每个 session 端口独立。
- 每个采集容器有自己的 ROS master；topic 同名但互不干扰。
- batch：`batch.sh --concurrency N`，每个 attempt 独立容器名和目录；同一 host 只运行一个 scheduler。
- 超过 `max_sessions` 返回 429；当前 session 默认使用 GPU 0。
- batch 继续 headless，不支持 `--rviz`。

> 控制面统一走 HTTP 创建 session，数据面各自走独立 TCP 端口，ROS 图在每个采集容器内隔离。

单容器和 batch 的区别只在编排入口与 collector 数量，不在通信架构。

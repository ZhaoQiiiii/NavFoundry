# Renderer Service

常驻 robokit 渲染服务：一个服务容器为 N 个采集容器提供 gsplat / LiDAR 渲染。
采集容器只运行本地 ROS bridge，各自保留自己的 ROS master。

## 组件

```text
collector A ── TCP ─┐
collector B ── TCP ─┴─ zero-foundry-robokit-service
                       HTTP :8080 + gsplat/lidar 进程
```

- 服务容器：`zero-foundry-robokit-service`
- 私有网络：`zero-foundry-render`
- 控制面：HTTP/JSON，不发布宿主机端口
- 数据面：RoboKit 既有 TCP 协议
- 采集端 bridge：`runtime/utils/renderer_bridge.sh`

## 启动服务

```bash
bash pipelines/scene2data/runtime/utils/renderer_service.sh ensure
bash pipelines/scene2data/runtime/utils/renderer_service.sh status
bash pipelines/scene2data/runtime/utils/renderer_service.sh stop
```

`ensure` 会创建私有网络、启动服务容器，并通过容器内 `/healthz` 做有界重试。
宿主机不需要直接访问 8080；需要检查时使用：

```bash
docker exec zero-foundry-robokit-service /usr/bin/python3 -c \
  "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')"
```

## 会话 API

服务只监听私有 Docker network，下面 URL 只能在采集容器或加入
`zero-foundry-render` 网络的容器中解析；宿主机检查请用上面的 `docker exec`。

```bash
# 创建
curl -s -X POST http://zero-foundry-robokit-service:8080/v1/sessions \
  -H 'Content-Type: application/json' \
  -d '{"scene_dir":"/abs/path/datasets/InteriorGS/0001_839920","lidar":true}'

# 查询 / 心跳 / 关闭
curl -s http://zero-foundry-robokit-service:8080/v1/sessions/<id>
curl -s -X POST http://zero-foundry-robokit-service:8080/v1/sessions/<id>/heartbeat
curl -s -X DELETE http://zero-foundry-robokit-service:8080/v1/sessions/<id>

# 健康检查
curl -s http://zero-foundry-robokit-service:8080/healthz
```

创建响应：

```json
{
  "session_id": "3f6c...",
  "state": "loading",
  "ports": {
    "gsplat": {"pose": 19080, "frame": 19081},
    "lidar": {"pose": 19082, "cloud": 19083}
  },
  "error": ""
}
```

状态：`loading -> ready -> closed`，任一渲染进程提前退出或就绪超时为 `failed`。
`lidar: false` 时只分配 gsplat 端口，不启动 lidar 进程或 lidar bridge。

错误码与 HTTP 状态：

| code | HTTP |
| --- | --- |
| `invalid_request` / `invalid_json` / `invalid_scene_dir` / `scene_outside_datasets` | 400 |
| `scene_not_found` / `missing_asset` / `lidar_config_missing` / `session_not_found` | 404 |
| `capacity_exceeded` | 429 |
| `renderer_start_failed` / `no_commands` / `internal_error` | 500 |

## 采集端 client

```bash
python3 pipelines/scene2data/runtime/renderer_service/client.py create \
  --server http://zero-foundry-robokit-service:8080 \
  --scene-dir /abs/path/scene --lidar

python3 pipelines/scene2data/runtime/renderer_service/client.py wait \
  --server http://zero-foundry-robokit-service:8080 \
  --session <id> --timeout 1200

python3 pipelines/scene2data/runtime/renderer_service/client.py status \
  --server http://zero-foundry-robokit-service:8080 --session <id>

python3 pipelines/scene2data/runtime/renderer_service/client.py heartbeat \
  --server http://zero-foundry-robokit-service:8080 --session <id>

python3 pipelines/scene2data/runtime/renderer_service/client.py close \
  --server http://zero-foundry-robokit-service:8080 --session <id>
```

连接失败、session 丢失或 `failed` 时 client 立即返回 1，不会静默重试到超时。

## 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `ZW_RENDERER_NETWORK` | `zero-foundry-render` | 服务与采集容器共享的 Docker network |
| `ZW_RENDERER_SERVICE_CONTAINER` | `zero-foundry-robokit-service` | 服务容器名 |
| `ZW_RENDERER_SERVICE_PORT` | `8080` | 服务端口（仅容器网络内） |
| `ZW_RENDERER_SERVICE_MAX_SESSIONS` | `2` | 最大并发 session 数 |
| `ZW_RENDERER_SERVICE_URL` | `http://<container>:<port>` | 采集容器访问服务的 URL |
| `ZW_RENDERER_LOG_DIR` | `<collection>/logs/renderer-service` | 服务日志目录 |

## 容量、TTL 与日志

- 默认最多 2 个并发 session；超过返回 429。容量受 GPU 显存限制，按实际场景调整。
- session TTL 默认 300 秒；采集端每 60 秒发送心跳，`GET` 也会刷新 TTL。
- 关闭时先 `SIGTERM` 进程组，10 秒后 `SIGKILL`，端口随进程释放。
- 渲染器日志：`<ZW_RENDERER_LOG_DIR>/<session_id>/gsplat.log` 和 `lidar.log`。
- bridge 退出码：采集容器内 `renderer/status/bridge.exit`；bridge 输出在 tmux
  `Render-Bridge` 窗口。

## RViz

RViz 不属于 renderer service，也不走 `zero-foundry-render` 网络的 X11。service 模式下 `run_collect.sh --rviz` 会由 `runtime/utils/rviz_sidecar.sh` 启动一个 host-network RViz 容器，通过采集容器的 ROS master 连接；采集容器保持 `VISUALIZATION_MODE=off`。RViz sidecar 失败只警告，不中断采集。batch 暂不支持 `--rviz`。

## 单容器与多容器

单容器：

```bash
bash pipelines/scene2data/scripts/run_collect.sh \
  --scene 0001_839920 --yes --no-attach
```

多容器并行使用现有 batch 入口（每个 attempt 已有独立容器名和临时目录）：

```bash
ZW_RENDERER_SERVICE_MAX_SESSIONS=2 \
  bash pipelines/scene2data/runtime/utils/batch.sh \
  --batch-id renderer_service_parallel --concurrency 2
```

验收检查：

- `docker ps` 只有一个 `zero-foundry-robokit-service`；
- 每个采集容器各自有 `Render-Bridge` 窗口；
- 两个 attempt 的 session 端口不同，ROS 话题只在各自 master 中可见；
- 关闭一个 attempt 不影响另一个；
- 输出分别归档，互不覆盖。

# 视频换景项目交接

交付的是整个 `drone-data-pipeline` 仓库源码。接手视频换景功能先看本页，其他数据清洗、轨迹、复核和血缘模块从根目录 README 进入。源码包与私有仓库对应同一版本；不含账号、API Key、模型权重、原始素材和历史生成结果。

## 这条链路做什么

```mermaid
flowchart LR
    A[上传原视频] --> B[提取参考帧 / 手动框选主体]
    A --> C[Qwen3.8 观察原片]
    B --> E[MiniMax H3 Pro5000 生成]
    C --> D[DeepSeek 改写 Prompt]
    X[背景 / 天气 / 动作 / 参数] --> D
    D --> E
    E --> F[Qwen 观察输出]
    F --> G[原片 / Prompt / 结果 / 耗时对照]
```

页面可修改完整 Prompt、采样步数、Seed、尺寸、时长和生成数量；也可跳过 DeepSeek，把手写 Prompt 原样交给 H3。参考帧用于外观参考，动作重新生成，不能保证与原视频逐帧一致。生成完成后仍需看成片确认。

## 在自己机器上启动

需要 Python 3.10+、ffmpeg/ffprobe，以及可用的 MaaS 账号、VLM Key 和经过核验的服务证书。此操作页调用远端模型，本机不部署 H3，不要求本地 GPU。

在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipelines/video2data/requirements.txt
mkdir -p work/background-studio-local
cat > work/background-studio-local/studio.yaml <<'YAML'
extends: /absolute/path/to/pipelines/video2data/configs/base.yaml
tasks:
  background_studio:
    root: /absolute/your/background-studio
    public: /absolute/your/public/background-studio
    service:
      origin: https://YOUR_MAAS_HOST:8143
      login_origin: https://YOUR_MAAS_HOST:8142
      ca_file: /absolute/path/to/verified-server-certificate.pem
    vlm:
      enabled: true
YAML
```

把 `extends` 改成实际 `pipelines/video2data/configs/base.yaml` 的路径，再编辑刚生成的 `work/background-studio-local/studio.yaml`：

- `root`、`public`：改成自己机器上的两个不同绝对目录，存任务和对照页面。
- `service.origin`、`service.login_origin`：填平台确认的 Motion Lab 生成入口和登录入口；现有项目使用 8143 和 8142，`preview_port` 为 3020。这不是 VLM 的 8070 接口。
- `service.ca_file`：填经平台确认的证书文件路径；不要关闭证书校验。
- `vlm`：默认关闭；上面已显式设为 `enabled: true`。启用后才传入现有 Qwen 与 DeepSeek 配置，启动前确认模型和固定实例仍可用。DeepSeek 配置要求返回 1017 身份，服务变更应明确修改配置，不冒充旧模型。
- 自己使用保留 `listen_host: "127.0.0.1"`；同 WiFi 分享改为 `"0.0.0.0"`，并把自己私网 IP 加到 `allowed_hosts`。IP 变了需更新配置。

```bash
PIPELINE_PYTHON="$PWD/.venv/bin/python" bash pipelines/video2data/scripts/generation/run_background_studio.sh \
  --config "$PWD/work/background-studio-local/studio.yaml" --background --open
```

按提示隐藏输入账号、密码和 VLM Key，打开 `http://127.0.0.1:8151/`。同 WiFi 使用 `http://运行机器私网IP:8151/`。凭据只在服务端进程中，不发给网页。电脑关机或休眠会影响服务；重新启动需再次输入凭据。

首次接手用一条普通民用视频：上传 → 框参考主体 → 选择背景天气 → 生成一条 → 对照原片和输出，核对模型回执、实际 Prompt、参数与各阶段耗时。只有这一步实际返回，才算接手机器上的服务联调完成。现有单元测试不能替代它。

## 要改什么，去哪里改

| 要修改的内容 | 文件 |
| --- | --- |
| 页面选项、Prompt 编辑框、结果展示 | `pipelines/video2data/web/frontend/pages/background_studio.html` |
| 上传、接口、任务队列和恢复 | `pipelines/video2data/web/backend/background_studio.py` |
| 默认 Prompt、选项、参数校验、工作流顺序 | `video2data/workflows/generated_video_to_review/background_studio.py` |
| Qwen 观察与 DeepSeek 改写要求 | `video2data/tasks/annotation/vlm_caption/background_studio.py` |
| 原帧提取和参考区域裁剪 | `video2data/tasks/processing/standardize/r2v_reference.py` |
| H3 登录、上传参考图、提交和查询 | `video2data/nav_generation/maas_v2v.py` |
| 模型地址和身份约束 | `pipelines/video2data/configs/base.yaml` 的 `tasks.background_studio.vlm`（可在派生 YAML 覆盖） |
| 启动入口 | `pipelines/video2data/scripts/generation/run_background_studio.sh` |
| 回归测试 | `video2data/tests/test_background_studio.py` |

调用顺序在 workflows，具体处理放 tasks，界面放 review，继续沿用现有结构。更多接口和参数说明见 [BACKGROUND_STUDIO.md](BACKGROUND_STUDIO.md)。H3 的 GPU 分组、LoRA 和 flow shift 属于模型部署端；页面调整 steps 不会自动切换模型权重或变成双路 TP4。

## 结果和维护

`root/uploads/` 保存原视频与参考帧；`root/jobs/<任务ID>/` 保存计划、VLM 原回答、H3 回执和输出检查；`public/runs/` 保存前后对照页。任务计划保留 Prompt、Seed 和文件哈希。历史数据没有装进源码包，旧实验链接也不会自动迁移。

同一工作目录只启动一个服务。中断后从原任务恢复，先核对服务端是否仍在生成，避免重复提交。修改 Python 后先确认队列空闲再重启；不覆盖已完成的计划和结果。停止服务前核对 `root/service_process.json` 中的 PID 与实际进程。

代码改完运行：

```bash
PYTHONPATH=pipelines python -m unittest tests.test_background_studio
git diff --check
```

本次交付包含操作页和参数传递的测试；接收方部署、账号授权、实际模型生成仍需在其环境完成验证。完整历史素材、结果目录或模型服务部署如需迁移，单独按数据清单交接，不能只复制源码后认为已经迁完。

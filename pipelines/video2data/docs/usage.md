# video2data 使用说明

## 环境准备

在仓库根执行：

```bash
bash pipelines/video2data/scripts/setup.sh
```

默认执行完整初始化，可重复运行：

- 检查 `ffmpeg`/`ffprobe`、`libx264`、`nvidia-smi` 与可用 GPU；缺失时直接报错，不自动用 `sudo` 安装系统包。
- 创建或修复仓库根 `.venv`，安装 `pipelines/video2data/requirements.txt` 并验证 CPU 导入。
- 在 `pipelines/video2data/.venvs/` 下准备独立 ViPE 环境：固定提交源码 `vipe-src/`、conda 构建工具链 `vipe-toolchain/`、Python 环境 `vipe/`。
- 运行 ViPE 默认 pipeline 预热权重到 `.venvs/vipe/cache/`，生成 `.venvs/vipe/weights_manifest.json`。
- 自检 `configs/base.yaml` 能解析到本地 ViPE 环境与权重 manifest。

需要 NVIDIA GPU、驱动、`conda`、网络和足够磁盘（ViPE 环境与权重数 GB）；首次安装、编译和下载耗时较长。`setup.sh` 不负责安装驱动、FFmpeg 或 CUDA 系统包。

## 配置

`configs/base.yaml` 是默认基础配置，`configs/example.yaml` 通过 `extends: base.yaml` 展示覆盖方式。`scripts/run.sh` 必须显式传入 `--config`，相对路径按仓库根解析。

运行前确认：

- `common.run.work_root`、`output_root`：绝对路径，互不包含，输入不能位于 `work_root` 内；可由 `--work-root` / `--output-root` 覆盖。
- 输入：`register.video` 或 `register.input_dir`，与命令行 `--video` / `--input-dir` 二选一。
- `vipe.executable`、`vipe.python`、`vipe.weights_manifest`：`base.yaml` 默认指向 `pipelines/video2data/.venvs/vipe/`，相对路径按配置文件所在目录解析。
- `vipe.environment`：`TORCH_HOME`/`HF_HOME` 默认指向 `.venvs/vipe/cache/`，`HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` 默认 `"1"`；需要联网下载或更新权重时可按需覆盖为 `"0"`。
- `common.run.gpu_enabled: true`；managed 主链要求 GPU。
- `export.data_format` 只能是 `sequence`；`export_color` 默认 false。

配置规则：map 深合并，list/scalar 整体替换；`extends` 相对声明文件解析；overlay 不允许写 `extends`；`profile` 只能是 `zero-foundry` 且只能在 base 定义；旧字段 `common.qwen`、`common.run.annotation_workers`、`phash_distance`、`tasks` 及旧导出参数会被拒绝。解析后的配置和来源摘要写入 `<work_root>/run_config.resolved.json`、`run_config.sources.json`。

## 运行完整主链

```bash
bash pipelines/video2data/scripts/run.sh \
  --config pipelines/video2data/configs/base.yaml \
  --video /absolute/one_clip.mp4 \
  --work-root /absolute/processing \
  --output-root /absolute/output
```

- `--video` 可重复，传入绝对路径、非软链接的 `.mp4`。
- `--input-dir` 只扫描目录第一层的 `.mp4`，按路径排序。
- 两者互斥；输入按 SHA-256 去重，去重后数量不超过 `batch_limit`（默认 16，最大 64）。
- `--work-root`、`--output-root` 覆盖配置中的对应路径。
- 命令行可重复传 `--config-overlay`；旧 `--runtime-config`、`--derivation-config`、`--export-config`、`--output-profile` 已下线。

运行流程：`prepare_managed_dataset` 执行四阶段 → 生成 snapshot → 导出 `dataset_<id>/` → `finalize_sequence` 验收并绑定回执。产物为 review 数据，不自动进入训练。

## 单步运行

Python 模块入口需在仓库根设置 `PYTHONPATH=pipelines:.`：

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core init --config config.json
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core stages --config config.json --run-id RUN_ID
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core step --config config.json --run-id RUN_ID --stage register
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core result --config config.json --run-id RUN_ID --stage register
```

- `step` 一次只执行指定阶段，不自动继续下一步；缺少上游或下游已存在会报错。
- `stages` / `result` 只读状态和结果，不调用模型。
- 阶段实现位于 `core/stages/`；`vipe` 的友好别名是 `trajectory`。
- 相同输入、配置、代码重跑时复用有效结果；修改输入、参数、模型或代码后需新建 Run。
- `core/profiles` 也支持单步：`python -m video2data.core.profiles step --profile <profile.yaml> --run-id RUN_ID --stage quality`。
- 单步 `vipe` 后可用 `python -m video2data.core.export.managed_dataset export` 导出，或直接用 `scripts/run.sh` 完成运行与导出。

## 导出与验收

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core.export.managed_dataset \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --run-config pipelines/video2data/configs/base.yaml

PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core.export.managed_dataset \
  verify --dataset-dir /absolute/output/dataset_<id>
```

- `export` 只读取已有 Run 的 `results.json`、`state.json`、`reports/sequence_verification.json` 和预测产物，不调用模型、不重新推理；重复导出相同身份会复用已有包。
- `verify` 回读包级哈希、清单、报告、sequence 记录和离线血缘。
- 退出码：`0` 完整且有有效 sequence；`1` 无有效 sequence 或处理未完整；`2` 输入/合同/校验错误。
- 旧根 schema 或未知根 schema 返回 `passed=false`、退出码 2、原因 `unknown_manifest_schema`。

## 其他入口

| 入口 | 用途 |
| --- | --- |
| `python -m video2data.core.stages.register.sources.sample_sets` | 准备不同来源样本 |
| `python -m video2data.core.stages.register.report_import` | 接入已有生成视频报告 |
| `python -m video2data.core.stages.register.prepare_video` | 准备单视频输入配置 |
| `python -m video2data.core.export.timing` | 导出 Run 计时 |
| `python -m video2data.core.verify.manual_stage_smoke` | 手动 CPU 冒烟（register/quality/analysis） |
| `python -m video2data.core.verify.video_motion_benchmark` | 相机运动基准/resource preflight |

以上 Python 入口均需 `PYTHONPATH=pipelines:. .venv/bin/python`。

## 复核与计时

- 正式数据包用浏览器直接打开 `dataset_<id>/index.html`，不需要服务或网络；复核意见保存在浏览器 `localStorage`，可导入/导出 JSON，不写回包。
- 计时记录在 `runs/<run_id>/timing/spans.jsonl`，导出：

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m video2data.core.export.timing \
  --root <数据根> --run-id <运行ID> --output <新的目录>
```

输出 `benchmark.json`、`substeps.csv`；没有 span 时 `available=false` 并给出原因，不伪造 0 耗时。`seconds` 包含子步骤，`self_seconds` 扣除直接子步骤，不能重复相加。

## 验证

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

- 页面验收需要 Playwright 和 Chrome；不满足时记录跳过。
- CLI 检查：`scripts/setup.sh --help`、`scripts/run.sh --help`、`python -m video2data.core --help`、`python -m video2data.core.profiles operators`、`python -m video2data.core.export.managed_dataset --help`。
- 没有 GPU、ViPE 权重或 Marquez 时，只能验证 CPU 合同和文件流；不能把 fixture 结果当作真实全链路通过。

# Video2Data

视频接入、质检、分析范围、ViPE 轨迹估计和 sequence 导出的主链。

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
                              verify（终态独立验收）
```

`export` 是终态操作，不是阶段。managed 主链固定执行 4 个核心阶段：`register`、`quality`、`analysis`、`vipe`。

## 目录

```text
pipelines/video2data/
  core/                  主链代码、合同与运行基础设施
    __main__.py          视频线 CLI
    orch/                编排与运行状态
      workflow.py        运行、恢复、checkpoint、血缘
      run_video_dataset.py  端到端 managed 主链 CLI
      manual.py          单步入口
      run_state.py       只读 Run rows/state
      dataset_bundle.py  managed preflight 与端到端调度
    stages/              registry（含四阶段标签）+ register / quality / analysis / vipe
                         register/prepare_video.py 准备单视频输入配置
    export/              snapshot、lineage 快照、sequence 写入、报告、managed_dataset 与 timing CLI、单文件 review_page
    verify/              video/sequence_bundle 验收、manual_stage_smoke、video_motion_benchmark
    profiles/            统一入口、配置校验与计划、setup_env.py 环境初始化
    shared/              共用机制与合同
      base/io/storage/lineage/contracts/utils/
      sequence_data/     公共 sample / sequence 只读合同与读取器
      schemas/           Asset / sequence / run_config / lineage 合同
      runtime/           GPU 运行时辅助
  configs/               运行配置模板
  scripts/               宿主入口
    setup.sh             初始化完整运行环境（CPU .venv、ViPE 与权重）
    run.sh               启动 managed 主链
  docs/                  操作说明、方法与教程
  tests/                 按领域分组的测试
    core/orch/           主链编排与 managed 流程
    core/stages/         阶段实现
    core/export/         导出、sequence 与单文件复核页
    core/profiles/       配置驱动入口
    core/verify/         验收与运动基准
    shared/              共用机制与合同
    scripts/             宿主脚本入口
    browser/             浏览器验收脚本
    fixtures/            测试夹具
```

## 入口

```bash
# 仅视频主链
PYTHONPATH=pipelines:. python -m video2data.core init --config <runtime-config.json>
PYTHONPATH=pipelines:. python -m video2data.core step --config <runtime-config.json> --run-id <UUID> --stage register

# 统一入口（配置校验、计划、冻结与视频 branch）
PYTHONPATH=pipelines:. python -m video2data.core.profiles operators
PYTHONPATH=pipelines:. python -m video2data.core.profiles run --config <run.yaml> --workflow video_to_review
```

`python -m video2data.core` 是主链运行入口；`python -m video2data.core.profiles` 是配置驱动的统一入口。`profiles` 当前只注册 `video_to_review` 一个 family。

## 配置与合同

- 默认配置：`configs/base.yaml`；派生配置用 `extends: base.yaml`。
- 运行配置 schema：`core/shared/schemas/run_config.schema.json`。
- sequence 合同：`core/shared/contracts/sequence_bundle.py` 与 `core/shared/schemas/sequence_*.schema.json`。
- 导出包血缘：`lineage.json` 与内嵌 `index.html` 的离线执行血缘/关系图，由 `core/shared/lineage/package.py` 生成并验收；不依赖在线 Marquez 或当前 Run 页面。
- 相机位姿、证据和源帧映射按 `core/stages/vipe/` 与 `core/export/` 的现有合同保存。
- 运行配置不再接受 `common.qwen`、`common.run.annotation_workers`、`phash_distance` 与 `tasks`；旧配置删字段后再创建新 Run，校验错误为 `removed_config_field: <path>`。旧九阶段执行/发布链和旧页面已退出支持；旧 schema 导出包不再兼容，需要重新导出。

## 审核

当前 Run 不再提供网页中间查看；单步状态和结果使用 `python -m video2data.core init/stages/step/result` 命令行读取。导出包根只有一个自包含 `index.html`：内嵌来源筛选、阶段报告、序列信息、首/中/末帧缩略图、轨迹摘要、离线执行血缘与 Marquez 关系快照、本地复核意见（localStorage + 导出/导入 JSON），双击即可离线使用，不需要本地服务；同目录 `lineage.json` 是血缘与关系图的机器可读副本。

## 测试

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

完整运行环境可用 `bash pipelines/video2data/scripts/setup.sh` 初始化：创建/修复仓库根 `.venv`，在 `pipelines/video2data/.venvs/` 下构建独立 ViPE CUDA 环境并预热权重，随后自检 `configs/base.yaml` 的默认 ViPE 路径。

## 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型调用、GPU 环境和血缘服务不可用时，主链明确报错或标记 blocked，不伪造成功。

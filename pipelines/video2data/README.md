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
  core/                  managed 主链
    __main__.py          视频线 CLI
    pipeline/            编排与运行状态
      workflow.py        运行、恢复、checkpoint、血缘
      manual.py          单步入口
      run_state.py       只读 Run rows/state
      dataset_bundle.py  managed preflight 与端到端调度
    stages/              registry（含四阶段标签）+ register / quality / analysis / vipe
    export/              snapshot、lineage 快照、sequence 写入、报告与单文件 review_page
    verify/              video（当前 Run 验收）与 sequence_bundle（包回读验收）
    profiles/            统一入口、配置校验与计划
  shared/                共用机制与合同
    base/io/storage/lineage/contracts/utils/
    configs/             运行配置
    schemas/             Asset / sequence / run_config / lineage 合同
    runtime/             GPU 运行时辅助
  scripts/               启动、复核、验证、报告与部署资产
    entrypoints/         主链运行与单阶段入口脚本
    reports/             计时导出等报告脚本
    validation/          手动冒烟与基准验证脚本
    maintenance/         维护脚本
    deploy/              部署资产
  docs/                  操作说明、方法与教程
  tests/                 按领域分组的测试
    core/pipeline/       主链编排与 managed 流程
    core/stages/         阶段实现
    core/export/         导出、sequence 与单文件复核页
    core/profiles/       配置驱动入口
    shared/              共用机制与合同
    scripts/             脚本入口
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

- 默认配置：`shared/configs/base.yaml`；派生配置用 `extends: base.yaml`。
- 运行配置 schema：`shared/schemas/run_config.schema.json`。
- sequence 合同：`shared/contracts/sequence_bundle.py` 与 `shared/schemas/sequence_*.schema.json`。
- 导出包血缘：`lineage.json` 与内嵌 `index.html` 的离线执行血缘/关系图，由 `shared/lineage/package.py` 生成并验收；不依赖在线 Marquez 或当前 Run 页面。
- 相机位姿、证据和源帧映射按 `core/stages/vipe/` 与 `core/export/` 的现有合同保存。
- 运行配置不再接受 `common.qwen`、`common.run.annotation_workers`、`phash_distance` 与 `tasks`；旧配置删字段后再创建新 Run，校验错误为 `removed_config_field: <path>`。旧九阶段执行/发布链和旧页面已退出支持；旧 schema 导出包不再兼容，需要重新导出。

## 审核

当前 Run 不再提供网页中间查看；单步状态和结果使用 `python -m video2data.core init/stages/step/result` 命令行读取。导出包根只有一个自包含 `index.html`：内嵌来源筛选、阶段报告、序列信息、首/中/末帧缩略图、轨迹摘要、离线执行血缘与 Marquez 关系快照、本地复核意见（localStorage + 导出/导入 JSON），双击即可离线使用，不需要本地服务；同目录 `lineage.json` 是血缘与关系图的机器可读副本。

## 测试

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

CPU 依赖见 `requirements.txt`；ViPE、模型服务和 Marquez 需要按实际运行环境单独准备。

## 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型调用、GPU 环境和血缘服务不可用时，主链明确报错或标记 blocked，不伪造成功。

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
    workflow.py          运行、恢复、checkpoint、血缘
    stages/              register / quality / analysis / vipe / export
    verify/              独立回读验收
    framework/           统一入口、配置校验与计划
    publication.py       发布边界
    manual.py            单步入口
    review.py            包级复核状态
    web/                 页面、展示 API 与复核服务
  shared/                共用机制与算法
    base/ io/ storage/ lineage/ contracts/ inference/ parallel/ utils/
    tasks/               共享算法与阶段地址簿
    configs/             运行配置
    schemas/             manifest / run_config 合同
    runtime/             GPU 运行时辅助
  scripts/               启动、复核、验证、报告与部署资产
  docs/                  操作说明、方法与教程
  tests/                 合同、恢复、证据与页面测试
```

## 入口

```bash
# 仅视频主链
PYTHONPATH=pipelines:. python -m video2data.core init --config <run.yaml>
PYTHONPATH=pipelines:. python -m video2data.core step --config <run.yaml> --run-id <UUID> --stage register

# 统一入口（配置校验、计划、冻结与视频 branch）
PYTHONPATH=pipelines:. python -m video2data.core.framework operators
PYTHONPATH=pipelines:. python -m video2data.core.framework run --config <run.yaml> --workflow video_to_review
```

`python -m video2data.core` 是主链运行入口；`python -m video2data.core.framework` 是配置驱动的统一入口。`framework` 当前只注册 `video_to_review` 一个 family。

## 配置与合同

- 默认配置：`shared/configs/base.yaml`；派生配置用 `extends: base.yaml`。
- 运行配置 schema：`shared/schemas/run_config.schema.json`。
- sequence 合同：`shared/schemas/sequence_*.schema.json`。
- 相机位姿、证据和源帧映射按 `core/stages/vipe/` 与 `core/stages/export/` 的现有合同保存。

## 审核

```bash
# 单批次只读复核页面
bash scripts/review/serve_results.sh --root <work-root> --run-id <UUID> --port 18113

# 已发布 dataset 复核
PYTHONPATH=pipelines:. .venv/bin/python scripts/review/serve_dataset.py --dataset-dir <published-dataset> --port 18140
```

页面只读取已发布结果，不从浏览页面启动计算；人工复核写入单独的 review 记录。

## 测试

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

CPU 依赖见 `requirements.txt`；ViPE、模型服务和 Marquez 需要按实际运行环境单独准备。

## 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型调用、GPU 环境和血缘服务不可用时，主链明确报错或标记 blocked，不伪造成功。

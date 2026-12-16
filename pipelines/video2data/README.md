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
    manual.py            单步入口
    run_state.py         只读 Run rows/state
    dataset_bundle.py    managed preflight 与端到端调度
    stage_labels.py      当前四阶段展示标签
    stages/              registry + register / quality / analysis / vipe
    export/              snapshot、sequence 写入、报告、来源组
    verify/              video（当前 Run 验收）与 sequence_bundle（包回读验收）
    review.py            正式 sequence 包复核状态
    framework/           统一入口、配置校验与计划
    web/                 manual / lineage 页面、正式数据集复核服务
  shared/                共用机制与合同
    base/io/storage/lineage/contracts/utils/
    configs/             运行配置
    schemas/             Asset / sequence / run_config / lineage v2 合同
    runtime/             GPU 运行时辅助
  scripts/               启动、复核、验证、报告与部署资产
  docs/                  操作说明、方法与教程
  tests/                 合同、恢复、证据与页面测试
```

## 入口

```bash
# 仅视频主链
PYTHONPATH=pipelines:. python -m video2data.core init --config <runtime-config.json>
PYTHONPATH=pipelines:. python -m video2data.core step --config <runtime-config.json> --run-id <UUID> --stage register

# 统一入口（配置校验、计划、冻结与视频 branch）
PYTHONPATH=pipelines:. python -m video2data.core.framework operators
PYTHONPATH=pipelines:. python -m video2data.core.framework run --config <run.yaml> --workflow video_to_review
```

`python -m video2data.core` 是主链运行入口；`python -m video2data.core.framework` 是配置驱动的统一入口。`framework` 当前只注册 `video_to_review` 一个 family。

## 配置与合同

- 默认配置：`shared/configs/base.yaml`；派生配置用 `extends: base.yaml`。
- 运行配置 schema：`shared/schemas/run_config.schema.json`。
- sequence 合同：`shared/contracts/sequence_bundle.py` 与 `shared/schemas/sequence_*.schema.json`。
- 相机位姿、证据和源帧映射按 `core/stages/vipe/` 与 `core/export/` 的现有合同保存。
- 运行配置不再接受 `common.qwen`、`common.run.annotation_workers`、`phash_distance` 与 `tasks`；旧配置删字段后再创建新 Run，校验错误为 `removed_config_field: <path>`。旧九阶段执行/发布链和旧页面已退出支持，历史 sequence 包继续可读。

## 审核

```bash
# 当前 Run 只读页面（/manual 四阶段结果，/lineage 当前 Run 血缘）
bash scripts/review/serve_results.sh serve --config <runtime-config.json> --run-id <UUID> --port 18113

# 正式 sequence dataset 复核
PYTHONPATH=pipelines:. .venv/bin/python scripts/review/serve_dataset.py --dataset-dir <dataset-dir> --port 18140
```

当前 Run 页面只读 `/api/stages`、`/api/stage-preview`、`/api/lineage-view`，不启动模型；人工复核只追加到正式 sequence 包中所属来源的 `review/decisions.jsonl`。

## 测试

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

CPU 依赖见 `requirements.txt`；ViPE、模型服务和 Marquez 需要按实际运行环境单独准备。

## 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型调用、GPU 环境和血缘服务不可用时，主链明确报错或标记 blocked，不伪造成功。

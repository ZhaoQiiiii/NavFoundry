# 当前代码框架

## 1. 主链

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
                              verify（终态独立验收）
```

managed 主链固定执行 `register`、`quality`、`analysis`、`vipe` 4 个核心阶段；`export` 是终态操作，不是阶段。`verify` 只回读当前 Run 产物、模型证据与血缘，不重新计算。旧九阶段执行/发布链和旧页面已退出支持；旧 schema 导出包不再兼容，需要重新导出。

## 2. 目录

```text
pipelines/video2data/
├── core/                     managed 主链
│   ├── __main__.py           视频线 CLI
│   ├── pipeline/             编排与运行状态
│   │   ├── workflow.py       四阶段运行、恢复、checkpoint、血缘
│   │   ├── run_state.py      只读 Run rows/state
│   │   ├── dataset_bundle.py managed preflight 与端到端调度
│   │   └── manual.py         单步入口与只读状态/结果
│   ├── profiles/             统一入口、配置校验、计划
│   ├── stages/               registry + register / quality / analysis / vipe
│   ├── export/               snapshot、lineage 快照、sequence 写入、报告与单文件 review_page
│   └── verify/               video（当前 Run 验收）与 sequence_bundle（包回读验收）
├── shared/                   共用机制与合同
│   ├── base/                 通用 Operator 注册表
│   ├── contracts/            TaskContext / TaskResult、Asset 合同、sequence 合同
│   ├── io/                   视频探测与切片
│   ├── storage/              哈希、原子写入、本地存储；objects.py 预留、尚未接入主链
│   ├── lineage/              OpenLineage 事件、outbox、补发与包内离线血缘快照
│   ├── utils/                日志和耗时记录
│   ├── configs/              运行配置与段读取
│   ├── schemas/              asset / sequence / run_config / lineage 合同
│   └── runtime/              GPU 环境与权重校验辅助
├── scripts/                  启动、复核、验证、报告、维护与部署资产
│   ├── entrypoints/          主链运行与单阶段入口脚本
│   ├── reports/              计时导出等报告脚本
│   ├── validation/           手动冒烟与基准验证脚本
│   ├── maintenance/          维护脚本
│   └── deploy/               部署资产
├── docs/                     操作说明、方法与教程
└── tests/                    按领域分组的测试
    ├── core/pipeline/        主链编排与 managed 流程
    ├── core/stages/          阶段实现
    ├── core/export/          导出、sequence 与单文件复核页
    ├── core/profiles/        配置驱动入口
    ├── shared/               共用机制与合同
    ├── scripts/              脚本入口
    ├── browser/              浏览器验收脚本
    └── fixtures/             测试夹具
```

## 3. 入口

| 入口 | 用途 |
| --- | --- |
| `python -m video2data.core` | 视频主链运行、单步、验收、血缘查询 |
| `python -m video2data.core.profiles` | 配置驱动的统一入口、计划与冻结 |
| `scripts/entrypoints/run_stage.sh` | 单阶段薄启动脚本 |
| `scripts/entrypoints/prepare_samples.sh` | 来源准备（register 之前的独立操作） |

`core/profiles/` 提供配置驱动的统一入口：它读取统一 YAML/JSON 配置或 workflow profile，完成配置校验、执行计划与 runtime 冻结，再交给 `video2data.core` 主链执行。当前只注册 `video_to_review` 一个 family。

```bash
# 统一入口
PYTHONPATH=pipelines:. python -m video2data.core.profiles operators
PYTHONPATH=pipelines:. python -m video2data.core.profiles run --config <run.yaml> --workflow video_to_review
```

`core/stages/registry.py` 只保存阶段到实现函数的字符串地址；`core/pipeline/workflow.py` 按注册表执行并记录状态、checkpoint、耗时和血缘。

## 4. 阶段与注册表

`core/stages/registry.py` 是“阶段名 → 实现函数”的地址簿：

- `VIDEO_ORDER = ("register", "quality", "analysis", "vipe")`
- `sequence_export` 终态导出 target 指向 `core/export/sequence_bundle.py`
- `verify` 终态验收 target 指向 `core/verify/video.py:sequence_run_verification`

注册表只保存字符串 target，不复制算法。`core/pipeline/workflow.py` 按注册表执行并记录阶段状态、耗时、checkpoint 和血缘。

## 5. 数据合同

- 当前共享文件合同只校验 Asset manifest：`shared/contracts/manifest.py` + `shared/schemas/asset_manifest.schema.json`。旧 Episode / Segment / Dataset manifest 合同与旧发布包一起退出。
- 运行配置：`shared/configs/base.yaml` + `extends` 派生；schema 在 `shared/schemas/run_config.schema.json`。带 `common.qwen`、`common.run.annotation_workers`、`phash_distance`、`tasks` 的配置在创建 Run 前返回 `removed_config_field: <path>`。
- sequence 导出：`shared/contracts/sequence_bundle.py` 定义身份/校验；`core/export/sequence_data.py` 写 `depth.npy`、`trajectory.npz`、`timestamps.npy`、`meta.json`、`record.json`，可选 `rgb.npy`。
- 导出包根写一个自包含 `index.html`（`core/export/review_page.py`），内嵌数据、缩略图、本地复核 JSON 导入/导出、执行血缘与 Marquez 风格离线关系图；同目录 `lineage.json` 是机器可读冻结副本并由 `verify_sequence_dataset` 校验。不保留复核服务、当前 Run 网页查看器、每来源复核页或 `decisions.jsonl`。`training_eligible=false` 始终保留。

## 6. 扩展规则

- 新增阶段实现：放到 `core/stages/<stage>/stage.py`，在 `core/stages/registry.py` 登记；不要塞进页面或复制整条 workflow。
- 新来源准备：放在 `core/stages/register/sources/` 输出统一输入清单，再交给 `register`。
- 导出包单文件页面只消费冻结数据；不启动模型、不发起网络请求、不开放任意路径读取。

## 7. 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型、GPU 或血缘服务不可用时明确报错或标记 blocked，不伪造成功。

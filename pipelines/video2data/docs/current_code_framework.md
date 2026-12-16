# 当前代码框架

## 1. 主链

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
                              verify（终态独立验收）
```

managed 主链固定执行 `register`、`quality`、`analysis`、`vipe` 4 个核心阶段；`export` 是终态操作，不是阶段。`verify` 只回读当前 Run 产物、模型证据与血缘，不重新计算。旧九阶段执行/发布链和旧页面已退出支持；历史 sequence 包继续可读。

## 2. 目录

```text
pipelines/video2data/
├── core/                     managed 主链
│   ├── workflow.py           四阶段运行、恢复、checkpoint、血缘
│   ├── run_state.py          只读 Run rows/state
│   ├── dataset_bundle.py     managed preflight 与端到端调度
│   ├── manual.py             单步入口
│   ├── review.py             正式 sequence 包复核状态
│   ├── stage_labels.py       当前四阶段标签
│   ├── __main__.py           视频线 CLI
│   ├── framework/            统一入口、配置校验、计划
│   ├── stages/               registry + register / quality / analysis / vipe
│   ├── export/               snapshot、sequence 写入、报告、来源组、复核资源
│   ├── verify/               video（当前 Run 验收）与 sequence_bundle（包回读验收）
│   └── web/                  页面、Run/lineage API 与正式数据集复核服务
│       ├── backend/          HTTP 服务
│       └── frontend/         pages/（manual、lineage、dataset_index、dataset_review）与 assets/
├── shared/                   共用机制与合同
│   ├── base/                 通用 Operator 注册表
│   ├── contracts/            TaskContext / TaskResult、Asset 合同、sequence 合同
│   ├── io/                   视频探测与切片
│   ├── storage/              哈希、原子写入、本地存储；objects.py 预留、尚未接入主链
│   ├── lineage/              OpenLineage 事件、outbox、补发与查询
│   ├── utils/                日志和耗时记录
│   ├── configs/              运行配置与段读取
│   ├── schemas/              asset / sequence / run_config / lineage v2 合同
│   └── runtime/              GPU 环境与权重校验辅助
├── scripts/                  启动、复核、验证、报告、维护与部署资产
├── docs/                     操作说明、方法与教程
└── tests/                    合同、恢复、证据与页面测试
```

## 3. 入口

| 入口 | 用途 |
| --- | --- |
| `python -m video2data.core` | 视频主链运行、单步、验收、当前 Run 复核服务 |
| `python -m video2data.core.framework` | 配置驱动的统一入口、计划与冻结 |
| `scripts/pipeline/run_stage.sh` | 单阶段薄启动脚本 |
| `scripts/pipeline/prepare_samples.sh` | 来源准备（register 之前的独立操作） |
| `scripts/review/serve_results.sh` | 当前 Run 的 `/manual` 与 `/lineage` 只读页面 |
| `scripts/review/serve_dataset.py` | 正式 sequence 数据集复核页面 |

## 4. 阶段与注册表

`core/stages/registry.py` 是“阶段名 → 实现函数”的地址簿：

- `VIDEO_ORDER = ("register", "quality", "analysis", "vipe")`
- `sequence_export` 终态导出 target 指向 `core/export/sequence_bundle.py`
- `verify` 终态验收 target 指向 `core/verify/video.py:sequence_run_verification`

注册表只保存字符串 target，不复制算法。`core/workflow.py` 按注册表执行并记录阶段状态、耗时、checkpoint 和血缘。

## 5. 数据合同

- 当前共享文件合同只校验 Asset manifest：`shared/contracts/manifest.py` + `shared/schemas/asset_manifest.schema.json`。旧 Episode / Segment / Dataset manifest 合同与旧发布包一起退出。
- 运行配置：`shared/configs/base.yaml` + `extends` 派生；schema 在 `shared/schemas/run_config.schema.json`。带 `common.qwen`、`common.run.annotation_workers`、`phash_distance`、`tasks` 的配置在创建 Run 前返回 `removed_config_field: <path>`。
- sequence 导出：`shared/contracts/sequence_bundle.py` 定义身份/校验；`core/export/sequence_data.py` 写 `depth.npy`、`trajectory.npz`、`timestamps.npy`、`meta.json`、`record.json`，可选 `rgb.npy`。
- 人工复核只追加到正式 sequence 包，不覆盖已冻结产物；`training_eligible=false` 始终保留。

## 6. 扩展规则

- 新增阶段实现：放到 `core/stages/<stage>/stage.py`，在 `core/stages/registry.py` 登记；不要塞进页面或复制整条 workflow。
- 新来源准备：放在 `core/stages/register/sources/` 输出统一输入清单，再交给 `register`。
- 页面只消费当前 Run 记录或正式 sequence 包；不启动模型、不在 GET 请求中写文件、不开放任意路径读取。

## 7. 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型、GPU 或血缘服务不可用时明确报错或标记 blocked，不伪造成功。

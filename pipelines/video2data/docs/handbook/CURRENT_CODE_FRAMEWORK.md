# 当前代码框架

## 1. 主链

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
                              verify（终态独立验收）
```

managed 主链固定执行 `register`、`quality`、`analysis`、`vipe` 4 个核心阶段；`export` 是终态操作，不是阶段。`verify` 只回读产物、模型证据和血缘，不重新计算。

## 2. 目录

```text
pipelines/video2data/
├── core/                     managed 主链
│   ├── workflow.py           运行、恢复、checkpoint、血缘
│   ├── dataset_bundle.py     managed 端到端编排与快照
│   ├── stage_labels.py       阶段标签与 legacy 标签
│   ├── manual.py             单步入口
│   ├── review.py             包级复核状态
│   ├── publication.py        发布边界
│   ├── __main__.py           视频线 CLI
│   ├── framework/            统一入口、配置校验、计划
│   ├── stages/               register / quality / analysis / vipe / export
│   └── verify/               独立回读验收
├── shared/                   共用机制与算法
│   ├── base/                 基类、算子注册表
│   ├── contracts/            TaskContext / TaskResult、Manifest 校验
│   ├── io/                   文件和视频读写
│   ├── inference/            共享模型客户端
│   ├── storage/              哈希、原子写入、本地存储接口
│   ├── lineage/              OpenLineage 事件、outbox、补发与查询
│   ├── utils/                日志和耗时记录
│   ├── tasks/                共享算法与阶段地址簿
│   ├── configs/              运行配置与段读取
│   ├── schemas/              manifest / run_config 合同
│   └── runtime/              GPU 运行时辅助
├── web/                      页面、展示 API 与复核服务
│   ├── backend/              HTTP 服务、展示接口和报告导出
│   ├── frontend/             pages/ 与 assets/
│   └── review_server.py      只读发布物复核服务
├── scripts/                  启动、复核、验证、报告、维护与部署资产
├── docs/                     操作说明、方法与教程
└── tests/                    合同、恢复、证据与页面测试
```

## 3. 入口

| 入口 | 用途 |
| --- | --- |
| `python -m video2data.core` | 视频主链运行、单步、复核、验收 |
| `python -m video2data.core.framework` | 配置驱动的统一入口、计划与冻结 |
| `python -m video2data.web.review_server` | 只读发布物复核服务 |
| `scripts/pipeline/run_stage.sh` | 单阶段薄启动脚本 |
| `scripts/review/serve_results.sh` | 单批次复核页面 |

## 4. 阶段与注册表

`shared/tasks/registry.py` 是“阶段名 → 实现函数”的地址簿：

- `VIDEO_ORDER = ("register", "quality", "analysis", "vipe")`
- `export` 通过 `publish` / `sequence_export` 终态算子执行
- `verify` 由 `core/verify/video.py` 回读验收

注册表只保存字符串 target，不复制算法。`core/workflow.py` 按注册表执行并记录阶段状态、耗时、checkpoint 和血缘。

## 5. 数据合同

- 输入行、Asset、Episode、Segment、Dataset 清单：`shared/schemas/`。
- 运行配置：`shared/configs/base.yaml` + `extends` 派生；schema 在 `shared/schemas/run_config.schema.json`。
- sequence 导出：`core/stages/export/sequence_data.py` 写 `depth.npy`、`trajectory.npz`、`timestamps.npy`、`meta.json`、`record.json`。
- 人工复核只追加，不覆盖已冻结产物。

## 6. 扩展规则

- 新增算法：在 `shared/tasks/` 的对应职责目录实现，在 `registry.py` 登记；不要塞进页面或复制整条 workflow。
- 新增阶段：先确定它是否属于 managed 主链；不属于就作为独立脚本，不进入 `VIDEO_ORDER`。
- 新增来源：在 `shared/tasks/acquisition/` 转成统一输入合同，再进入 register。
- 页面只消费已发布结果；不从浏览页面启动计算、模型或任意路径读取。

## 7. 边界

- 产物是 review 结果，不自动等于训练准入。
- 估计轨迹不是真实飞控动作；没有独立参考时不宣称绝对精度。
- 模型、GPU 或血缘服务不可用时明确报错或标记 blocked，不伪造成功。

# video2data 文件结构

## 目录

```text
pipelines/video2data/
├── core/                     主链代码、合同与运行基础设施
│   ├── __main__.py           视频线 CLI
│   ├── orch/                 编排与运行状态
│   │   ├── workflow.py       四阶段运行、恢复、checkpoint、血缘
│   │   ├── run_video_dataset.py  端到端 managed 主链 CLI
│   │   ├── run_state.py      只读 Run rows/state
│   │   ├── dataset_bundle.py managed preflight 与端到端调度
│   │   └── manual.py         单步入口与只读状态/结果
│   ├── profiles/             配置驱动入口、配置读取/校验与环境初始化
│   │   ├── config.py         profile 解析、冻结与视频输入准备
│   │   ├── run_config.py     YAML/JSON 读取、extends/overlay、schema 校验
│   │   ├── sections.py       配置段读取（video 模板、source_kind）
│   │   ├── setup_env.py      主机检查、CPU .venv、ViPE 环境与权重预热
│   │   └── __main__.py       统一入口 CLI
│   ├── stages/               registry + register / quality / analysis / vipe
│   │   ├── registry.py       阶段名 → 实现函数地址表
│   │   └── register/prepare_video.py  准备单视频输入配置
│   ├── export/               snapshot、lineage 快照、sequence 写入、报告、managed_dataset.py、timing.py、review_page.py
│   ├── verify/               video、sequence_bundle、manual_stage_smoke.py、video_motion_benchmark.py
│   └── shared/               共用机制与合同
│       ├── base/             通用 Operator 注册表
│       ├── contracts/        TaskContext / TaskResult、Asset 合同、sequence 合同
│       ├── io/               视频探测与切片
│       ├── storage/          哈希、原子写入、本地存储；objects.py 预留、尚未接入主链
│       ├── sequence_data/    sample / sequence 公共只读合同与读取器
│       ├── lineage/          OpenLineage 事件、outbox、名称映射与离线血缘快照
│       ├── utils/            日志和耗时记录
│       ├── schemas/          asset / sequence / run_config / lineage 合同
│       └── runtime/          GPU 环境与权重校验辅助
├── configs/                  运行配置模板（base.yaml / example.yaml）
├── scripts/                  宿主入口
│   ├── setup.sh              调用 core/profiles/setup_env.py 初始化完整运行环境
│   └── run.sh                启动 managed 主链
├── docs/                     说明文档
│   ├── arch.md               架构、阶段、产物合同与血缘
│   ├── usage.md              配置、运行、导出、验收与计时
│   └── filetree.md           本文件
└── tests/                    按领域分组的测试
    ├── core/orch/            主链编排与 managed 流程
    ├── core/stages/          阶段实现
    ├── core/export/          导出、sequence 与单文件复核页
    ├── core/profiles/        配置驱动入口
    ├── core/verify/          验收与运动基准
    ├── shared/               共用机制与合同
    ├── scripts/              宿主脚本入口
    ├── browser/              浏览器验收脚本
    └── fixtures/             测试夹具
```

仓库根 `.venv/` 与 `pipelines/video2data/.venvs/` 由 `scripts/setup.sh` 创建并已被 git 忽略；`.venvs/` 下包含独立 ViPE 环境 `vipe/`、固定源码 `vipe-src/` 和构建工具链 `vipe-toolchain/`。

## 阅读顺序

1. `core/stages/registry.py`：四阶段和终态操作的地址表。
2. `core/orch/manual.py`：单步如何校验依赖并执行一个阶段。
3. `core/orch/workflow.py`：四阶段如何接线、恢复、缓存和记录血缘。
4. `core/stages/<stage>/stage.py`：各阶段算子实现。
5. `core/export/sequence_bundle.py`、`snapshot.py`、`review_page.py`：导出包如何生成。
6. `core/verify/video.py`、`sequence_bundle.py`：当前 Run 与包回读验收。
7. `core/shared/lineage/package.py`、`core/export/lineage.py`：离线血缘与关系图。

## 术语

| 名称 | 含义 |
| --- | --- |
| `vipe` | 阶段键；使用 ViPE 估计位姿/深度/内参 |
| `analysis` / window | 模型分析范围，包含源帧和时间范围；不是最终 sequence |
| `sequence` | 从连续可用范围导出的数据单元，保留源帧映射、PTS 与坐标域 |
| `succeeded` | 该步骤执行成功，不代表内容正确、人工审核通过或可训练 |
| Manifest | 带 ID、路径、参数、来源关系和哈希的清单，不是视频本体 |
| outbox | 本地待发送事件队列；可重放补发，不承诺消息只投递一次 |

# 框架入口与分层

视频主链固定为 `register → quality → analysis → vipe → export`，`verify` 是终态独立验收。完整目录与合同见 [当前代码框架](current_code_framework.md)。

## 分层

```text
core/        managed 主链：workflow、manual、run_state、dataset_bundle、stages、export、verify、framework、web
shared/      base（通用 Operator 注册表）/ io / storage / lineage / contracts / utils
             configs、schemas、runtime
scripts/     pipeline / review / validation / reports / maintenance / deploy
docs/        操作说明、方法与教程
tests/       合同、恢复、证据与页面测试
```

## 入口

```bash
# 主链
PYTHONPATH=pipelines:. python -m video2data.core init --config <runtime-config.json>

# 统一入口
PYTHONPATH=pipelines:. python -m video2data.core.framework operators
PYTHONPATH=pipelines:. python -m video2data.core.framework run --config <run.yaml> --workflow video_to_review
```

`core/stages/registry.py` 只保存当前四阶段和终态操作到实现函数的字符串地址；`core/workflow.py` 按注册表执行并记录状态、checkpoint、耗时和血缘。

旧九阶段执行/发布链与 Qwen/Caption/切分/发布页面已退出支持；配置中的 `common.qwen`、`common.run.annotation_workers`、`phash_distance` 和 `tasks` 会被拒绝为 `removed_config_field: <path>`。新增阶段先落到 `core/stages/` 对应目录并在注册表登记；当前 Run 页面只读当前 Run 记录，正式 sequence 包通过根单文件 `index.html` 离线复核，均不反向驱动计算。

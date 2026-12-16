# 框架入口与分层

视频主链固定为 `register → quality → analysis → vipe → export`，`verify` 是终态独立验收。完整目录与合同见 [当前代码框架](CURRENT_CODE_FRAMEWORK.md)。

## 分层

```text
core/        managed 主链：workflow、stages、verify、publication、framework
shared/      base / io / storage / lineage / contracts / inference / utils
             tasks（共享算法）、configs、schemas、runtime
web/         页面、展示 API、review_server
scripts/     pipeline / review / validation / reports / feedback / maintenance / deploy
docs/        操作说明、方法与教程
tests/       合同、恢复、证据与页面测试
```

## 入口

```bash
# 主链
PYTHONPATH=pipelines:. python -m video2data.core --config <run.yaml> init

# 统一入口
PYTHONPATH=pipelines:. python -m video2data.core.framework operators
PYTHONPATH=pipelines:. python -m video2data.core.framework run --config <run.yaml> --workflow video_to_review
```

`shared/tasks/registry.py` 只保存阶段名到实现函数的字符串地址；`core/workflow.py` 按注册表执行并记录状态、checkpoint、耗时和血缘。

新增算法先落到 `shared/tasks/` 对应职责目录并登记；页面只读已发布结果，不反向驱动计算。

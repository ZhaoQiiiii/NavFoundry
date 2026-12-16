# 阶段与子步骤计时

通用计时器在 `shared/utils/timing.py`，阶段实现位于 `core/stages/`，导出脚本为 `scripts/reports/export_timing.py`。当前主链固定为 `register → quality → analysis → vipe`，`export` 是终态操作；旧九阶段链路与 `/timing`、`/overview` 等旧页面已退出支持。

## 怎么看

当前 Run 的计时写入 `runs/<run_id>/timing/spans.jsonl`。`manual_stage_smoke.py`、`/api/stage-preview` 与导出脚本读取同一份记录；页面入口只保留当前 Run 的 `/manual` 与 `/lineage`。

导出：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/reports/export_timing.py   --root <数据根> --run-id <运行ID> --output <新的目录>
```

脚本从 Run 的 `results.json`（或阶段回退）与 `timing/spans.jsonl` 生成 `benchmark.json` 和 `substeps.csv`，不读取旧 `publication.json`、不生成请求明细 CSV。`benchmark.json` 记录 Run 身份、状态、样本数、阶段耗时、attempt 数、未配对 span 数和详细记录。没有 `spans.jsonl`（或没有可记录 span）时，`available=false` 且给出 `reason`，`total_wall_seconds` 为 `null`，不伪造 0 耗时。导出目录必须不存在，避免覆盖历史结果。

每次执行追加 `timing/spans.jsonl`：

- `run`：一次执行 / 恢复尝试；恢复不会覆盖原时间记录。
- `stage`：实际工作流阶段，另列文件冻结、血缘投递、独立验收。
- `sample`：同一阶段内的单条视频。
- `substep`：解码、抽帧、哈希、落盘等。
- `accumulated`：视频逐帧循环里的解码、指标计算、预览图写入，累积后一次记录。

`seconds` 是包含下级的单调时钟时间，`self_seconds` 扣除直接子步骤。父子不能再相加。框架胶水、循环管理和未单独打点工作留在父节点“自身”，不伪造为纯算法时间。完成的 START / END 配对才进入统计；进程异常退出留下的未配对记录单列。`substeps.csv` 的 inclusive / exclusive 两列分别是包含下级 / 自身时间，不能混加。并发算子未来应分别报告资源累计时间和墙钟时间，不能直接套用串行相加口径。

本版会同步写入计时日志，因此上级耗时也包含计时日志落盘开销；这不是零开销的纯算子性能测试。

## 历史说明

2026-10-23 / 2026-10-26 的 Qwen、DeepSeek、标注、切分和发布阶段耗时属于旧九阶段链路的历史记录，保留在历史文档与冻结证据中，不再对应当前代码的 `export_timing.py` 输出，也不作为当前主链验收结果。

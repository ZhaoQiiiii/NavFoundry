# pipelines/scene2data/tools/data_manager — 采集数据管理

> 管理采集产出数据的组织与汇总。由 `pipelines/scene2data/runtime/utils/data_manager.sh` 统一调度
> (`scan|organize|record`)。

## 定位

采集阶段的"数据管家":把散落的采集产出按 `任务组/目标点` 结构化归档,并生成场景级汇总。

## 文件组成 与 调度映射

- `scene_tracker.py` — 承接 `scan`。扫描并统计各场景的任务组数量。
- `data_organizer.py` — 承接 `organize`。把采集数据按 `任务组/<目标点>` 扁平归档，不再创建执行层。
- `records_generator.py` — 承接 `record`。从各样本的 `record.json` 汇总生成场景级 `<scene>/records.json`；场景结束时 `scene.sh` 也会自动刷新，它是可重建的派生视图，不作为发布依据。

## 心智模型

采集跑完后,`data_manager.sh` 按子命令依次调这几个 Python:先 organize 归档 → record 生成场景汇总。scan 用于检查各场景的组数量。

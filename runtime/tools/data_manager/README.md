# runtime/tools/data_manager — 采集数据管理

> 管理采集产出数据的组织、跟踪、索引与校验。由 `scripts/data_manager.sh` 统一调度
> (`scan|move|update|organize|index|check`)。

## 定位

采集阶段的"数据管家":把散落的采集产出按 任务组/执行/目标点 结构化归档,并跟踪进度、生成索引、校验完整性。

## 文件组成 与 调度映射

- `scene_tracker.py` — 场景进度跟踪。承接 `scan` / `move` / `update` 三个子命令(扫描待采集、移动、更新状态)。
- `data_organizer.py` — 承接 `organize`。按数量把采集数据分组,命名为 `任务组-执行-(目标点)`(如 `1-2-4` = 第1组/第2次执行/第4个目标点)。
- `index_generator.py` — 承接 `index`。生成数据集索引。
- `data_checker.py` — 承接 `check`。数据完整性检查(体量最大,校验逻辑较重)。

## 心智模型

采集跑完后,`data_manager.sh` 按子命令依次调这几个 Python:先 organize 归档 → index 建索引 → check 校验。scan/move/update 则在采集过程中跟踪进度。

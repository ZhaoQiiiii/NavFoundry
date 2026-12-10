# pipelines/scene2data/tools/data_manager — 采集数据管理

> 管理采集产出数据的组织与汇总。由 `pipelines/scene2data/runtime/utils/data_manager.sh` 统一调度
> (`scan|organize|record`)。

## 定位

采集阶段的"数据管家":把散落的采集产出按 `任务组/目标点` 结构化归档,并生成场景级汇总。

## 文件组成 与 调度映射

- `scene_tracker.py` — 承接 `scan`。扫描并统计各场景的任务组数量。
- `data_organizer.py` — 承接 `organize`。把采集数据按 `任务组/<目标点>` 扁平归档，不再创建执行层。
- `records_generator.py` — 承接 `record`。从各样本的 `record.json` 汇总生成场景级 `<scene>/records.json`；场景结束时 `scene.sh` 也会自动刷新，它是可重建的派生视图，不作为发布依据。
- `preview_builder.py` — 生成数据集级单文件预览 `index.html`。读取场景/样本 `record.json`、`states.json`，把场景清单与相对数据路径注入 `preview_template.html`；深度、轨迹、`rgb.npy`（可选）和 `3dgs.ply`（可选）由浏览器按需加载。不写任何其他运行时文件。
- `preview_server.py` — 预览页静态服务器；支持 `OPTIONS`/CORS 预检和 `Cache-Control: no-store`，供 `scripts/view.sh` 本地/远端启动。

## 数据预览

```bash
python pipelines/scene2data/tools/data_manager/preview_builder.py \
  --dataset-dir /inno/datasets/ZeroWAM/InteriorGS \
  --source-dir /inno/datasets/InteriorGS \
  --output /inno/datasets/ZeroWAM/InteriorGS/index.html
```

`--source-dir` 用于解析场景根目录的 `3dgs.ply`（找不到时回退 `output/3dgs.ply`）。生成的 HTML 必须通过静态 HTTP 服务打开，不能用 `file://`；推荐用 `scripts/view.sh` 启动本地/远端服务。页面在任务组选择栏下方分成左右两栏：左侧 3DGS 点云与轨迹，右侧彩色图序列（上）和深度图序列（下），两栏等高；默认加载首个场景的 3DGS 点云，选择样本后深度序列自动播放；彩色面板在没有 `rgb.npy` 时显示黑色 `未采集彩色图`，3DGS 点云层失败不阻塞主流程。

## 心智模型

采集跑完后,`data_manager.sh` 按子命令依次调这几个 Python:先 organize 归档 → record 生成场景汇总。scan 用于检查各场景的组数量。`preview_builder.py` 是独立的离线工具，不参与采集调度。

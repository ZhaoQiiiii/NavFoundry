# pipelines/scene2data/tools/data_manager — 采集数据管理

> 管理采集产出数据的组织与汇总。由 `pipelines/scene2data/runtime/utils/data_manager.sh` 统一调度
> (`scan|organize|record`)。

## 定位

采集阶段的"数据管家":把散落的采集产出归档为正式 flat 序列或 batch grouped 目录,并生成场景级汇总。

## 文件组成 与 调度映射

- `scene_tracker.py` — 承接 `scan`。按 `record.json` 的唯一 `group_id` 统计各场景任务组数，不数目录。
- `data_organizer.py` — 承接 `organize`。`--layout flat`（正式场景）按 record 身份复制成 `g<组>_t<目标>`；`--layout grouped`（batch）保留 `任务组/<目标点>`。flat 先写同级 `.staging-*`，校验发布合同与身份后 rename，已有目标不覆盖。
- `records_generator.py` — 承接 `record`。生成 `zero-foundry/scene-records-v2`：每个 sample 带 `sequence_id`/`path`，同时汇总 flat 与 legacy grouped；场景结束时 `scene.sh` 也会自动刷新，它是可重建的派生视图，不作为发布依据。
- `migrate_scene_layout.py` — 默认 dry-run 的复制迁移；`--apply` 还需 `--output-root/--expected-groups/--targets-per-group`。复制后逐文件核对 SHA-256、补齐 record 身份、重建 records/preview，源目录不删除、不改写。
- `preview_builder.py` — 生成数据集级单文件预览 `index.html`。读取场景/样本 `record.json`、`states.json`，把场景清单与相对数据路径注入 `preview_template.html`；深度、轨迹、`rgb.npy`（可选）和 `3dgs.ply`（可选）由浏览器按需加载。不写任何其他运行时文件。
- `preview_server.py` — 预览页静态服务器；支持 `OPTIONS`/CORS 预检和 `Cache-Control: no-store`，供 `scripts/view.sh` 本地/远端启动。

## 数据预览

```bash
# 按实际 data_output_dir 替换
DATA_OUTPUT_ROOT=/inno/datasets/collected
python pipelines/scene2data/tools/data_manager/preview_builder.py \
  --dataset-dir "$DATA_OUTPUT_ROOT/InteriorGS" \
  --source-dir /inno/datasets/InteriorGS \
  --output "$DATA_OUTPUT_ROOT/InteriorGS/index.html"
```

`--source-dir` 用于解析场景根目录的 `3dgs.ply`（找不到时回退 `output/3dgs.ply`）。生成的 HTML 必须通过静态 HTTP 服务打开，不能用 `file://`；推荐用 `scripts/view.sh` 启动本地/远端服务。页面在任务组选择栏下方分成左右两栏：左侧 3DGS 点云与轨迹，右侧彩色图序列（上）和深度图序列（下），两栏等高；默认加载首个场景的 3DGS 点云，选择样本后深度序列自动播放；彩色面板在没有 `rgb.npy` 时显示黑色 `未采集彩色图`，3DGS 点云层失败不阻塞主流程。

## 心智模型

采集跑完后,`data_manager.sh` 按子命令依次调这几个 Python:先 organize 归档（正式场景 flat、batch grouped）→ record 生成场景汇总。scan 用于按记录检查各场景的组数量。`preview_builder.py` 和 `migrate_scene_layout.py` 是独立离线工具，不参与采集调度。

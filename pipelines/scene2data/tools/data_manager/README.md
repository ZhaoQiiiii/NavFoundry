# pipelines/scene2data/tools/data_manager — 采集数据管理

> 管理采集产出数据的组织与汇总。由 `pipelines/scene2data/runtime/utils/data_manager.sh` 统一调度
> (`scan|organize|record`)。

## 定位

采集阶段的"数据管家":把散落的采集产出归档为正式 flat 序列或 batch grouped 目录,并生成场景级汇总。

## 文件组成 与 调度映射

- `scene_tracker.py` — 承接 `scan`。按 `record.json` 的唯一 `group_id` 统计各场景任务组数，不数目录。
- `data_organizer.py` — 承接 `organize`。`--layout flat`（正式场景）按 record 身份复制成 `g<组>_t<目标>`；`--layout grouped`（batch）保留 `任务组/<目标点>`。flat 先写同级 `.staging-*`，校验发布合同与身份后 rename，已有目标不覆盖。
- `records_generator.py` — 承接 `record`。生成 `zero-foundry/scene-records`：每个 sample 带 `sequence_id`/`path`；场景结束时 `scene.sh` 也会自动刷新，它是可重建的派生视图，不作为发布依据。
- `preview_builder.py` — 生成数据集级共享 Manifest（`sequence`，producer `scene2data`）并渲染单文件 `review.html`：与 Video2Data 共用 `shared/sequence_export/review_page_template.html` 页面模板和布局，按 Scene2Data 配置填充页面文案；页面包含来源/样本列表、RGB/深度画布、2D 轨迹、右侧 3DGS 场景窗口和人工 keep/reject 复核面板（localStorage 保存）。单场景导出时在数据集目录创建 `preview_3dgs/<scene>.ply` 相对软链指向 `--source-dir` 场景的 `3dgs.ply`，不复制大文件。`write_preview` CLI 仍只写 HTML，不写 `dataset.json`。
- `preview_loader.js` — Scene2Data 浏览器端媒体加载器：按 `fetch_base` 读取 `record.json`/`depth.npy`/`timestamps.npy`/可选 `rgb.npy`，解析 NPY 并在画布上渲染 RGB/深度帧。
- `preview_3dgs.js` — Scene2Data 浏览器端真实 Gaussian Splatting 渲染器（仅注入 Scene2Data 页面）：基于 `vendor/gaussian-splats-3d.bundle.min.js` 提供的 `GaussianSplats3D` + Three.js WebGL2 渲染完整 3DGS PLY（位置/旋转/缩放/opacity/SH），支持拖拽旋转、滚轮缩放和重置视角；初始/重置视角优先使用共享轨迹 payload 的 `view` 提示沿轨迹朝向；软链缺失、目标文件不存在时窗口显示 `未找到 3DGS 文件`，其他加载失败显示失败原因，不影响其他预览。渲染器完全离线内置，不依赖 CDN 或 SharedArrayBuffer。
- `export_dataset.py` — 原地导出数据集级 `dataset.json` + `review.html`：通过 `shared.sequence_export` 校验所有被索引 sequence 并原子替换；`collect.sh` 在采集结束时自动调用，失败只向 stderr 警告且不改变采集退出码。
- `export_batch.py` — 读取批次 `manifests/batch-v1.json`、已提交组 Manifest 与 `artifacts/<scene_key>/<group_id>/...`，在批次目录生成同样的 `dataset.json` + `review.html`；同时按 `batch_plan.json` 的场景目录在 `preview_3dgs/` 下创建场景 `3dgs.ply` 的相对软链并写入 `source["3dgs"]`，不复制大文件。调度器在批次冻结/关闭时尽力调用，失败只记录 `[scheduler] export failed`，不影响批次结果。批次预览用 `source.base_path` 拼接样本 URL。
- `review.py` — 本地复核服务器：复用 Video2Data 的 review 流程，启动 `review.html` 并注入决策桥接；通过 `POST /api/process` 应用 keep/reject 决策，删除被 reject 的 sequence 目录并原子更新 `dataset.json` 与 `review.html`。
- `preview_server.py` — 预览页静态服务器；支持 `OPTIONS`/CORS 预检和 `Cache-Control: no-store`，用于独立静态预览。

## 数据预览

```bash
# 按实际 data_output_dir 替换
DATA_OUTPUT_ROOT=/inno/datasets/collected
python pipelines/scene2data/tools/data_manager/preview_builder.py \
  --dataset-dir "$DATA_OUTPUT_ROOT/InteriorGS" \
  --source-dir /inno/datasets/InteriorGS \
  --output "$DATA_OUTPUT_ROOT/InteriorGS/review.html"
```

`--source-dir` 用于在 `dataset.json` 中记录场景 `3dgs` 相对路径，并在预览页右侧 3DGS 窗口加载对应 `3dgs.ply`（Video2Data 的同一位置显示原始视频）。生成的 HTML 必须通过 HTTP 服务打开，不能用 `file://`；推荐用 `scripts/review.sh --dataset <dataset>` 启动本地复核服务并应用复核决策。预览页与 Video2Data 复核页共用同一套模板与布局：左侧来源/场景列表，中间 2D 轨迹与 RGB/深度序列，右侧列为 3DGS 场景窗口及人工 keep/reject 复核面板；彩色面板在没有 `rgb.npy` 时显示 `未采集彩色图`。

同一数据集可原地生成共享索引与预览（校验通过后原子写入，失败不会留下半成品）：

```bash
python pipelines/scene2data/tools/data_manager/export_dataset.py \
  --dataset-dir "$DATA_OUTPUT_ROOT/InteriorGS" \
  --source-dir /inno/datasets/InteriorGS
```

`collect.sh` 在场景/数据集采集结束后会自动执行同样的刷新，无需手动运行。

## 心智模型

采集跑完后,`data_manager.sh` 按子命令依次调这几个 Python:先 organize 归档（正式场景 flat、batch grouped）→ record 生成场景汇总。scan 用于按记录检查各场景的组数量。`preview_builder.py` 仍是 HTML-only 独立离线工具；`export_dataset.py` 由 `collect.sh` 在采集结束时自动刷新，`export_batch.py` 由批次调度器在冻结/关闭时自动调用。

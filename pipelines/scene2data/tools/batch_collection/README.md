# batch_collection

单机 Docker 并发采集的宿主机调度器与计划/清单工具。设计见
`docs/superpowers/plans/2026-12-01-single-host-docker-collection-design.md`。

## 入口

```bash
bash pipelines/scene2data/scripts/collect.sh --batch --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/runtime/utils/batch.sh --batch-id batch_demo --concurrency 2
bash pipelines/scene2data/runtime/utils/batch.sh --batch-id batch_demo          # 同名批次：恢复未完成场景
bash pipelines/scene2data/runtime/utils/batch.sh --batch-id batch_demo --close-partial   # 显式部分关闭
```

`batch.sh` 读取 `pipelines/scene2data/configs/` 的 YAML，把批次交给
`scheduler.py run`。每个场景对应一个一次性 `container.image` 容器
（默认 `zero-foundry:scene2data`，见 `configs/base.yaml`；
`pipelines/scene2data/runtime/utils/container.sh create-scene`），容器内运行
`pipelines/scene2data/runtime/utils/batch_scene_entry.sh`。容器名固定为
`zf-<batch_id>-dataset_<dataset>-scene_<scene>`，场景成功或失败后容器销毁，
不做 attempt 重试。创建容器前，`run_scene.sh` 会在宿主机复用单场景的
`runtime/utils/preprocess.sh` 自动补齐缺失的场景产物（`3dgs.ply`、
`output/mesh_surface.pcd`、`output/3dgs.collision.glb`），同一场景通过
`$SCENE_DIR/.preprocess.lock` 的 `flock` 串行，避免并发重复预处理；预处理失败则
不创建场景容器。

## 目录

```text
data/collection_batches/<batch_id>/
  batch_plan.json                  批次配置、场景清单、配置摘要
  state/state.json                 场景/已提交组状态（原子写）
  state/scheduler.lock             单调度器互斥锁
  plans/<scene_key>/               冻结计划（all_tasks.txt、prompts.txt、plan.json）
  scenes/<scene_key>/              场景工作目录（plan_candidate、plan_frozen、groups、group_results、日志）
  artifacts/<scene_key>/<group_id>/        校验后提交的组产物
  groups/<scene_key>/<group_id>.json       组 Manifest
  manifests/batch-v1.json          批次 Manifest（全部场景终态或显式关闭后冻结）
  preview_3dgs/<safe_scene_key>.ply        批次预览用的场景 3DGS 相对软链（export_batch 创建）
```

`scene_key` = `<dataset>.<scene>.<target_type>.<config_hash>`，目录名中的非法字符替换为 `-`。

批次预览导出（`tools/data_manager/export_batch.py`）读取 `batch_plan.json` 的 `scenes[].scene_dir`，在 `preview_3dgs/` 下创建指向场景 `3dgs.ply`（优先场景根，其次 `output/3dgs.ply`）的相对软链，并把链接路径写入 `dataset.json` 与 `review.html` 的 `source["3dgs"]`；场景缺少 `3dgs.ply` 时 `source["3dgs"]` 保持 `null`。以批次目录为静态 HTTP 根即可加载批次预览页中的 3DGS 画面。

## 计划与组提交

1. 场景启动：容器生成候选计划（`plan_candidate/`），写 `plan_ready`。
2. 调度器校验后用 `scheduler.py freeze-plan` 冻结到 `plans/<scene_key>/` 与场景的
   `plan_frozen/`，再写 `go` 放行采集。新计划记录正式输入
   `output/3dgs.ply`（场景根 `3dgs.ply` 的采集期兼容软链）、`output/mesh_surface.pcd`、
   `output/3dgs.collision.glb` 的大小与 SHA-256；GLB 是目标点生成的必需输入。
   旧冻结计划保持原 schema 校验，不自动迁移。
3. 容器按冻结计划逐组采集，写 `group_results/group_<id>.json`。
4. 调度器校验 `record.json(status=ok)` 与样本 summary（`depth.npy`/`trajectory.npz`/`timestamps.npy` 行数、`meta.json`、启用的 `rgb.npy`），计算 SHA-256，
   把组产物复制到 `artifacts/` 并原子写组 Manifest。校验失败的组不提交。离散任务每组预期
   样本数等于目标点数（默认 5）；连续任务每组预期 1 个样本。
5. 场景退出后直接进入终态：全部组成功为 `complete`，有提交也有缺失为 `partial`，无提交为 `failed`，计划未生成为 `plan_failed`；不自动重试，重采需使用新的批次 ID。

## 并发

- `--concurrency auto`：首版固定为 1；缺少单实例压测数据前不自动开双路。
- `--concurrency N`：N 个场景容器并行；每完成一个场景立即补位。
- GPU 默认按 `nvidia-smi` 的 UUID 轮转分配；`--gpu UUID|all` 可固定。

## 隔离

每个场景一个一次性容器：bridge 网络、独立 IPC/PID/网络命名空间、按 UUID 分配 GPU、代码与数据集只读、
场景工作目录独立可写、`VISUALIZATION_MODE=off`、HOME 指向场景工作目录。容器带
`zero-foundry.batch_id/scene_key` 标签（role=`collection-scene`），调度器重启时按标签对账清理遗留容器；
同名遗留容器仅在 `batch_id` 与 `scene_key` 都匹配时才会被清理。

## 恢复与关闭

- 未关闭的批次可用同一 `--batch-id` 重跑：只处理未终态（例如中断留下的 `pending`）场景，重新创建场景容器并清空该场景的旧工作目录/计划/已提交产物；`complete/partial/failed/plan_failed/cancelled` 终态场景直接跳过，不重试。
- 批次一旦冻结（写出 `manifests/batch-v1.json`）即最终版本；补齐配额或补采使用**新的批次 ID**，不修改旧清单。
- 显式部分关闭（`--close-partial` / `scheduler.py close --partial`）把未终态场景标为 `cancelled`；已关闭批次不会被降级。

## 退出状态

- 0：批次完成（所有场景 complete，批次 Manifest `complete=true`）。
- 1：批次已冻结但未完成（存在 failed/partial/plan_failed 场景，`complete=false`）。
- 130：用户中断；停止补位并停止本批次的场景容器，未完成场景保持 `pending`，状态已落盘，用同一 `--batch-id` 重跑即可继续。
- 其他非 0：调度器或参数错误；查看 `state/state.json`、`scenes/*/container.log` 与 `runner.log`。

## 兼容性

交互式入口 `collect.sh`（单场景）与容器内 worker `dataset.sh` 保持独立；批量模式仍走
`run_scene.sh`，不调用这两个入口。批量模式只通过 `*` 环境变量
（`TEMP_DIR`、`PLAN_DIR`、`PLAN_ONLY`、`OUTPUT_ROOT`、`GROUP_RESULT_DIR`、
`GROUP_IDS`）启用。

样本是 `depth.npy` / `trajectory.npz` / `timestamps.npy` / `meta.json` / `record.json`
（可选 `rgb.npy`）的最小包；`run_data_saver.sh` 先校验样本摘要，再最后原子写 `record.json(status=ok)`。
编码失败、帧数不一致、缺 goal/meta 或发布校验失败时非 0 退出；交互式离散任务遇到保存失败会按组超时处理
（丢弃半成品），不再静默归档。

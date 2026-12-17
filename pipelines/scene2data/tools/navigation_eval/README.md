# navigation_eval — 导航地图实验记录与离线评估

> 这是开发/验证工具目录，不是正式采集入口。正式采集始终读取
> `SCENE_DIR/output/mesh_surface.pcd`，不接受任何地图选择参数。
> 2026-12-06 的更正与验证结论见
> `docs/experiments/mesh-navigation-validation.md`。

## 正式采集流程

最终导航地图由 mesh 生成且固定读取，用户不需要选择地图：

```bash
# 首次准备镜像与宿主机依赖（含 trimesh/rtree）
bash pipelines/scene2data/scripts/setup.sh

# 预处理（collect.sh 在产物不齐时也会自动调用）
bash pipelines/scene2data/runtime/utils/preprocess.sh --scene 0001_839920

# 正常采集
bash pipelines/scene2data/scripts/collect.sh
```

`preprocess.sh` 从 `output/3dgs.collision.glb` 生成
`output/mesh_surface.pcd`；不再生成高斯中心 `output/3dgs.pcd` 作为正式导航输入。
已有 `3dgs.pcd` 可直接删除，不参与正式输入检查。
`3dgs.collision.glb` 同时是目标点生成的唯一地图输入；即使 `mesh_surface.pcd` 已存在，
缺失 GLB 也会触发重新体素化。

离线转换可单独执行：

```bash
pipelines/scene2data/.venv/bin/python \
  pipelines/scene2data/tools/splat-transform_tools/mesh_to_pcd.py \
  --mesh SCENE/output/3dgs.collision.glb \
  --out SCENE/output/mesh_surface.pcd \
  --frame splat-transform --spacing 0.03 --seed 0
```

`--frame world` 只用于已经对齐的离线参考几何，不是导航地图选项。

## 实验记录（Task 3）

设置 `NAV_EVAL_DIR` 后，每个采集 cycle 在
`<experiment>/runs/<run_id>/` 下写：

- `run.json` — 记录器元数据、task/offset 摘要、odom/事件计数；
- `odom.csv` — `recv_time,stamp,x,y,z,qx,qy,qz,qw,vx,vy,vz`；
- `events.jsonl` — `/collection/navigation_event` 的结构化事件；
- `collection.json` — collect_scene 写入的 group/cycle/exit_code/status。

普通采集不设置该变量时不启动记录器。单场景实验目录必须位于容器可见的
挂载路径下（`pipelines/scene2data` 或 `DATASETS_DIR`）；批量场景使用
`run_scene.sh --nav-eval`，记录目录为 `/workspace/scene/navigation_eval`。

`pub_goal.py` 在实验开关开启时发布 `goal_published`、`goal_adjusted`、
`reached`、`goal_abandoned`；请求目标（偏移后的发布位置）与 FSM 调整目标分开记录。

实验开关还写 `lifecycle.jsonl`：collect_group 记录 group_start、
map_load_begin/ready/unknown、goal/data_saver 起止、group_timeout、
cleanup 起止；record_run 记录 recorder_ready、first_odom、first_cloud、
recorder_stopping/stopped；collect_scene 记录 archive_done。每条带 wall
time 与系统 monotonic，地图加载只认日志标记（`ROG-Map] Init`、
`cloud listening`、`参数检查`），不把进程存活当作加载完成。

设置 `NAV_BAG=1` 时，collect_group 用 `rostopic list` 发现相关
topic（不猜名称），只录 odom/cloud/goal/traj/pos_cmd/planner 占据等
必要话题到 `nav.bag`，并保存 `ros_topics.txt`、`bag_topics.txt`。
默认关闭以避免 270 trial 产生大量 bag。

## 离线评估（Task 4）

```bash
pipelines/scene2data/.venv/bin/python \
  pipelines/scene2data/tools/navigation_eval/evaluate_runs.py \
  --experiment-dir EXP_DIR \
  --reference-mesh SCENE/output/3dgs.collision.glb \
  --reference-frame splat-transform \
  --robot-radius 0.2 --segment-step 0.02
```

输出 `per_target.csv`、`summary.json`、`report.md` 到实验目录（或
`--output-dir`）。参考 mesh 可选：

- 没有参考 mesh 时，路径、耗时、首次结果仍输出；净空、穿越和
  `safe_completion` 为 `not_evaluated`。
- 提供参考 mesh 时，当前净空是“轨迹到参考表面最近采样点的距离 − 一个完整
  clearance spacing”的保守下界，不是精确点到三角面距离，也不等同物理碰撞；
  开放 mesh 的 `safe_completion` 标 `not_evaluated`；odom 间隔 >0.2 s
  计为数据缺口，不能用插值证明缺口内安全。
- 参考 mesh 由重建得到，不是独立真实场景真值；最终候选与参考可能同源。
- 首次结果按 `(scene, repeat_id, group_id, target_index)` 的最早 cycle 统计；
  不同 repeat 不合并；重试成功不覆盖首次失败。冻结计划存在时，缺失 trial
  按 `missing_data` 计入分母；组归档结果单独统计，不替代 trial 结果。
- `reached_requested` 与 `reached_adjusted` 分开；`reached_any` 是明确标注的
  次要合并指标，不替代原目标成功率。
- 新增 `requested_position_status`：用 odom 判断是否稳定回到原请求坐标
  （0.3 m 内、速度 ≤0.1 m/s、连续保持 ≥0.5 s）；缺口可能藏住保持段时标
  `unknown`，不强行二分。`goal_was_adjusted` 与到达事件分开保留。
- 暂停指标同时给全 trial 中位数（含 0）、停顿任务比例和仅停顿任务的条件
  中位数；缺失 odom 不填 0。
- `path_complete=false` 的 trial 保留路径缺口标记，不进入路径效率配对。
- `unknown` 表示观测不足（如 odom 缺口或没有样本），不是 0、成功或失败；
  `not_evaluated` 表示该指标不适用或没有参考几何。两者都不能被填充成
  observed/not_observed 的确定结论。

## 只读 trial/组级对账

```bash
pipelines/scene2data/.venv/bin/python \
  pipelines/scene2data/tools/navigation_eval/audit_trials.py \
  --experiment-dir EXP_DIR --output-dir AUDIT_DIR
```

输出 `trial_index.csv`、`group_reconciliation.csv`、`input_manifest.json`。
repeat 从 `repeat_id`（兼容旧 `attempt_id`）/group result 恢复，不按时间戳猜；缺失事件保持
`missing_data`，即使 collection 为 complete；组归档 timeout 与 trial 的
`reached_adjusted` 同时保留，并用 `status_conflict` 标出。

## 精确净空/穿面复核

```bash
pipelines/scene2data/.venv/bin/python \
  pipelines/scene2data/tools/navigation_eval/inspect_clearance.py \
  --run-dir RUN_DIR --reference-mesh SCENE/output/3dgs.collision.glb \
  --reference-frame splat-transform --output-dir OUT --robot-radius 0.2
```

输出 `geometry_cases.json`、`trajectory.ply`、`local_geometry.ply`、
`views.png`。与评估器的采样预筛不同，本工具对每条有效 odom 线段做
AABB 宽阶段 + Möller–Trumbore 精确求交，并对加密轨迹点求精确
点到三角面距离；连续路径界为 `[d - h/2, d]`。确认穿越和确认低净空
都保留；开放 mesh 只限制实体内部推断，不取消已确认交点。`>0.2 s`
odom 缺口不当作已知线段。

样本读取采用最小采集格式：`record.json(status=ok)` 判定发布，
`trajectory.npz` 提供位置/姿态（wxyz → xyzw），`timestamps.npy` 提供时间，
`depth.npy` 提供深度证据；不再读取 `state.npy` / `quat.npy` / `saver_result.json`。
本目录的 `events.jsonl` 是导航实验事件，和样本级事件无关，继续保留。

## 开发对比脚本（Task 5，仅实现期间使用）

```bash
bash pipelines/scene2data/runtime/utils/compare_map_sources.sh \
  --scene-dir SCENE_DIR \
  --plan-dir FROZEN_PLAN_DIR \
  --candidate-pcd gaussian.pcd \
  --candidate-pcd faces.pcd \
  --candidate-pcd mesh_surface.pcd \
  --workspace-dir WORKSPACE \
  --output-dir OUTPUT \
  --repeats 3 \
  --reference-mesh SCENE_DIR/output/3dgs.collision.glb \
  --reference-frame splat-transform
```

- 每个候选只复制到自己的隔离场景副本的固定文件
  `output/mesh_surface.pcd`；原场景文件只读，不覆盖正式地图或旧 PCD。
- 每个候选计划从同一份 `all_tasks.txt/prompts.txt/offset.txt` 重建，
  任务摘要相同，`inputs.output/mesh_surface.pcd` 记录该变体的真实摘要。
- 候选名由文件名推导：`mesh_surface.pcd → final`、`3dgs.pcd → gaussian`、
  `*faces*.pcd → faces`；缺失候选直接报错，不会静默替换。
- `--prepare-only` 只准备隔离场景、计划与 `experiment.json`，不启动容器。
- 正式 `run_scene.sh --collect-only` 不接收地图参数；对比脚本只通过
  隔离场景的固定文件名切换地图。
- 所有失败进入统计；不同候选使用相同 group/scene 超时预算。

测试：

```bash
pipelines/scene2data/.venv/bin/python -m unittest discover -s pipelines/scene2data/tests -v
```

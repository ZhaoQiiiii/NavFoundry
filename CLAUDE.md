# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

3D Gaussian Splatting indoor scenes → simulated drone flight → navigation trajectories and forward-view RGB/depth data for VLN / embodied AI. Pipeline stages: **preprocess → target generation → collection → data management**.

`AGENTS.md` at the repo root is the canonical project-rules file (pipeline quirks, conventions, commit style). This file is the command and architecture quick reference; when a command or invariant changes, update both.

## Commands

All real work runs inside the `zero-foundry:latest` container. Entry scripts call `utils/container.sh create`; `build.sh` and `run_collect.sh` pass `--recreate`, which **force-removes and recreates** the container `zero-foundry-${USER}`, while `run_manager.sh` reuses a stopped/running container. Only host-mounted paths (repo, `DATASETS_DIR`, `~/.ssh`) persist. `--recreate` refuses while a collection is alive (`collect_session.sh is-running` or a non-`Idle` `zero-foundry` tmux window) or when `zero-foundry:latest` is missing; stale tmux/state leftovers are cleaned automatically, and `run_collect.sh --force` stops a still-running collection before recreating. Run from `scripts/` unless noted.

| Purpose | Command |
|---|---|
| Install Docker + NVIDIA toolkit (once) | `./install_docker.sh` |
| Build images (`zero-foundry:latest` + `splat-transform:latest`; `base` builds `robokit:latest` first) | `./build_docker.sh [base\|splat-transform\|all] [--force] [--no-proxy]` |
| Create host `.venv` (numpy/scipy/openai/Pillow/plyfile) | `./utils/setup_venv.sh [--force]` |
| Build catkin workspaces | `./build.sh [--clean\|--rebuild] [all\|super]` |
| Preprocess scenes (script runs on host) | `./run_preprocess.sh [--clean]` |
| Collect data | `./run_collect.sh [--force]` |
| Collect a batch concurrently (one container per scene attempt) | `./run_collect_batch.sh [--batch-id ID] [--concurrency auto\|N] [--groups N] [--executions N] [--targets N] [--close-partial]` |
| Manage collected data | `./run_manager.sh [scan\|move\|all\|check <scene>]` |
| Shell into container | `./utils/container.sh enter` |

- There is no test, lint, or CI setup. Verification is running the scripts above.
- `run_generate.sh` exists, but target generation is actually driven from `collect_dataset.sh` → `collect_scene.sh` → `utils/targets_generator.sh`.
- `build.sh --clean` only cleans (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.
- Logs go to `logs/{preprocess,collect,build}/<YYYYmmdd_HHMMSS>/`.

## Architecture

### Containers

| Container | Base | Role |
|---|---|---|
| `zero-foundry:latest` | Ubuntu 20.04 / ROS Noetic + CUDA 12.8.1 runtime | collection, mapping, planning, and the RoboKit GsplatRender/LidarRender/RerunBridge tools |
| `splat-transform` | Ubuntu 22.04 + CUDA | PLY decompress / voxelize only |
| `robokit:latest` | RoboKit (ROS Noetic + CUDA) | build-time source image; copied into `zero-foundry:latest`, not run directly |

`splat-transform`'s GPU modules require `GLIBC_2.32`, while focal is pinned to 2.31. Do not merge the images. At build time `build_docker.sh base` builds `robokit:latest` from the `runtime/RoboKit` submodule, then `COPY --from=robokit` brings `/opt/uv-python`, `/opt/gsplat-venv`, `/opt/rerun-venv`, `/opt/gsplat-render`, `/opt/lidar-render`, `/opt/rerun-bridge` and `/opt/robokit` into `zero-foundry:latest`. Renderers run in the same container; no Docker socket is mounted.

### Pipeline

1. **Preprocess** — `scripts/utils/preprocess.sh`, per scene under `$DATASETS_DIR/$DATASET_NAME`:
   - `splat-transform` container + GPU: `3dgs_compressed.ply` → `output/3dgs.ply`; denoised PLY → `3dgs.voxel.json` + `.voxel.bin`.
   - Host `.venv/bin/python` runs `runtime/tools/splat-transform_tools/gs_denoise.py`.
   - Host `.venv/bin/python` runs `runtime/tools/splat-transform_tools/ply_to_pcd.py`, producing `output/3dgs.pcd`（LidarRender / marsim_render 的 LiDAR 渲染输入）。
   - Host `python3` runs `runtime/tools/splat-transform_tools/voxel_octree.py`, producing `3dgs.occ` and `3dgs_inflated.occ` with shared origin/dims/resolution. `--resolution 0.1 --inflate-radius 0.3` is hardcoded at `scripts/utils/preprocess.sh:139`; there is no `INFLATE_RADIUS` knob in `config.sh`.

2. **Generate targets** — `runtime/tools/targets_generator/main.py` (invoked through `utils/targets_generator.sh`) reads `<scene>/labels.json` and the `.occ` maps, then writes `all_tasks.txt`, `prompts.txt`, `floor_plan_*.png/pickle` into `temp/collect_data/scene_plans/`. Only `point`, `object`, `orbit`, `pattern` are registered in `argparse`/`FACTORY`; the other `TARGET_TYPE` mode files are unreachable stubs. `labels.json` comes from the dataset, not from preprocessing.

3. **Collect** — `collect_dataset.sh` iterates scenes → `collect_scene.sh` iterates task groups → `collect_group.sh` runs one execution in tmux windows (`ROS-Core`, `SUPER`, `Gsplat-Renderer`, `Lidar-Renderer`, `Rviz`, `Goal Sender`, `Data Saver`). Live loop:
   ```
   goal_sender → /goal_pos → SUPER fsm_node (ROG-Map + A* + MINCO) → /super/planner/pos_cmd
                → perfect_drone (kinematic) → /super/sim/lidar_slam/odom
                → lidar_render (RoboKit, at odom) → /super/sim/cloud_registered (+ /super/sim/global_pc)
   gsplat_render (RoboKit, at odom) → /gsplat_render/camera0/{color,depth}/image → data_saver → images/ + data.csv
   ```
   Camera: front `camera0` only (640×480 @ 15 Hz, gimbal-stabilized), rendered by RoboKit `GsplatRender`; `data_saver` records just that stream. 两个渲染器与所有采集节点位于同一个 `zero-foundry` 容器；`run_gsplat_render.sh` / `run_lidar_render.sh` 直接 `exec /opt/robokit/docker/entrypoint.sh`。仿真为运动学模型（`perfect_drone`，无跟踪误差）；LiDAR 默认由 RoboKit `LidarRender` 从 preprocess 生成的 `3dgs.pcd` 渲染（`LIDAR_RENDER_ENABLED=True`），经 `/super/sim/cloud_registered` 供 ROG-Map 在线建图，此时 `perfect_drone` 只发 odom/TF；设为 `False` 则回退到 `perfect_drone` 内置的 `marsim_render`。`/super/fsm/{traj_done,goal_adjusted,goal_abandoned}` 回传给 goal sender 做到达判定。

4. **Manage** — `run_manager.sh` → `scripts/utils/data_manager.sh` → `runtime/tools/data_manager/*`: `move` validated scenes to `data/ready/`, `enrich` prompts with a VLM, `index`, `check` (interactive GUI trajectory QC, run manually).

### Batch collection (single host)

`scripts/run_collect_batch.sh` → `runtime/tools/batch_collection/scheduler.py` drives concurrent scene attempts. Each attempt is one one-shot `zero-foundry:latest` container (`container.sh create-attempt` → `scripts/batch/attempt_entry.sh`), with bridge networking, per-attempt work dir, explicit GPU UUID, read-only code/dataset mounts and `VISUALIZATION_MODE=off`. Host `scripts/batch/run_attempt.sh` performs the plan handshake (`plan_candidate`/`plan_ready` → `freeze-plan` → `plan_frozen` + `go`), captures logs, enforces the timeout and removes the container. The scheduler validates each group's record count, RGB/depth/pose/video files and `saver_result.json`, commits artifacts + group manifests, retries only missing groups (default 2 attempts per scene), and freezes `manifests/batch-v1.json`. Batch state is separate from `data/staging` progress. Batch mode is selected only by `ZF_*` env overrides (`ZF_TEMP_DIR`, `ZF_PLAN_DIR`, `ZF_PLAN_ONLY`, `ZF_OUTPUT_ROOT`, `ZF_GROUP_RESULT_DIR`, `ZF_GROUP_IDS`); the interactive path is unchanged. `--concurrency auto` is 1 in the first version; manual `N` backfills as scenes finish. Rerun the same `--batch-id` to resume; `--close-partial` (or `scheduler.py close --partial`) freezes a partial batch.

### ROS workspaces

`build.sh` builds the catkin workspace `runtime/SUPER/`（采集使用的规划器与仿真）。

- `runtime/SUPER/` — 采集规划器与仿真器，catkin workspace root（`src/CMakeLists.txt`），包在 `src/`：
  - `super_planner` — `fsm_node`（`INIT/WAIT_GOAL/YAWING/GENERATE_TRAJ/FOLLOW_TRAJ` FSM，10 Hz 重规划 + 100 Hz 发指令）；采集配置由 `runtime/SUPER/src/super_planner/config/collect.yaml.in` + `gen_collect_config.py` 每轮生成。
  - `rog_map` — ROG-Map 在线概率占据栅格，订阅 `/super/sim/cloud_registered` + `/super/sim/lidar_slam/odom`。
  - `mars_uav_sim/marsim_render` — OpenGL 渲染 PCD 生成 LiDAR 扫描（`LIDAR_RENDER_ENABLED=False` 时由 `perfect_drone` 使用）；`mars_uav_sim/perfect_drone_sim` — 运动学无人机模型，订阅 `/super/planner/pos_cmd`，发 odom（LidarRender 接管时不再发点云）。
  - `mission_planner`、`rviz_plugins` — 上游演示与 RViz 工具插件。
  - 启动：`scripts/runtime/run_super.sh`（`fsm_node` + `perfect_drone`；`/super/goal_pos`、`/super/goal_yaw` remap 到 `/goal_pos`、`/goal_yaw`）。
  - 本 fork 的本地改动：新增 `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}` 三个状态信号，以及外部 `/super/goal_yaw` 朝向参考。
- `runtime/data_collection/` — plain `python3` nodes (no catkin): `pub_goal.py`, `pub_yaw.py`, `data_saver.py`. Launched via `run_goal_sender.sh`, `run_data_saver.sh` from tmux windows in `collect_group.sh`; they only need `/opt/ros/noetic`, not a catkin build.
- Other key topics: `/goal_pos`, `/goal_yaw`, `/goals_list`, `/super/planner/pos_cmd`, `/super/sim/lidar_slam/odom`, `/super/sim/cloud_registered`, `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}`, `/gsplat_render/camera0/{color,depth}/image`, `/target_reached`.

### Python environments — do not mix

| Environment | Used for |
|---|---|
| Host `.venv` | `gs_denoise.py` only |
| Host system `python3` | `voxel_octree.py` |
| Container `/opt/zero-foundry` (Py 3.10) | collection, `targets_generator`, `data_manager` |
| Container `/usr/bin/python3` (ROS Noetic) | RoboKit renderer ROS bridges |
| Container `/opt/gsplat-venv` (Py 3.10, torch 2.7.0+cu128) | RoboKit GsplatRender |
| Container `/opt/rerun-venv` (Py 3.10, rerun-sdk 0.32) | RoboKit RerunBridge sink |
| `splat-transform` container | decompress / voxelize |
| `inference_client` (library, no CLI) | imported by `data_manager/prompts_enricher.py`, runs under `/opt/zero-foundry` python3 |

### Configuration

`scripts/config.sh` is the single parameter source. It exports everything and dispatches `${TARGET_TYPE}_params`; adding a `TARGET_TYPE` requires a matching function or sourcing aborts (the failed lookup does `exit 1`, so every entry script dies before doing anything). `config.sh` also validates `TASK_GROUPS_NUM`/`EXECUTIONS_NUM`/`MAX_SCENES_NUM`/`TARGETS_NUM` as non-negative integers.

Tuned in `config.sh` today: `DATASETS_DIR` points at an external drive (`/media/...`), `TARGET_SCENE_NAME` defaults to **one** scene (`0001_839920`), `TARGET_TYPE=object`, `MAX_SCENES_NUM=10`. All nine `*_params` functions currently set the same `TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3` (discrete tasks add `TARGETS_NUM=5`). `TARGET_SCENE_NAME=""` means all scenes; because the default names a specific scene, an unmatched name silently collects nothing. `container.sh create` mounts `DATASETS_DIR` only if the directory exists, otherwise warns and skips.

### Data layout and resumability

```
data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group>/<execution>/<target>/
data/ready/<DATASET>/<scene>/<TARGET_TYPE>/
data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt
data/collection_batches/<batch_id>/          # batch plan, state, plans, attempts, artifacts, groups, manifests
```

Scenes listed in `finished_*` or `failed_*` are skipped; partially collected scenes resume from the highest existing group number (`collect_dataset.sh:162-171`), and only `TASK_GROUPS_NUM - EXISTING_GROUPS` groups are run. A scene counts toward `MAX_SCENES_NUM` only if it exits 0 or 1, so failures don't consume the budget. `collect_dataset.sh` exit codes: 0 ok, 1 partial, 2 all groups failed, 3 planner crash, 4 target-generation fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (the 3/4 handlers have `record_failed_scene` commented out), so those scenes are retried. `temp/` is wiped at the start of every scene and is the hand-off between `collect_scene.sh`, `offset.sh`, and `run_goal_sender.sh` (`task.txt`, `scene.txt`, `offset.txt`).

## Verified inconsistencies

- `.envs/example_*.env` set `CONNECTION_MODE`, but `scripts/utils/data_manager.sh enrich` reads `MODE` (default `ssh`). An api env without `MODE` attempts an SSH tunnel.

## Where to read more

- `runtime/tools/*/README.md` (Chinese) for per-tool behavior and parameters.
- `AGENTS.md` for pipeline conventions and the emoji-prefixed commit style.
- `scripts/config.sh` for every tunable.

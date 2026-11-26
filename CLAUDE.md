# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

3D Gaussian Splatting indoor scenes → simulated drone flight → navigation trajectories and forward-view RGB/depth data for VLN / embodied AI. Pipeline stages: **preprocess → target generation → collection → data management**.

`AGENTS.md` at the repo root is the canonical project-rules file (pipeline quirks, conventions, commit style). This file is the command and architecture quick reference; when a command or invariant changes, update both.

## Commands

All real work runs inside the `zero-foundry:latest` container. Entry scripts call `utils/container_create.sh`, which **force-removes and recreates** the container `zero-foundry-${USER}` on every invocation, so only host-mounted paths (repo, `DATASETS_DIR`, `~/.ssh`) persist. It refuses to rebuild while the collection tmux session `zero-foundry` is alive or when `zero-foundry:latest` is missing. Run from `scripts/` unless noted.

| Purpose | Command |
|---|---|
| Install Docker + NVIDIA toolkit (once) | `./install_docker.sh` |
| Build images (`zero-foundry:latest` + `splat-transform:latest`) | `./build_docker.sh [base\|splat-transform\|all] [--force] [--no-proxy]` |
| Create host `.venv` (numpy/scipy/openai/Pillow/plyfile) | `./utils/setup_venv.sh [--force]` |
| Build catkin workspaces | `./build.sh [--clean\|--rebuild] [all\|super\|ros-utils]` |
| Preprocess scenes (script runs on host) | `./run_preprocess.sh [--clean]` |
| Collect data | `./run_collect.sh` |
| Manage collected data | `./run_manager.sh [scan\|move\|all\|check <scene>]` |
| Shell into container | `./utils/container_bash.sh` |

- There is no test, lint, or CI setup. Verification is running the scripts above.
- `run_generate.sh` exists, but target generation is actually driven from `collect_dataset.sh` → `collect_scene.sh` → `utils/targets_generator.sh`.
- `build.sh --clean` only cleans (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.
- Logs go to `logs/{preprocess,collect,build}/<YYYYmmdd_HHMMSS>/`.

## Architecture

### Containers

| Container | Base | Role |
|---|---|---|
| `zero-foundry:latest` | Ubuntu 20.04 / ROS Noetic | collection, mapping, planning |
| `splat-transform` | Ubuntu 22.04 + CUDA | PLY decompress / voxelize only |
| `gsplat-render:noetic` | RoboKit `GsplatRender` (ROS Noetic + CUDA) | per-group 3DGS RGB/depth rendering + ROS bridge |

`splat-transform`'s GPU modules require `GLIBC_2.32`, while focal is pinned to 2.31. Do not merge the images. `gsplat-render` is started from inside `zero-foundry` through the docker socket; the repo is also mounted at its host path so `run.sh`'s bind mounts resolve on the host daemon.

### Pipeline

1. **Preprocess** — `scripts/utils/preprocess.sh`, per scene under `$DATASETS_DIR/$DATASET_NAME`:
   - `splat-transform` container + GPU: `3dgs_compressed.ply` → `output/3dgs.ply`; denoised PLY → `3dgs.voxel.json` + `.voxel.bin`.
   - Host `.venv/bin/python` runs `runtime/tools/splat-transform_tools/gs_denoise.py`.
   - Host `.venv/bin/python` runs `runtime/tools/splat-transform_tools/ply_to_pcd.py`, producing `output/3dgs.pcd`（SUPER 的 marsim LiDAR 渲染输入）。
   - Host `python3` runs `runtime/tools/splat-transform_tools/voxel_octree.py`, producing `3dgs.occ` and `3dgs_inflated.occ` with shared origin/dims/resolution. `--resolution 0.1 --inflate-radius 0.3` is hardcoded at `scripts/utils/preprocess.sh:139`; there is no `INFLATE_RADIUS` knob in `config.sh`.

2. **Generate targets** — `runtime/tools/targets_generator/main.py` (invoked through `utils/targets_generator.sh`) reads `<scene>/labels.json` and the `.occ` maps, then writes `all_tasks.txt`, `prompts.txt`, `floor_plan_*.png/pickle` into `temp/collect_data/scene_plans/`. Only `point`, `object`, `orbit`, `pattern` are registered in `argparse`/`FACTORY`; the other `TARGET_TYPE` mode files are unreachable stubs. `labels.json` comes from the dataset, not from preprocessing.

3. **Collect** — `collect_dataset.sh` iterates scenes → `collect_scene.sh` iterates task groups → `collect_group.sh` runs one execution in tmux windows (`ROS-Core`, `SUPER`, `Gsplat-Renderer`, `Rviz`, `Goal Sender`, `Data Saver`). Live loop:
   ```
   goal_sender → /goal_pos → SUPER fsm_node (ROG-Map + A* + MINCO) → /super/planner/pos_cmd
                → perfect_drone (kinematic + marsim LiDAR) → /super/sim/lidar_slam/odom + /super/sim/cloud_registered
   gsplat_render (RoboKit, at odom) → /gsplat_render/camera0/{color,depth}/image → data_saver → images/ + data.csv
   ```
   Camera: front `camera0` only (640×480 @ 15 Hz, gimbal-stabilized), rendered by the RoboKit `GsplatRender` container; `data_saver` records just that stream. 仿真为运动学模型（`perfect_drone`，无跟踪误差）；LiDAR 由 `marsim_render` 从 preprocess 生成的 `3dgs.pcd` 渲染，经 `/super/sim/cloud_registered` 供 ROG-Map 在线建图。`/super/fsm/{traj_done,goal_adjusted,goal_abandoned}` 回传给 goal sender 做到达判定。

4. **Manage** — `run_manager.sh` → `scripts/utils/data_manager.sh` → `runtime/tools/data_manager/*`: `move` validated scenes to `data/ready/`, `enrich` prompts with a VLM, `index`, `check` (interactive GUI trajectory QC, run manually).

### ROS workspaces

`build_code.sh` builds two catkin workspaces: `runtime/planner/SUPER/`（采集使用的规划器与仿真）和 `runtime/ros_utils/`。

- `runtime/planner/SUPER/` — 采集规划器与仿真器，catkin workspace root（`src/CMakeLists.txt`），包在 `src/`：
  - `super_planner` — `fsm_node`（`INIT/WAIT_GOAL/YAWING/GENERATE_TRAJ/FOLLOW_TRAJ` FSM，10 Hz 重规划 + 100 Hz 发指令）；采集配置由 `scripts/runtime/super/collect.yaml.in` + `gen_collect_config.py` 每轮生成。
  - `rog_map` — ROG-Map 在线概率占据栅格，订阅 `/super/sim/cloud_registered` + `/super/sim/lidar_slam/odom`。
  - `mars_uav_sim/marsim_render` — OpenGL 渲染 PCD 生成 LiDAR 扫描；`mars_uav_sim/perfect_drone_sim` — 运动学无人机模型，订阅 `/super/planner/pos_cmd`，发 odom 与点云。
  - `mission_planner`、`rviz_plugins` — 上游演示与 RViz 工具插件。
  - 启动：`scripts/runtime/run_super.sh`（`fsm_node` + `perfect_drone`；`/super/goal_pos`、`/super/goal_yaw` remap 到 `/goal_pos`、`/goal_yaw`）。
  - 本 fork 的本地改动：新增 `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}` 三个状态信号，以及外部 `/super/goal_yaw` 朝向参考。
- `runtime/planner/GCOPTER/` — **已停用**：采集链路不再引用，等待整体删除。
- `runtime/ros_utils/` — catkin workspace (`build/`, `devel/` are git-ignored). Catkin packages live under `runtime/ros_utils/src/`: `gspc_publisher`（保留，但采集不再启动）、`ROS-TCP-Endpoint` (Unity bridge). Script nodes (no `package.xml`, run with `python3`) live under `runtime/ros_utils/scripts/`: `gsplat_renderer` (legacy in-repo RGB/depth renderer), `data_collection` (`pub_goal.py`, `pub_yaw.py`, `data_saver.py`). Collection renders through RoboKit's `GsplatRender` container via `scripts/runtime/run_gsplat_render.sh`; the other nodes launch via `run_goal_sender.sh`, `run_data_saver.sh`, `run_rviz.sh`, all from tmux windows in `collect_group.sh`.
- Other key topics: `/goal_pos`, `/goal_yaw`, `/goals_list`, `/super/planner/pos_cmd`, `/super/sim/lidar_slam/odom`, `/super/sim/cloud_registered`, `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}`, `/gsplat_render/camera0/{color,depth}/image`, `/target_reached`.

### Python environments — do not mix

| Environment | Used for |
|---|---|
| Host `.venv` | `gs_denoise.py` only |
| Host system `python3` | `voxel_octree.py` |
| Container `/opt/zero-foundry` (Py 3.10) | collection, `targets_generator`, `data_manager` |
| `splat-transform` container | decompress / voxelize |
| `inference_client` (library, no CLI) | imported by `data_manager/prompts_enricher.py`, runs under `/opt/zero-foundry` python3 |

### Configuration

`scripts/config.sh` is the single parameter source. It exports everything and dispatches `${TARGET_TYPE}_params`; adding a `TARGET_TYPE` requires a matching function or sourcing aborts (the failed lookup does `exit 1`, so every entry script dies before doing anything). `config.sh` also validates `TASK_GROUPS_NUM`/`EXECUTIONS_NUM`/`MAX_SCENES_NUM`/`TARGETS_NUM` as non-negative integers.

Tuned in `config.sh` today: `DATASETS_DIR` points at an external drive (`/media/...`), `TARGET_SCENE_NAME` defaults to **one** scene (`0001_839920`), `TARGET_TYPE=object`, `UNITY_ENABLED=True`, `MAX_SCENES_NUM=10`. All nine `*_params` functions currently set the same `TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3` (discrete tasks add `TARGETS_NUM=5`). `TARGET_SCENE_NAME=""` means all scenes; because the default names a specific scene, an unmatched name silently collects nothing. `container_create.sh` mounts `DATASETS_DIR` only if the directory exists, otherwise warns and skips.

### Data layout and resumability

```
data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group>/<execution>/<target>/
data/ready/<DATASET>/<scene>/<TARGET_TYPE>/
data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt
```

Scenes listed in `finished_*` or `failed_*` are skipped; partially collected scenes resume from the highest existing group number (`collect_dataset.sh:162-171`), and only `TASK_GROUPS_NUM - EXISTING_GROUPS` groups are run. A scene counts toward `MAX_SCENES_NUM` only if it exits 0 or 1, so failures don't consume the budget. `UNITY_ENABLED=True` launches the Unity bridge via `scripts/runtime/run_tcp.sh`. `collect_dataset.sh` exit codes: 0 ok, 1 partial, 2 all groups failed, 3 planner crash, 4 target-generation fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (the 3/4 handlers have `record_failed_scene` commented out), so those scenes are retried. `temp/` is wiped at the start of every scene and is the hand-off between `collect_scene.sh`, `run_gcopter.sh`, `offset.sh`, and `run_goal_sender.sh` (`task.txt`, `scene.txt`, `offset.txt`).

## Verified inconsistencies

- `.envs/example_*.env` set `CONNECTION_MODE`, but `scripts/utils/data_manager.sh enrich` reads `MODE` (default `ssh`). An api env without `MODE` attempts an SSH tunnel.

## Where to read more

- `runtime/tools/*/README.md` (Chinese) for per-tool behavior and parameters.
- `AGENTS.md` for pipeline conventions and the emoji-prefixed commit style.
- `scripts/config.sh` for every tunable.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

3D Gaussian Splatting indoor scenes → simulated drone flight → navigation trajectories and multi-view RGB/depth data for VLN / embodied AI. Pipeline stages: **preprocess → target generation → collection → data management**.

`AGENTS.md` at the repo root is the canonical project-rules file (pipeline quirks, conventions, commit style). This file is the command and architecture quick reference; when a command or invariant changes, update both.

## Commands

All real work runs inside the `diff-foundry:latest` container. Entry scripts call `container_create.sh`, which **force-removes and recreates** the container `diff-foundry-${USER}` on every invocation, so only host-mounted paths (repo, `DATASETS_DIR`, `~/.ssh`) persist. Run from `scripts/` unless noted.

| Purpose | Command |
|---|---|
| Install Docker + NVIDIA toolkit (once) | `./install_docker.sh` |
| Build images (from repo root) | `docker build -f docker/Dockerfile.base -t diff-foundry:latest .`<br>`docker build -f docker/Dockerfile.splat-transform -t splat-transform .` |
| Create host `.venv` (numpy/scipy/openai/Pillow) | `./setup_venv.sh [--force]` |
| Build catkin workspaces | `./run_build.sh [--clean\|--rebuild] [all\|gcopter\|ros-utils]` |
| Preprocess scenes (script runs on host) | `./run_preprocess.sh [--clean]` |
| Collect data | `./run_collect.sh` |
| Manage collected data | `./run_manager.sh [scan\|move\|all\|check <scene>]` |
| Shell into container | `./container_bash.sh` |

- There is no test, lint, or CI setup. Verification is running the scripts above.
- `run_generate.sh` exists, but target generation is actually driven from `collect_dataset.sh` → `collect_scene.sh` → `utils/targets_generator.sh`.
- `run_build.sh --clean` only cleans (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.
- Logs go to `logs/{preprocess,collect,build}/<YYYYmmdd_HHMMSS>/`.

## Architecture

### Two-container hard constraint

| Container | Base | Role |
|---|---|---|
| `diff-foundry:latest` | Ubuntu 20.04 / ROS Noetic | collection, mapping, planning |
| `splat-transform` | Ubuntu 22.04 + CUDA | PLY decompress / voxelize only |

`splat-transform`'s GPU modules require `GLIBC_2.32`, while focal is pinned to 2.31. Do not merge the images.

### Pipeline

1. **Preprocess** — `scripts/utils/preprocess.sh`, per scene under `$DATASETS_DIR/$DATASET_NAME`:
   - `splat-transform` container + GPU: `3dgs_compressed.ply` → `output/3dgs.ply`; denoised PLY → `3dgs.voxel.json` + `.voxel.bin`.
   - Host `.venv/bin/python` runs `src/tools/splat-transform_tools/gs_denoise.py`.
   - Host `python3` runs `src/tools/splat-transform_tools/voxel_octree.py`, producing `3dgs.occ` and `3dgs_inflated.occ` with shared origin/dims/resolution. `--resolution 0.1 --inflate-radius 0.3` is hardcoded at `scripts/utils/preprocess.sh:139`; there is no `INFLATE_RADIUS` knob in `config.sh`.

2. **Generate targets** — `src/tools/targets_generator/main.py` (invoked through `utils/targets_generator.sh`) reads `<scene>/labels.json` and the `.occ` maps, then writes `all_tasks.txt`, `prompts.txt`, `floor_plan_*.png/pickle` into `temp/collect_data/scene_plans/`. Only `point`, `object`, `orbit`, `pattern` are registered in `argparse`/`FACTORY`; the other `TARGET_TYPE` mode files are unreachable stubs. `labels.json` comes from the dataset, not from preprocessing.

3. **Collect** — `collect_dataset.sh` iterates scenes → `collect_scene.sh` iterates task groups → `collect_group.sh` runs one execution in tmux windows (`ROS-Core`, `GCOPTER`, `Gsplat-Renderer`, `GSPC-Publiser`, `Rviz`, `Goal Sender`, `Data Saver`). Live loop:
   ```
   goal_sender → /uav_actions → gcopter (A* + SFC + MINCO) → /planning/pos_cmd
                → so3_control → so3_quadrotor_simulator → /drone_0_visual_slam/odom
   gsplat_renderer (at odom) → /camera{0..3}_gsplat/image/{rgb,depth} → data_saver → images/ + data.csv
   ```
   Cameras: `camera0` front, `camera1` back, `camera2` left, `camera3` right (640×480 @ 30 Hz, gimbal-stabilized by default). `gspc_publisher` publishes `/mid360/points` from the denoised PLY. The planner does **not** subscribe to it; obstacle avoidance uses the static inflated `.occ`.

4. **Manage** — `run_manager.sh` → `scripts/utils/data_manager.sh` → `src/tools/data_manager/*`: `move` validated scenes to `data/ready/`, `enrich` prompts with a VLM, `index`, `check` (interactive GUI trajectory QC, run manually).

### ROS workspaces

`build.sh` builds two catkin workspaces: `src/GCOPTER/` (what collection uses) and `src/ros_utils/`. `src/planner/` is legacy — still present and buildable, but no script references it.

- `src/GCOPTER/` — submodule (`foundry` branch) rearranged into a catkin workspace root:
  - `src/gcopter/` — upstream package. `global_planning.cpp` is the upstream demo (untouched); `collect_node.cpp` is the collection adapter: loads the `.occ`, owns the `INIT/WAIT_GOAL/PLAN/EXECUTE` FSM, calls upstream `sfc_gen::planPath` → `convexCover` → `shortCut` → `GCOPTER_PolytopeSFC::setup/optimize`, and publishes `/planning/pos_cmd`.
  - `voxel_map.hpp` carries a local patch: `dilate(r<=0)` calls the added `computeSurf()`. Without it, loading the already-inflated `.occ` with `InflateRadius=0` leaves `surf` empty and the SFC has no obstacle constraint.
  - `src/utils/` — copies of `quadrotor_msgs`, `uav_utils`, `pose_utils`, `so3_control`, `so3_quadrotor_simulator`, `odom_visualization`, `perception_utils`.
  - `src/map_gen/mockamap` — upstream mock map package.
  - Launch: `run_in_collect.launch` (8 args incl. `inflate_radius`) → `include/advanced_param_collect.xml` + `include/simulator.xml`. Driven by `scripts/utils/gcopter.sh`.
  - Discrete tasks only: `/waypoint_list` is not implemented, so `collect_scene.sh` aborts on `pattern`/`orbit`/stubs.
- `src/planner/` — legacy GCOPTER fork, all inside package `gcopter`:
  - `gcopter_node.cpp` (15 lines) is only a shell: `Config` + `GcopterPlanner::init` + `ros::spin`.
  - `gcopter_fsm.cpp` (269) — `INIT/WAIT_GOAL/PLAN/EXECUTE` FSM on a 100 Hz timer, loads the `.occ`, subscribes `/uav_actions`, `/waypoint_list`, odom, `/planning/yaw_cmd`, publishes `/planning/pos_cmd`, `/traj_done`, `/goal_abandoned` + rviz markers.
  - `gcopter_planner.cpp` (490) — `planOnce` / `planOnceWaypt`, A* call, corridor, yaw construction.
  - `gcopter_optimizer.cpp` (550) — `GcopterWayptS3`: MINCO_S3NU + L-BFGS with hard waypoint and optional SFC polytope constraints.
  - `gcopter_traj_server.cpp` (290) — compiled into `gcopter_node` but not launched by any launch file; no script references it.
  - Headers in `include/`: `sfc_gen.hpp` (`planPathAStar`, 0.1 m grid), `minco.hpp`, `gcopter.hpp` (`GCOPTER_PolytopeSFC`), `flatness.hpp`, `voxel_map.hpp`, `lbfgs.hpp`.
  - Launch: `run_in_collect.launch` → `include/advanced_param_collect.xml` (node + params) + `include/simulator.xml` (`so3_control` + `so3_quadrotor_simulator`). Driven by `scripts/utils/gcopter.sh`, which pulls init pose from `temp/task.txt` and `occ_file` from `temp/scene.txt`.
  - Shared sim stack under `planner/src/utils/`: `so3_control`, `so3_quadrotor_simulator`, `quadrotor_msgs`, `uav_utils`, `pose_utils`, `odom_visualization`, `perception_utils`.
- `src/ros_utils/` — catkin workspace whose packages live under `src/ros_utils/src/` (`build/`, `devel/` are git-ignored): `gsplat_renderer` (RGB/depth), `gspc_publisher` (`/mid360/points`), `data_collection` (`pub_goal.py`, `pub_yaw.py`, `data_saver.py`), `ROS-TCP-Endpoint` (Unity bridge). Launched by one script per node under `scripts/utils/` (`gsplat_renderer.sh`, `gspc_publisher.sh`, `goal_sender.sh`, `data_saver.sh`, `rviz.sh`), all from tmux windows in `collect_group.sh`.
- `src/Diff-Planner/` is also a submodule (LiDAR localization + UAV simulator); it is not built by `build.sh`.
- Both `GCOPTER` and `planner` define a package named `gcopter` — never source both `devel/setup.bash` files; the later one silently shadows the earlier.
- Other key topics: `/waypoint_list`, `/planning/yaw_cmd`, `/traj_done`, `/goal_adjusted`, `/goal_abandoned`, `/target_reached`.

### Python environments — do not mix

| Environment | Used for |
|---|---|
| Host `.venv` | `gs_denoise.py` only |
| Host system `python3` | `voxel_octree.py` |
| Container `/opt/diffrobot` (Py 3.10) | collection, `targets_generator`, `data_manager` |
| `splat-transform` container | decompress / voxelize |
| `inference_client` (library, no CLI) | imported by `data_manager/prompts_enricher.py`, runs under `/opt/diffrobot` python3 |

### Configuration

`scripts/config.sh` is the single parameter source. It exports everything and dispatches `${TARGET_TYPE}_params`; adding a `TARGET_TYPE` requires a matching function or sourcing aborts (the failed lookup does `exit 1`, so every entry script dies before doing anything). `config.sh` also validates `TASK_GROUPS_NUM`/`EXECUTIONS_NUM`/`MAX_SCENES_NUM`/`TARGETS_NUM` as non-negative integers.

Tuned in `config.sh` today: `DATASETS_DIR` points at an external drive (`/media/...`), `TARGET_SCENE_NAME` defaults to **one** scene (`0001_839920`), `TARGET_TYPE=object`, `UNITY_ENABLED=True`, `MAX_SCENES_NUM=10`. All nine `*_params` functions currently set the same `TASK_GROUPS_NUM=10 EXECUTIONS_NUM=3` (discrete tasks add `TARGETS_NUM=5`). `TARGET_SCENE_NAME=""` means all scenes; because the default names a specific scene, an unmatched name silently collects nothing. `container_create.sh` mounts `DATASETS_DIR` only if the directory exists, otherwise warns and skips.

### Data layout and resumability

```
data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group>/<execution>/<target>/
data/ready/<DATASET>/<scene>/<TARGET_TYPE>/
data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt
```

Scenes listed in `finished_*` or `failed_*` are skipped; partially collected scenes resume from the highest existing group number (`collect_dataset.sh:162-171`), and only `TASK_GROUPS_NUM - EXISTING_GROUPS` groups are run. A scene counts toward `MAX_SCENES_NUM` only if it exits 0 or 1, so failures don't consume the budget. `UNITY_ENABLED=True` in `config.sh` hits the missing-script bug below on every group. `collect_dataset.sh` exit codes: 0 ok, 1 partial, 2 all groups failed, 3 planner crash, 4 target-generation fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (the 3/4 handlers have `record_failed_scene` commented out), so those scenes are retried. `temp/` is wiped at the start of every scene and is the hand-off between `collect_scene.sh`, `gcopter.sh`, `offset.sh`, and `goal_sender.sh` (`task.txt`, `scene.txt`, `offset.txt`).

## Verified inconsistencies

- `UNITY_ENABLED=True` makes `collect_group.sh:162-168` open a `ROS-Unity Bridge` tmux window running `scripts/utils/ros_bridge.sh` (line 166), which does not exist; the actual bridge launcher is `scripts/utils/tcp.sh` (`ros_tcp_endpoint/endpoint.launch`). `config.sh` ships this as `True`, so the window fails on every group.
- `.envs/example_*.env` set `CONNECTION_MODE`, but `scripts/utils/data_manager.sh enrich` reads `MODE` (default `ssh`). An api env without `MODE` attempts an SSH tunnel.
- `README.md`'s build command references `docker/Dockerfile`; the actual file is `docker/Dockerfile.base`.

## Where to read more

- `src/tools/*/README.md` (Chinese) for per-tool behavior and parameters.
- `AGENTS.md` for pipeline conventions and the emoji-prefixed commit style.
- `scripts/config.sh` for every tunable.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

3D Gaussian Splatting indoor scenes → simulated drone flight → navigation trajectories and multi-view RGB/depth data for VLN / embodied AI. Pipeline stages: **preprocess → target generation → collection → data management**.

`AGENTS.md` at the repo root is the canonical project-rules file (pipeline quirks, conventions, commit style). This file is the command and architecture quick reference; when a command or invariant changes, update both.

## Commands

All real work runs inside the `zero-foundry:latest` container. Entry scripts call `container_create.sh`, which **force-removes and recreates** the container `zero-foundry-${USER}` on every invocation, so only host-mounted paths (repo, `DATASETS_DIR`, `~/.ssh`) persist. Run from `scripts/` unless noted.

| Purpose | Command |
|---|---|
| Install Docker + NVIDIA toolkit (once) | `./install_docker.sh` |
| Build images (`zero-foundry:latest` + `splat-transform:latest`) | `./build_image.sh [base\|splat-transform\|all] [--force]` |
| Create host `.venv` (numpy/scipy/openai/Pillow) | `./setup_venv.sh [--force]` |
| Build catkin workspaces | `./build_code.sh [--clean\|--rebuild] [all\|gcopter\|ros-utils]` |
| Preprocess scenes (script runs on host) | `./run_preprocess.sh [--clean]` |
| Collect data | `./run_collect.sh` |
| Manage collected data | `./run_manager.sh [scan\|move\|all\|check <scene>]` |
| Shell into container | `./container_bash.sh` |

- There is no test, lint, or CI setup. Verification is running the scripts above.
- `run_generate.sh` exists, but target generation is actually driven from `collect_dataset.sh` → `collect_scene.sh` → `utils/targets_generator.sh`.
- `build_code.sh --clean` only cleans (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.
- Logs go to `logs/{preprocess,collect,build}/<YYYYmmdd_HHMMSS>/`.

## Architecture

### Two-container hard constraint

| Container | Base | Role |
|---|---|---|
| `zero-foundry:latest` | Ubuntu 20.04 / ROS Noetic | collection, mapping, planning |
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

`build_code.sh` builds two catkin workspaces: `src/planner/GCOPTER/` (what collection uses) and `src/ros_utils/`.

- `src/planner/GCOPTER/` — submodule (`inno` branch), a catkin workspace root. The package mirrors the former `src/planner`: 13 upstream GCOPTER algorithm headers (reformatted), plus 5 collection sources — this is the complete implementation, not a subset.
  - `src/gcopter/src/` — `gcopter_node.cpp` (shell) + `gcopter_fsm.cpp` (`INIT/WAIT_GOAL/PLAN/EXECUTE` FSM, 100 Hz, `.occ` loading, `/uav_actions` + `/waypoint_list` + `/planning/yaw_cmd` subscriptions) + `gcopter_planner.cpp` (`planOnce` for single goals, `planOnceWaypt` for waypoint lists) + `gcopter_optimizer.cpp` (`GcopterWayptS3`: MINCO_S3NU + L-BFGS with hard waypoint constraints) + `gcopter_traj_server.cpp` (command/marker publishing) + `global_planning.cpp` (upstream demo, kept).
  - `src/gcopter/include/` — algorithm headers in the package root (not under `include/gcopter/`); `sfc_gen.hpp` has both `planPath` (RRT\*) and `planPathAStar`; `voxel_map.hpp` has the `computeSurf()` patch so `dilate(0)` still yields a `surf` for SFC.
  - `src/gcopter/include/misc/visualizer.hpp` — upstream demo's visualizer; its includes are rewritten to the package-root layout.
  - `src/utils/` — sim stack: `so3_control`, `so3_quadrotor_simulator`, `quadrotor_msgs`, `uav_utils`, `pose_utils`, `odom_visualization`, `perception_utils`.
  - `src/map_gen/mockamap` — only used by `global_planning.launch`.
  - Targets: `gcopter_node` (collection) and `global_planning` (demo). Both build.
  - Launch: `run_in_collect.launch` (8 args incl. `inflate_radius`) → `include/advanced_param_collect.xml` + `include/simulator.xml`, driven by `scripts/utils/gcopter.sh` (init pose from `temp/task.txt`, `occ_file` from `temp/scene.txt`).
  - Discrete (`point`/`object`, single goal) and continuous (`pattern`/`orbit`, `/waypoint_list`) tasks are both supported. Note the planner rejects the **entire** waypoint list if any single waypoint falls in occupied space.
- `src/planner/SUPER/` — submodule (`inno` branch), the SUPER planner upstream. Catkin workspace root (`src/CMakeLists.txt`) with packages under `src/`: `super_planner`, `mars_uav_sim`, `rog_map`, `mission_planner`. **Not built by `build_code.sh`** — reference code only.
- `src/ros_utils/` — catkin workspace (`build/`, `devel/` are git-ignored). Catkin packages live under `src/ros_utils/src/`: `gspc_publisher` (`/mid360/points`), `ROS-TCP-Endpoint` (Unity bridge). Script nodes (no `package.xml`, run with `python3`) live under `src/ros_utils/scripts/`: `gsplat_renderer` (RGB/depth), `data_collection` (`pub_goal.py`, `pub_yaw.py`, `data_saver.py`). Launched by one script per node under `scripts/utils/` (`gsplat_renderer.sh`, `gspc_publisher.sh`, `goal_sender.sh`, `data_saver.sh`, `rviz.sh`), all from tmux windows in `collect_group.sh`.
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

## Where to read more

- `src/tools/*/README.md` (Chinese) for per-tool behavior and parameters.
- `AGENTS.md` for pipeline conventions and the emoji-prefixed commit style.
- `scripts/config.sh` for every tunable.

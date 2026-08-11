# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A **3DGS (3D Gaussian Splatting) scene + ROS drone data-collection pipeline**. It takes InteriorGS datasets (compressed Gaussian point-cloud indoor scenes), flies a simulated drone through them, and outputs collected trajectories and sensor data.

## Setup & environment

- **Docker**: `src/scripts/install_docker.sh` installs Docker + NVIDIA Container Toolkit.
- **Host venv**: `src/scripts/setup_venv.sh` creates `.venv` (Python 3.10) via `uv`, with numpy/scipy/openai/Pillow.
- **VLM inference**: `.envs/` contains connection templates — `example_api.env` (DashScope cloud API) and `example_ssh.env` (remote vllm via SSH tunnel). Copy to `.envs/vllm.env` and fill in credentials. The `enrich` data_manager command sources this file.

## Module index

- `src/scripts/` — orchestration scripts → see [§ src/scripts](#srcscripts--glue-layer) and individual `utils/*.sh` files.
- `src/ros_ws/planner` — planner workspace (GCOPTER + shared sim stack) → see [§ planner](#srcros_wsplanner--planner-workspace) and `src/ros_ws/planner/README.md`.
- `src/ros_ws/ros_utils` — rendering / point-cloud / bridge / collection nodes → see [§ ros_utils](#srcros_wsros_utils--sensing--io-workspace) and `src/ros_ws/ros_utils/README.md`.
- `src/tools/splat-transform_tools/` — point-cloud processing (preprocessing core) → see `src/tools/splat-transform_tools/README.md`.
- `src/tools/targets_generator/` — flight target generation (includes `utils/` shared module) → see `src/tools/targets_generator/README.md`.
- `src/tools/data_manager/` — collected data management → see `src/tools/data_manager/README.md`.
- `src/tools/gs_metadata_generator/` — semantic metadata / annotation side-pipeline → see `src/tools/gs_metadata_generator/README.md`.
- `src/tools/inference_client/` — cloud API inference client (Qwen-VL via DashScope) → see `src/tools/inference_client/README.md`.

## Four workflow stages (`src/scripts/run_*.sh`)

All entry points source `config.sh` for parameters (dataset paths, scene selection, collection settings).

| Script | Purpose |
|--------|---------|
| `run_build.sh` | Build ROS workspaces inside `gs-collection` container |
| `run_preprocess.sh` | Preprocess 3DGS scenes: decompress → denoise → voxelize → mapping |
| `run_generate.sh` | Generation phase (placeholder — TODO, no actual logic) |
| `run_collect.sh` | Fly the drone and collect data: task groups × executions × targets |

## Two-container architecture (hard constraint — do not merge)

- **`gs-collection:latest`** — ROS Noetic / Ubuntu 20.04 (focal). Collection, mapping, planners.
- **`splat-transform`** — Newer system + GPU. Point-cloud decompress/voxelize only.

**Why two images**: `splat-transform`'s GPU Dawn native modules require `GLIBC_2.32`; Ubuntu 20.04 is locked at 2.31 and cannot be upgraded. This is a physical constraint.

Both images run as the host user to avoid file-permission issues.

## Python environments (independent — do not mix)

- **Preprocessing** (`run_preprocess.sh`) — Host `.venv` (Python 3.10), created by `setup_venv.sh` via `uv`. Contains numpy/scipy/openai/Pillow.
- **Collection/generation** — Inside `gs-collection:latest` container, using `/opt/diffrobot` venv (Python 3.10, torch/gsplat/matplotlib/pandas/tqdm).

## Build commands

```bash
# Build ROS workspaces inside container
cd src/scripts && ./run_build.sh

# ROS workspace build targets (inside container):
#   all          — full planner + ros_utils build
#   gcopter      — GCOPTER only
#   ros-utils    — ros_utils workspace only

# After editing C++ in planner, rebuild inside container:
catkin build gcopter        # GCOPTER
```

## ROS workspaces (two independent catkin workspaces)

### `src/ros_ws/planner/` — Planner workspace

Single unified planner (GCOPTER) covering both discrete and continuous tasks, sharing a simulation stack.

| | Discrete (point/object) | Continuous (pattern) |
|---|---|---|
| **Optimizer** | `GcopterWayptS3` (SFC penalty) | `GcopterWayptS3` (waypoint hard + SFC penalty) |
| **Front-end** | A* grid search | None (straight-line route) |
| **Safe corridor** | SFC (convexCover + shortCut) from global `.occ` | SFC from waypoint straight-line route |
| **Waypoint constraints** | None | Hard (fixed at odd junction indices) |

Output interfaces: `/planning/pos_cmd`, `/traj_done`, `/goal_abandoned`.

Receives: `/uav_actions` (single goal, discrete) or `/waypoint_list` (batch waypoints, continuous).

**Shared simulation loop**: `planner → /planning/pos_cmd → so3_control → so3_quadrotor_simulator → /drone_0_visual_slam/odom`

**Key topics**: `/uav_actions` (target points), `/waypoint_list` (batch waypoints), `/mid360/points` (LiDAR from gspc_publisher), `/drone_0_visual_slam/odom`, `/planning/yaw_cmd` (external yaw for orbit mode).

**File organization**: `gcopter_node.cpp` (main), `gcopter_fsm.cpp` (FSM + callbacks), `gcopter_planner.cpp` (planning dispatch), `gcopter_traj_server.cpp` (execution + visualization), `gcopter_waypt.cpp` (MINCO waypoint optimizer). All under `namespace gcopter`.

### `src/ros_ws/ros_utils/` — Sensing & I/O workspace

The "eyes and hands" layer for collection:

- **`gsplat_renderer`** — Renders RGB images from 3DGS PLY at the drone's pose (gsplat-based, Python). FPV and chase views. Uses **gimbal mode** by default: only yaw follows the drone, roll/pitch are discarded so the horizon stays level (simulates a stabilized camera mount).
- **`gspc_publisher`** — Publishes `/mid360/points` from denoised PLY, with local LiDAR simulation (crops to `max_ray_length` radius around drone). Uses `leafPickFirst` instead of VoxelGrid centroid downsampling to avoid voxel offset.
- **`data_collection`** — `pub_goal.py` (send targets to `/uav_actions`), `pub_yaw.py` (yaw commands to `/planning/yaw_cmd`), `data_saver.py` (save images + trajectory).
- **`ROS-TCP-Endpoint`** — WebSocket bridge to Unity for third-person visualization (`UNITY_ENABLED`).

## `src/tools/` — Independent tools

Each has its own `README.md` with details:

- **`splat-transform_tools`** — Point-cloud decompression, denoising, voxelization (preprocessing core). Runs in `splat-transform` container.
- **`targets_generator`** — Generates flight target points (point, object, orbit, pattern, roaming, tracking, traverse, aerobatic, bypass modes). Shared utilities in `utils.py`. Config in `config/banned_labels.txt` filters unwanted semantic labels.
- **`data_manager`** — Post-collection data management: scan, move, update, organize, index, check, enrich. `enrich` calls `prompts_enricher.py` to rewrite navigation instructions with VLM visual context (requires `.envs/vllm.env`).
- **`gs_metadata_generator`** — Semantic metadata/annotation pipeline (YOLO, SAM2, splat extraction, etc.).
- **`inference_client`** — Cloud API inference client (Qwen-VL via Alibaba DashScope).

## `src/scripts/` — Glue layer

Shell scripts that orchestrate Docker containers, ROS nodes, and Python tools into a pipeline. `config.sh` is the central parameter store. Implementation scripts live in `src/scripts/utils/`.

During collection, each `utils/*.sh` launches one ROS node in parallel:

| Script | Node |
|--------|------|
| `gcopter.sh` | GCOPTER planner |
| `gsplat_renderer.sh` | 3DGS RGB renderer (gimbal mode) |
| `gspc_publisher.sh` | Point-cloud LiDAR publisher |
| `goal_sender.sh` | Target sender → `/uav_actions` |
| `data_saver.sh` | Image + trajectory recorder |
| `tcp.sh` | Unity WebSocket bridge (if `UNITY_ENABLED`) |
| `targets_generator.sh` | Flight target generation |
| `offset.sh` | Generate perturbation file from task.txt |

`collect_dataset.sh` → `collect_scene.sh` → `collect_group.sh` orchestrate the hierarchy (dataset → scene → task group).

## Key parameters (`config.sh`)

- **Basic**: `DATASETS_DIR`, `DATASET_NAME` (default `InteriorGS`), `TARGET_SCENE_NAME`
- **Preprocessing**: `DENOISE_MAX_SIZE` (3.0m), `DENOISE_MIN_OPACITY` (0.1), `DENOISE_SOR_NEIGHBORS` (20), `DENOISE_SOR_STD_RATIO` (2.0)
- **Collection**: `TARGET_TYPE` (point/object/orbit/pattern/roaming/tracking/traverse/aerobatic/bypass), `TASK_GROUPS_NUM` (10), `EXECUTIONS_NUM` (3), `TARGETS_NUM` (5), `MAX_SCENES_NUM` (10), `UNITY_ENABLED`

> `OCC_RESOLUTION` (0.1m) and `INFLATE_RADIUS` (0.3m) are hardcoded in `preprocess.sh`, not config.sh.

## Data flow (collection)

```
targets_generator → /uav_actions → planner → /planning/pos_cmd → simulator → odom
                                                                       ↓
gsplat_renderer ← odom → gspc_publisher → /mid360/points → planner (obstacle avoidance)
      ↓
 data_saver (images + trajectory to disk)
```

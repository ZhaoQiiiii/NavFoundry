# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A **3DGS (3D Gaussian Splatting) scene + ROS drone data-collection pipeline**. It takes InteriorGS datasets (compressed Gaussian point-cloud indoor scenes), flies a simulated drone through them, and outputs collected trajectories and sensor data.

## Module index

- `src/scripts/` — orchestration scripts → see [§ src/scripts](#srcscripts--glue-layer) and individual `utils/*.sh` files.
- `src/ros_ws/planner` — dual-planner workspace (ego-planner-v3 + GCOPTER + shared sim stack) → see [§ planner](#srcros_wsplanner--dual-planner-workspace) and `src/ros_ws/planner/README.md`.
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
| `run_build.sh` | Build Docker images + compile ROS workspaces |
| `run_preprocess.sh` | Preprocess 3DGS scenes: decompress → denoise → voxelize → mapping |
| `run_generate.sh` | Generation phase (placeholder for future torch-based work) |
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
# Build both Docker images
cd src/scripts && ./run_build.sh

# ROS workspace build targets (inside container):
#   all          — full planner + ros_utils build
#   ego-planner  — ego-planner-v3 only
#   gcopter      — GCOPTER only
#   ros-utils    — ros_utils workspace only

# After editing C++ in planner, rebuild inside container:
catkin build ego_planner    # ego-planner-v3
catkin build gcopter        # GCOPTER
```

## ROS workspaces (two independent catkin workspaces)

### `src/ros_ws/planner/` — Dual planner workspace

Two planners with different strategies, sharing a simulation stack. Dispatched by `collect_group.sh` based on `COLLECT_MODE`:

| | ego-planner-v3 | GCOPTER |
|---|---|---|
| **Task type** | Continuous (coupled target sequence) | Discrete (independent targets) |
| **Mapping** | `grid_map` LiDAR raycast, real-time | Pre-built `.occ` voxel map (global) |
| **Front-end** | A* topological search | Informed-RRT* (OMPL) |
| **Safe corridor** | None — soft-constraint penalty | SFC hard constraints (FIRI convex inflation + shortCut) |
| **Back-end** | MINCO + {p,v} anchor-point penalty | MINCO + SFC polytope hard constraints |

Both output identical interfaces: `/planning/pos_cmd`, `/traj_done`, `/goal_abandoned`.

**Shared simulation loop**: `planner → /planning/pos_cmd → so3_control → so3_quadrotor_simulator → /drone_0_visual_slam/odom`

**Key topics**: `/uav_actions` (target points), `/mid360/points` (LiDAR from gspc_publisher), `/drone_0_visual_slam/odom`, `/planning/yaw_cmd` (external yaw for orbit mode).

GCOPTER file organization mimics ego-planner-v3: `gcopter_node.cpp` (main), `gcopter_fsm.cpp` (FSM + callbacks), `gcopter_planner.cpp` (RRT* → SFC → MINCO pipeline), `gcopter_traj_server.cpp` (execution + visualization). All under `namespace gcopter`.

### `src/ros_ws/ros_utils/` — Sensing & I/O workspace

The "eyes and hands" layer for collection:

- **`gsplat_renderer`** — Renders RGB images from 3DGS PLY at the drone's pose (gsplat-based, Python). FPV and chase views.
- **`gspc_publisher`** — Publishes `/mid360/points` from denoised PLY, with local LiDAR simulation (crops to `max_ray_length` radius around drone). Uses `leafPickFirst` instead of VoxelGrid centroid downsampling to avoid voxel offset.
- **`data_collection`** — `pub_goal.py` (send targets to `/uav_actions`), `pub_yaw.py` (yaw commands), `data_saver.py` (save images + trajectory).
- **`ROS-TCP-Endpoint`** — WebSocket bridge to Unity for third-person visualization (`UNITY_ENABLED`).

## `src/tools/` — Independent tools

Each has its own `README.md` with details:

- **`splat-transform_tools`** — Point-cloud decompression, denoising, voxelization (preprocessing core). Runs in `splat-transform` container.
- **`targets_generator`** — Generates flight target points (point, object, orbit, pattern, roaming, tracking, traverse, aerobatic, bypass modes). Shared utilities in `utils.py`.
- **`data_manager`** — Post-collection data management: scan, move, update, organize, index, check.
- **`gs_metadata_generator`** — Semantic metadata/annotation pipeline (YOLO, SAM2, splat extraction, etc.).
- **`inference_client`** — Cloud API inference client (Qwen-VL via Alibaba DashScope).

## `src/scripts/` — Glue layer

Shell scripts that orchestrate Docker containers, ROS nodes, and Python tools into a pipeline. `config.sh` is the central parameter store. Implementation scripts live in `src/scripts/utils/`.

During collection, each `utils/*.sh` launches one ROS node (ego-planner, renderer, gspc_publisher, TCP bridge, etc.) in parallel. The `collect_*` scripts orchestrate task groups and targets.

## Key parameters (`config.sh`)

- **Basic**: `DATASETS_DIR`, `DATASET_NAME`, `TARGET_SCENE_NAME`
- **Preprocessing**: `OCC_RESOLUTION` (0.1m), `INFLATE_RADIUS` (0.3m), `DENOISE_MAX_SIZE` (3.0m)
- **Collection**: `TARGET_TYPE` (point/object/orbit/pattern/roaming/tracking/traverse/aerobatic/bypass), `TASK_GROUPS_NUM`, `EXECUTIONS_NUM`, `TARGETS_NUM`, `MAX_SCENES_NUM`, `UNITY_ENABLED`

## Data flow (collection)

```
targets_generator → /uav_actions → planner → /planning/pos_cmd → simulator → odom
                                                                       ↓
gsplat_renderer ← odom → gspc_publisher → /mid360/points → planner (obstacle avoidance)
      ↓
 data_saver (images + trajectory to disk)
```

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A **3DGS (3D Gaussian Splatting) scene + ROS drone data-collection pipeline**. It takes InteriorGS datasets (compressed Gaussian point-cloud indoor scenes), flies a simulated drone through them, and outputs collected trajectories and sensor data.

## Setup & environment

- **Docker**: `src/scripts/install_docker.sh` installs Docker + NVIDIA Container Toolkit. Images are built from `Dockerfiles/`: `docker build -f Dockerfiles/Dockerfile -t gs-collection:latest .` and `-f Dockerfiles/Dockerfile.splat-transform -t splat-transform .` (or `docker load -i <image>.tar.gz`).
- **Host venv**: `src/scripts/setup_venv.sh` creates `.venv` via `uv` (Tsinghua mirror, uses the host `python3`), with numpy/scipy/openai/Pillow.
- **VLM inference**: `.envs/` contains connection templates — `example_api.env` (DashScope cloud API) and `example_ssh.env` (remote vllm via SSH tunnel). Copy to `.envs/vllm.env` and fill in credentials. The `enrich` data_manager command sources this file.

## Module index

- `src/scripts/` — orchestration scripts → see [§ src/scripts](#srcscripts--glue-layer) and individual `utils/*.sh` files.
- `src/ros_ws/planner` — planner workspace (GCOPTER + shared sim stack) → see [§ planner](#srcros_wsplanner--planner-workspace) and `src/ros_ws/planner/README.md`.
- `src/ros_ws/ros_utils` — rendering / point-cloud / bridge / collection nodes → see [§ ros_utils](#srcros_wsros_utils--sensing--io-workspace) and `src/ros_ws/ros_utils/README.md`.
- `src/tools/splat-transform_tools/` — point-cloud processing (preprocessing core) → see `src/tools/splat-transform_tools/README.md`.
- `src/tools/targets_generator/` — flight target generation (shared utilities in `utils.py`) → see `src/tools/targets_generator/README.md`.
- `src/tools/data_manager/` — collected data management → see `src/tools/data_manager/README.md`.
- `src/tools/gs_metadata_generator/` — semantic metadata / annotation side-pipeline → see `src/tools/gs_metadata_generator/README.md`.
- `src/tools/inference_client/` — cloud API inference client (Qwen-VL via DashScope) → see `src/tools/inference_client/README.md`.

## Workflow stages (`src/scripts/run_*.sh`)

All entry points source `config.sh` for parameters (dataset paths, scene selection, collection settings).

| Script | Purpose |
|--------|---------|
| `run_build.sh` | Build ROS workspaces inside `gs-collection` container (`--clean` / `--rebuild` modes) |
| `run_preprocess.sh` | Preprocess 3DGS scenes: decompress → denoise → voxelize → mapping |
| `run_generate.sh` | Generation phase (placeholder — TODO, no actual logic) |
| `run_collect.sh` | Fly the drone and collect data: task groups × executions × targets |
| `run_manager.sh` | Post-collection data management: `scan \| move \| all \| check [场景名]` (default `all`) |

Container lifecycle: `container_create.sh` (re)starts the `gs-collection-<user>` container (`--net=host`, runs as host user; mounts the project at the fixed container-internal path `/workspace/GS-Collection`, datasets 1:1 at the same absolute path, X11, `~/.ssh`) and `container_bash.sh` opens a shell inside it. Entry-point scripts call `container_create.sh` themselves, so no manual start is needed.

## Two-container architecture (hard constraint — do not merge)

- **`gs-collection:latest`** — ROS Noetic / Ubuntu 20.04 (focal). Collection, mapping, planners.
- **`splat-transform`** — Newer system + GPU. Point-cloud decompress/voxelize only.

**Why two images**: `splat-transform`'s GPU Dawn native modules require `GLIBC_2.32`; Ubuntu 20.04 is locked at 2.31 and cannot be upgraded. This is a physical constraint.

Both images run as the host user to avoid file-permission issues.

## Python environments (independent — do not mix)

- **Preprocessing** (`run_preprocess.sh`) — decompress + voxelize run in one-shot `splat-transform` containers; denoise uses the host `.venv` (numpy/scipy); occ mapping uses host plain `python3`.
- **Collection/generation** — Inside `gs-collection:latest` container, using `/opt/diffrobot` venv (Python 3.10, torch/gsplat/matplotlib/pandas/tqdm).

## Build commands

```bash
# Build ROS workspaces inside container
cd src/scripts && ./run_build.sh

# Clean / rebuild (wipes build, devel, logs, .catkin_tools first):
./run_build.sh --clean
./run_build.sh --rebuild

# ROS workspace build targets (inside container):
#   all          — full planner + ros_utils build
#   gcopter      — GCOPTER only
#   ros-utils    — ros_utils workspace only

# After editing C++ in planner, rebuild inside container:
catkin build gcopter        # GCOPTER
```

Builds use `ccache` automatically when installed. Build logs go to `logs/building/<timestamp>/`.

**Tests**: no test runner exists (no pytest/rostest/gtest/CI). Only ad-hoc scripts: `ros_utils/src/gsplat_renderer/gsplat_renderer_test.py` (offline render sanity, needs the container env) and `tools/gs_metadata_generator/yolo_test.py`.

## ROS workspaces (two independent catkin workspaces)

### `src/ros_ws/planner/` — Planner workspace

> ⚠️ `planner/README.md` is outdated: it still describes ego-planner-v3, which no longer exists. The workspace now contains only GCOPTER (`src/gcopter/`) + shared `utils/`. Trust this file over that README.

Single unified planner (GCOPTER) covering both discrete and continuous tasks, sharing a simulation stack.

| | Discrete (point/object) | Continuous (pattern) |
|---|---|---|
| **Optimizer** | `GcopterWayptS3` (SFC penalty) | `GcopterWayptS3` (waypoint hard + SFC penalty) |
| **Front-end** | A* grid search | Per-segment A* reachability check; straight-line seed route for SFC |
| **Safe corridor** | SFC (`convexCover` only) from global `.occ` | SFC (`convexCover`) from straight-line seed route |
| **Waypoint constraints** | None | Hard (fixed at odd junction indices) |

Output interfaces: `/planning/pos_cmd`, `/traj_done`, `/goal_abandoned`.

Receives: `/uav_actions` (single goal, discrete) or `/waypoint_list` (batch waypoints, continuous).

**Shared simulation loop**: `planner → /planning/pos_cmd → so3_control → so3_quadrotor_simulator → /drone_0_visual_slam/odom`

**Key topics**: `/uav_actions` (single target, discrete), `/waypoint_list` (batch waypoints, continuous), `/drone_0_visual_slam/odom`, `/planning/yaw_cmd` (external yaw for orbit mode). Obstacle avoidance reads the static `.occ` map — the planner does **not** subscribe to `/mid360/points`.

**File organization**: `gcopter_node.cpp` (main), `gcopter_fsm.cpp` (FSM + callbacks), `gcopter_planner.cpp` (planning dispatch), `gcopter_traj_server.cpp` (execution + visualization), `gcopter_optimizer.cpp` (`GcopterWayptS3`, the MINCO waypoint optimizer). All under `namespace gcopter`.

Shared sim packages live in `planner/src/utils/`: `quadrotor_msgs` (custom msgs incl. `PositionCommand`, `PolyTraj`), `so3_control`, `so3_quadrotor_simulator`, `odom_visualization`, `pose_utils`, `perception_utils`, `uav_utils`.

### `src/ros_ws/ros_utils/` — Sensing & I/O workspace

The "eyes and hands" layer for collection:

- **`gsplat_renderer`** — Renders RGB/depth from 3DGS PLY at the drone's pose (gsplat-based, Python). 4 body-fixed cameras (front/back/left/right), 640×480 @ 30 Hz, publishing `/cameraN_gsplat/image/rgb`, `/rgb/compressed`, `/rgb/gray`, `/depth`, `/depth/inv`, `/depth/compressedDepth`, `/depth/point` (PointCloud2). Uses **gimbal mode** by default (launched with `--enable_gimbal`): only yaw follows the drone, roll/pitch are discarded so the horizon stays level (simulates a stabilized camera mount).
- **`gspc_publisher`** — Publishes `/mid360/points` from denoised PLY. Downsampling via `pcl::VoxelGrid` (global leaf 0.05, local leaf 0.15); local LiDAR simulation crops to `lidar_max_range` (5.0 m; spherical by default, optional HFOV/VFOV cone).
- **`data_collection`** — `pub_goal.py` (send targets to `/uav_actions`), `pub_yaw.py` (yaw commands to `/planning/yaw_cmd`), `data_saver.py` (save images + trajectory).
- **`ROS-TCP-Endpoint`** — WebSocket bridge to Unity for third-person visualization (`UNITY_ENABLED`). Catkin package at `ros_ws/ros_utils/src/ROS-TCP-Endpoint/`, launched via `utils/tcp.sh` (`roslaunch ros_tcp_endpoint endpoint.launch`); the Unity side connects to `ws://<host>:10000` (default port in `endpoint.launch`).

> ⚠️ `ros_utils/README.md`'s gspc_publisher section is outdated (describes `leafPickFirst` and `max_ray_length`, which don't exist in the code).

## `src/tools/` — Independent tools

Each has its own `README.md` with details:

- **`splat-transform_tools`** — Point-cloud decompression, denoising, voxelization (preprocessing core). Runs in `splat-transform` container.
- **`targets_generator`** — Generates flight target points. Only `point|object|orbit|pattern` are wired in `main.py`; files for roaming/tracking/traverse/aerobatic/bypass exist but selecting those modes fails argparse. Shared utilities in `utils.py`. Config in `config/banned_labels.txt` filters unwanted semantic labels.
- **`data_manager`** — Post-collection data management: scan, move, update, failed, organize, index, check (interactive GUI QC), enrich. `enrich` calls `prompts_enricher.py` to rewrite navigation instructions with VLM visual context (requires `.envs/vllm.env`).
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
| `rviz.sh` | Rviz visualization |
| `goal_sender.sh` | Target sender → `/uav_actions` |
| `data_saver.sh` | Image + trajectory recorder |
| `tcp.sh` | Unity WebSocket bridge (if `UNITY_ENABLED`) |
| `targets_generator.sh` | Flight target generation |
| `offset.sh` | Generate perturbation file from task.txt |

`collect_dataset.sh` → `collect_scene.sh` → `collect_group.sh` orchestrate the hierarchy (dataset → scene → task group).

## Key parameters (`config.sh`)

- **Basic**: `DATASETS_DIR` (defaults to a user-specific mount, e.g. `/media/wzq/diffrobot1321/Datasets`), `DATASET_NAME` (default `InteriorGS`), `TARGET_SCENE_NAME` (default `"0001_839920"`), `CONTAINER_NAME` (`gs-collection-${SUDO_USER:-$USER}`)
- **Preprocessing**: `DENOISE_MAX_SIZE` (3.0m), `DENOISE_MIN_OPACITY` (0.1), `DENOISE_SOR_NEIGHBORS` (20), `DENOISE_SOR_STD_RATIO` (2.0)
- **Collection**: `TARGET_TYPE` (point/object/orbit/pattern/roaming/tracking/traverse/aerobatic/bypass — ⚠ only the first 4 are implemented in targets_generator; the rest fail argparse), `MAX_SCENES_NUM` (10), `UNITY_ENABLED`

`config.sh` dispatches to a per-type params function (`"${TARGET_TYPE}_params"`), which sets `TASK_GROUPS_NUM` / `EXECUTIONS_NUM` / `TARGETS_NUM`:
- **Discrete tasks** (point/object — targets independent): all three, incl. `TARGETS_NUM`.
- **Continuous tasks** (pattern/orbit/roaming/tracking/traverse/aerobatic/bypass — targets coupled): only `TASK_GROUPS_NUM` + `EXECUTIONS_NUM`; `TARGETS_NUM` is unset.

All of these are validated as positive integers at source time (`config.sh` exits on invalid values).

> `OCC_RESOLUTION` (0.1m) and `INFLATE_RADIUS` (0.3m) are hardcoded in `preprocess.sh`, not config.sh.

## Data flow (collection)

```
targets_generator ──task files──▶ goal_sender ──▶ /uav_actions ──▶ planner ──▶ /planning/pos_cmd ──▶ simulator ──▶ odom
                                                                                                                    │
                                                        gsplat_renderer ◀── odom        gspc_publisher ──▶ /mid360/points (unused — avoidance reads static .occ)
                                                              │
                                                              ▼
                                            data_saver (images + trajectory to disk)
```

## Collection runtime details (`collect_group.sh`)

- Per task group, a tmux session starts `roscore` on a free port from 11311 up (`ROS_MASTER_URI=localhost:<port>`, `ROS_IP=127.0.0.1`), then one tmux window per node. gcopter and gspc_publisher start via `roslaunch`; gsplat_renderer/data_collection run as plain `python3` (not catkin packages).
- `task.txt` format: optional `#C <cx> <cy> <cz>` face-center header; first data line = init pose (yaw = column 6); target lines = `x y z distX distY distZ yaw`. `offset.sh` samples a uniform perturbation from the first target line's dist columns.
- Discrete modes (point/object): per-target cycles with in-place rotation (`pub_yaw.py` → `/planning/yaw_cmd`, yaw mode `LOOK_TARGET`). Continuous modes: one batch `--multi` run to `/waypoint_list` (pattern: `FIX_YAW`, others: `LOOK_FORWARD`).

## Post-collection data flow (`run_manager.sh`)

Collected scenes land in `staging_data/<DATASET_NAME>/<scene>/<TARGET_TYPE>/<group#>/`, with per-scene `scene_plans/` (task files, prompts, floor plans). As each scene finishes (or fails), its name is recorded in `staging_data/<DATASET_NAME>/progress/finished_<TARGET_TYPE>.txt` (or `failed_<TARGET_TYPE>.txt`); `collect_dataset.sh` skips scenes already listed there, so collection is resumable across runs. Validated data moves to `upload_data/<DATASET_NAME>/<scene>/<TARGET_TYPE>/`.

`run_manager.sh [scan|move|all|check [场景名]]` (default `all`) runs data_manager inside the container:

- `scan` — scan `staging_data` for completeness
- `move` — move scenes in the finished file from `staging_data` → `upload_data`
- `all` — `move`, then per scene `enrich` (VLM prompt rewriting) and `index`
- `check [场景名]` — validate collected data in `upload_data` (one scene or all)

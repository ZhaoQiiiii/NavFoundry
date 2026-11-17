# ZeroFoundry

A **3D Gaussian Splatting (3DGS) scene + ROS drone data-collection pipeline**.

It takes compressed Gaussian point-cloud indoor scenes (bullseye on InteriorGS datasets), flies a simulated drone through them, and outputs collected navigation trajectories and multi-view sensor data, ready for downstream vision-language navigation (VLN) / embodied AI tasks.

## Overview

ZeroFoundry is a full pipeline that turns a 3DGS scene into usable robot-navigation data:

1. **Preprocess** — decompress, denoise, and voxelize Gaussian point-cloud scenes; build occupancy maps.
2. **Generate** — produce flight target points (discrete or continuous patterns) from the scene.
3. **Collect** — fly a simulated drone through the scene with a GCOPTER planner and a SO(3) dynamics simulator, while a 3DGS renderer synthesizes RGB/depth and a point-cloud publisher emulates LiDAR.
4. **Manage** — validate, organize, index, and enrich the collected data with VLM-augmented instruction prompts.

## Features

For browser-based RViz interaction on a headless NVIDIA server, see the [WebRTC deployment guide](docs/remote-rviz-webrtc.md) and [compatibility results](docs/remote-desktop-compatibility.md).

- **Two-container architecture** isolating incompatible runtime requirements:
  - `zero-foundry:latest` — ROS Noetic / Ubuntu 20.04 for collection, mapping, and planning.
  - `splat-transform` — GPU point-cloud decompression/voxelization (requires `GLIBC_2.32`).
- **GCOPTER planner** with MINCO waypoint optimization, A* front-end, and SFC (safe flight corridor) generation, supporting both discrete (point/object) and continuous (pattern/orbit) tasks.
- **3DGS rendering at the drone pose** — 4 body-fixed cameras (front/back/left/right) at 640×480 @ 30 Hz, with a gimbal-stabilized mode for level horizons.
- **Simulated LiDAR** from denoised PLY via PCL voxel-grid downsampling.
- **Resumable collection** — finished/failed scenes are tracked so runs can be interrupted and resumed.
- **VLM enrichment** — optional Qwen-VL (DashScope cloud or remote vLLM via SSH) to rewrite navigation instructions with visual context.

## Architecture

| Container | Base | Role |
|-----------|------|------|
| `zero-foundry:latest` | Ubuntu 20.04 (focal) / ROS Noetic | Collection, mapping, planners |
| `splat-transform` | Newer + GPU | Point-cloud decompress / voxelize only |

> **Why two images**: `splat-transform`'s GPU Dawn native modules require `GLIBC_2.32`, while Ubuntu 20.04 is locked to `GLIBC_2.31`. Both images run as the host user to avoid file-permission issues.

## Directory Structure

```
ZeroFoundry/
├── docker/                    # zero-foundry & splat-transform images
├── .envs/                     # VLM connection templates (api / ssh)
├── scripts/                   # Orchestration glue (run_*.sh, config.sh, utils/*.sh)
├── src/
│   ├── planner/               # Submodules: GCOPTER (catkin ws) + SUPER
│   ├── ros_utils/             # Rendering / point-cloud / bridge / collection nodes
│   └── tools/
│       ├── splat-transform_tools/   # Decompress / denoise / voxelize
│       ├── targets_generator/      # Flight target generation
│       ├── data_manager/           # Collected-data management & enrichment
│       ├── gs_metadata_generator/  # Semantic metadata / annotation pipeline
│       └── inference_client/       # Qwen-VL cloud inference client
└── LICENSE
```

## Get the Code

```bash
git clone https://github.com/ZhaoQiiiii/ZeroFoundry.git
cd ZeroFoundry

# src/planner/GCOPTER and src/planner/SUPER are submodules, both tracking the `inno` branch
git submodule update --init
```

Or clone everything in one shot:

```bash
git clone --recursive https://github.com/ZhaoQiiiii/ZeroFoundry.git
```

> None of the submodules carries nested submodules, so `--recursive` is optional. Re-run `git submodule update --init` after pulling a change that bumps a submodule pointer. Both entries declare `branch = inno` in `.gitmodules`; use `git submodule update --init --remote` to follow the newest `inno` tip instead of the recorded commit.

## Prerequisites

- Docker + NVIDIA Container Toolkit (installed via `scripts/install_docker.sh`).
- Host Python 3 with `uv` (for the host `.venv`).
- (Optional) DashScope API key or a remote vLLM server for `enrich`.

## Setup

```bash
# 1. Install Docker + NVIDIA Container Toolkit
./scripts/install_docker.sh

# 2. Build the Docker images (zero-foundry:latest + splat-transform:latest)
./scripts/build_image.sh          # base | splat-transform | all, --force to rebuild

# 3. Create the host virtualenv (numpy / scipy / openai / Pillow)
cd scripts && ./setup_venv.sh

# 4. (Optional) Configure VLM inference for data enrichment
cp .envs/example_api.env .envs/vllm.env   # cloud API, or
cp .envs/example_ssh.env .envs/vllm.env   # remote vLLM via SSH tunnel
# then edit .envs/vllm.env with your credentials
```

## Usage

All entry-point scripts source [`config.sh`](file:///home/wzq/workspace/ZeroFoundry/scripts/config.sh) for parameters. Run from `scripts/`:

```bash
cd scripts

# Build the ROS workspaces inside the container
./build_code.sh                  # or --clean / --rebuild

# Preprocess 3DGS scenes (decompress → denoise → voxelize → occupancy map)
./run_preprocess.sh

# Collect data (task groups × executions × targets)
./run_collect.sh

# Post-collection management: scan | move | all | check [场景名]
./run_manager.sh                # default: all
```

Container lifecycle is handled automatically by `container_create.sh` / `container_bash.sh` — no manual container start required.

### The collection data flow

```
targets_generator ──task files──▶ goal_sender ──▶ /uav_actions ──▶ planner ──▶ /planning/pos_cmd ──▶ simulator ──▶ odom
                                                                                                      │
                                          gsplat_renderer ◀── odom          gspc_publisher ──▶ /mid360/points
                                                │
                                                ▼
                                      data_saver (images + trajectory to disk)
```

## Target Types

Configured via `TARGET_TYPE` in `config.sh`. Discrete tasks have independent targets; continuous tasks have coupled targets forming a single maneuver.

| `TARGET_TYPE` | Kind | Targets |
|---------------|------|---------|
| `point` | Discrete | `TASK_GROUPS_NUM` × `EXECUTIONS_NUM` × `TARGETS_NUM` |
| `object` | Discrete | `TASK_GROUPS_NUM` × `EXECUTIONS_NUM` × `TARGETS_NUM` |
| `pattern` / `orbit` | Continuous | `TASK_GROUPS_NUM` × `EXECUTIONS_NUM` |

> ⚠ Only `point`, `object`, `orbit`, and `pattern` are currently wired into `targets_generator`. The other listed modes (`roaming`/`tracking`/`traverse`/`aerobatic`/`bypass`) exist as stubs and will fail argument parsing.

## ROS Workspaces

### `src/planner/GCOPTER/` — Planner workspace

A unified GCOPTER planner covering both discrete and continuous tasks:

- **Optimizer**: `GcopterWayptS3` (MINCO waypoint optimization).
- **Front-end**: A* grid search (discrete) or per-segment reachability + straight-line SFC seed (continuous).
- **Safe corridor**: SFC (`convexCover`) from the static occupancy map.
- **Simulation loop**: `planner → /planning/pos_cmd → so3_control → so3_quadrotor_simulator → odom`.

### `ros_utils/` — Sensing & I/O workspace

- **`gsplat_renderer`** — RGB/depth synthesis from 3DGS PLY at the drone pose (gimbal-stabilized by default).
- **`gspc_publisher`** — publishes `/mid360/points` from the denoised PLY (PCL voxel downsampling).
- **`data_collection`** — target/yaw senders + `data_saver.py`.
- **`ROS-TCP-Endpoint`** — WebSocket bridge to Unity for third-person visualization (`UNITY_ENABLED`).

## Configuration

Key parameters in [`config.sh`](file:///home/wzq/workspace/ZeroFoundry/scripts/config.sh):

| Parameter | Description | Default |
|-----------|-------------|---------|
| `DATASETS_DIR` | Root directory for datasets | `/media/wzq/diffrobot1321/Datasets` |
| `DATASET_NAME` | Dataset name | `InteriorGS` |
| `TARGET_SCENE_NAME` | Target scene (empty = all scenes) | `0001_839920` |
| `TARGET_TYPE` | Target-point type | `object` |
| `DENOISE_*` | Denoising thresholds (max size, min opacity, SOR) | — |
| `UNITY_ENABLED` | Unity third-person visualization | `True` |
| `MAX_SCENES_NUM` | Max scenes per run | `10` |

## Data Output

- Collected scenes land in `data/staging/<DATASET_NAME>/<scene>/<TARGET_TYPE>/<group#>/`.
- On completion (or failure), scene names are recorded in `data/staging/<DATASET_NAME>/progress/{finished,failed}_<TARGET_TYPE>.txt`, making collection resumable.
- Validated data moves to `data/ready/<DATASET_NAME>/<scene>/<TARGET_TYPE>/`.

## License

[MIT](LICENSE) © 2026 inno

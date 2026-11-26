# ZeroFoundry

A 3D Gaussian Splatting indoor-scene → simulated drone flight → navigation-trajectory and forward-view RGB/depth data pipeline for VLN / embodied AI. The `splat-transform` image decompresses and voxelizes Gaussian point clouds, `gsplat-render` (RoboKit) renders per-pose RGB/depth, while `zero-foundry:latest` (ROS Noetic) runs target generation, GCOPTER planning, SO(3) simulation and data collection. Entry scripts under `scripts/` orchestrate the four stages — preprocess → generate → collect → manage — and both planners live under `runtime/planner/` as catkin workspaces.

## Installation

Requires Docker with the NVIDIA Container Toolkit; the host virtualenv is built with `uv`, which `setup_venv.sh` installs if missing.

### Reproduce

```bash
git clone --recurse-submodules https://github.com/ZhaoQiiiii/ZeroFoundry.git
cd ZeroFoundry

bash scripts/utils/setup_venv.sh   # host .venv
bash scripts/build_docker.sh       # Docker images
bash scripts/build.sh              # catkin workspaces
```

Update:

```bash
git pull --ff-only
git submodule update --init --recursive
```

### Development

```bash
git clone --recurse-submodules https://github.com/ZhaoQiiiii/ZeroFoundry.git
cd ZeroFoundry

git -C runtime/planner/SUPER   switch master

bash scripts/utils/setup_venv.sh
bash scripts/build_docker.sh
bash scripts/build.sh
```

Update:

```bash
git pull --ff-only
git submodule foreach --recursive 'git fetch --prune && git pull --ff-only'
```

## Usage

```bash
cd scripts

bash build.sh                       # catkin: all | super | ros-utils [--clean | --rebuild]
bash build_docker.sh                # base | splat-transform | all [--force] [--no-proxy]
bash utils/setup_venv.sh            # host .venv [--force]

bash run_preprocess.sh [--clean]    # 3dgs_compressed.ply → 3dgs.ply → voxels + .occ
bash run_collect.sh                 # task groups × executions × targets
bash run_manager.sh                 # scan | move | all | check [scene]

bash utils/container_bash.sh
```

Collection loop:

```text
goal_sender → /goal_pos → SUPER fsm_node (ROG-Map + A* + MINCO) → /super/planner/pos_cmd
            → perfect_drone (kinematic + marsim LiDAR) → /super/sim/lidar_slam/odom + /super/sim/cloud_registered
gsplat_render (RoboKit, at odom) → /gsplat_render/camera0/{color,depth}/image → data_saver → images/ + data.csv
```

## Structure

```text
ZeroFoundry/
├── docker/                     # zero-foundry and splat-transform image definitions
├── scripts/
│   ├── build.sh                # catkin build in container (all | super | ros-utils)
│   ├── build_docker.sh         # images: Dockerfile.base + Dockerfile.splat-transform
│   ├── config.sh               # single source of parameters
│   ├── run_*.sh                # preprocess / collect / manager entrypoints
│   ├── runtime/                # per-node launchers (run_super, run_gsplat_render, run_data_saver, ...)
│   └── utils/                  # container, build, and collection internals
├── runtime/
│   ├── planner/
│   │   ├── SUPER/              # active planner + sim; catkin workspace (submodule)
│   │   └── GCOPTER/            # deprecated, no longer referenced by collection
│   ├── ros_utils/              # catkin workspace: gspc_publisher, ROS-TCP-Endpoint, script nodes
│   └── tools/
│       ├── splat-transform_tools/  # decompress / denoise / voxelize / occupancy
│       ├── targets_generator/      # flight target generation
│       ├── data_manager/           # scan / move / index / VLM enrichment
│       ├── gs_metadata_generator/  # semantic metadata and annotation pipeline
│       ├── inference_client/       # Qwen-VL client library (no CLI)
│       └── RoboKit/                # annotation/editor toolkit + GsplatRender (submodule)
├── .envs/                      # VLM connection templates (api / ssh)
├── scenes/                     # gitignored scene assets (default $DATASETS_DIR)
├── data/, temp/, logs/         # gitignored runtime output
└── LICENSE
```

## Submodules

| Submodule | Remote | Tracking branch |
|---|---|---|
| `runtime/planner/GCOPTER` | `https://github.com/ZhaoQiiiii/GCOPTER.git` | `inno` |
| `runtime/planner/SUPER` | `https://github.com/ZhaoQiiiii/SUPER.git` | `master` |
| `runtime/tools/RoboKit` | `https://github.com/ZhaoQiiiii/RoboKit.git` | `main` |


## License

[MIT](LICENSE) © 2026 inno

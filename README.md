# ZeroFoundry

A 3D Gaussian Splatting indoor-scene → simulated drone flight → navigation-trajectory and forward-view RGB/depth data pipeline for VLN / embodied AI. The `splat-transform` image decompresses and voxelizes Gaussian point clouds, while `zero-foundry:latest` (Ubuntu 20.04 / ROS Noetic + CUDA 12.8.1) runs target generation, SUPER planning, SO(3) simulation, data collection, and the RoboKit GsplatRender / LidarRender / RerunBridge tools copied in at build time. Entry scripts under `scripts/` orchestrate the four stages — preprocess → generate → collect → manage — and the planner lives under `runtime/planner/` as a catkin workspace.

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

bash build.sh                       # catkin: all | super [--clean | --rebuild]
bash build_docker.sh                # base | splat-transform | all [--force] [--no-proxy]
                                    # base 会先用 runtime/RoboKit 构建 robokit:latest
bash utils/setup_venv.sh            # host .venv [--force]

bash run_preprocess.sh [--clean]    # 3dgs_compressed.ply → 3dgs.ply → voxels + .occ
bash run_collect.sh                 # task groups × executions × targets
bash run_manager.sh                 # scan | move | all | check [scene]

bash utils/container.sh enter
```

Collection loop:

```text
goal_sender → /goal_pos → SUPER fsm_node (ROG-Map + A* + MINCO) → /super/planner/pos_cmd
            → perfect_drone (kinematic) → /super/sim/lidar_slam/odom
            → lidar_render (RoboKit, at odom) → /super/sim/cloud_registered (+ /super/sim/global_pc)
gsplat_render (RoboKit, at odom) → /gsplat_render/camera0/{color,depth}/image → data_saver → images/ + data.csv
```

采集期间只有一个 `zero-foundry-<user>` 容器：两个渲染器和全部 ROS 节点都在同一个容器里运行，容器不再挂载宿主 Docker socket。

可选 RerunBridge 也随镜像提供，可从同一容器内独立启动：

```bash
docker exec zero-foundry-<user> /opt/robokit/docker/entrypoint.sh rerun
```

它需要运行中的 ROS Master 和配置的 topic，参数见 `runtime/RoboKit/tools/RerunBridge/README.md`。

## Structure

```text
ZeroFoundry/
├── docker/                     # zero-foundry and splat-transform image definitions
├── scripts/
│   ├── build.sh                # catkin build in container (all | super)
│   ├── build_docker.sh         # images: robokit + Dockerfile.base + splat-transform
│   ├── config.sh               # single source of parameters
│   ├── run_*.sh                # preprocess / collect / manager entrypoints
│   ├── runtime/                # per-node launchers (run_super, run_gsplat_render, run_data_saver, ...)
│   └── utils/                  # container, build, and collection internals
├── runtime/
│   ├── planner/
│   │   └── SUPER/              # active planner + sim; catkin workspace (submodule)
│   ├── data_collection/        # goal/yaw senders + data_saver (plain python3)
│   ├── RoboKit/                # renderer sources + 3D toolbox (submodule, build-time source)
│   └── tools/
│       ├── splat-transform_tools/  # decompress / denoise / voxelize / occupancy
│       ├── targets_generator/      # flight target generation
│       ├── data_manager/           # scan / move / index / VLM enrichment
│       ├── gs_metadata_generator/  # semantic metadata and annotation pipeline
│       └── inference_client/       # Qwen-VL client library (no CLI)
├── .envs/                      # VLM connection templates (api / ssh)
├── scenes/                     # gitignored scene assets (default $DATASETS_DIR)
├── data/, temp/, logs/         # gitignored runtime output
└── LICENSE
```

## Submodules

| Submodule | Remote | Tracking branch |
|---|---|---|
| `runtime/planner/SUPER` | `https://github.com/ZhaoQiiiii/SUPER.git` | `master` |
| `runtime/RoboKit` | `https://github.com/ZhaoQiiiii/RoboKit.git` | `main` |


## License

[MIT](LICENSE) © 2026 inno

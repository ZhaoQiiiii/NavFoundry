# ZeroFoundry

A 3D Gaussian Splatting indoor-scene → simulated drone flight → navigation-trajectory and forward-view RGB/depth data pipeline for VLN / embodied AI. The `splat-transform` image decompresses and voxelizes Gaussian point clouds, while `zero-foundry:latest` (Ubuntu 20.04 / ROS Noetic + CUDA 12.8.1) runs target generation, SUPER planning, SO(3) simulation, data collection, and the RoboKit GsplatRender / LidarRender / RerunBridge tools copied in at build time. Entry scripts under `scripts/` orchestrate the four stages — preprocess → generate → collect → manage — and the planner is vendored under `runtime/SUPER/` as a catkin workspace.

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
bash run_collect.sh [--force]       # task groups × executions × targets; --force stops a live run first
bash run_collect_batch.sh [--batch-id ID] [--concurrency auto|N]   # concurrent scene attempts + batch manifest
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

### Batch collection (single host)

`scripts/run_collect_batch.sh` runs multiple scene attempts concurrently. Each attempt is one
one-shot `zero-foundry:latest` container (`container.sh create-attempt` → `scripts/batch/attempt_entry.sh`)
with bridge networking, a per-attempt work directory, and an explicit GPU UUID. The host scheduler
(`runtime/tools/batch_collection/scheduler.py`) freezes each scene plan, validates every group's
RGB/depth/pose/video artifacts, commits group manifests, and freezes `manifests/batch-v1.json`.
State lives in `data/collection_batches/<batch_id>/`; rerunning with the same `--batch-id` resumes
unfinished groups. `--concurrency auto` is 1 in the first version; `--concurrency N` runs N attempts.
The interactive `run_collect.sh` path is unchanged.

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
│   ├── SUPER/                  # active planner + sim; vendored catkin workspace
│   ├── data_collection/        # goal/yaw senders + data_saver (plain python3)
│   ├── RoboKit/                # renderer sources + 3D toolbox (submodule, build-time source)
│   └── tools/
│       ├── splat-transform_tools/  # decompress / denoise / voxelize / occupancy
│       ├── targets_generator/      # flight target generation
│       ├── batch_collection/        # host scheduler, scene plans, group/batch manifests
│       ├── data_manager/           # scan / move / index / VLM enrichment
│       ├── gs_metadata_generator/  # semantic metadata and annotation pipeline
│       └── inference_client/       # Qwen-VL client library (no CLI)
├── .envs/                      # VLM connection templates (api / ssh)
├── scenes/                     # gitignored scene assets (default $DATASETS_DIR)
├── data/, temp/, logs/         # gitignored runtime output
└── LICENSE
```

## Submodules

`runtime/SUPER/` is vendored and tracked directly by this repository. The only remaining submodule is:

| Submodule | Remote | Tracking branch |
|---|---|---|
| `runtime/RoboKit` | `https://github.com/ZhaoQiiiii/RoboKit.git` | `main` |


## License

[MIT](LICENSE) © 2026 inno

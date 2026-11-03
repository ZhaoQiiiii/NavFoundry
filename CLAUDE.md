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
| Build images (from repo root) | `docker build -f Dockerfiles/Dockerfile.base -t diff-foundry:latest .`<br>`docker build -f Dockerfiles/Dockerfile.splat-transform -t splat-transform .` |
| Create host `.venv` (numpy/scipy/openai/Pillow) | `./setup_venv.sh [--force]` |
| Build catkin workspaces | `./run_build.sh [--clean\|--rebuild] [all\|gcopter\|ros-utils]` |
| Preprocess scenes (script runs on host) | `./run_preprocess.sh [--clean]` |
| Collect data | `./run_collect.sh` |
| Manage collected data | `./run_manager.sh [scan\|move\|all\|check <scene>]` |
| Shell into container | `./container_bash.sh` |

- There is no test, lint, or CI setup. Verification is running the scripts above.
- `run_generate.sh` is a TODO stub.
- `run_build.sh --clean` only cleans (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.
- Logs go to `logs/{preprocessing,collection,building}/<YYYYmmdd_HHMMSS>/`.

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

2. **Generate targets** — `src/tools/targets_generator/main.py` (invoked through `utils/targets_generator.sh`) reads `<scene>/labels.json` and the `.occ` maps, then writes `all_tasks.txt`, `prompts.txt`, `floor_plan_*.png/pickle` into `src/temp/collect_data/scene_plans/`. Only `point`, `object`, `orbit`, `pattern` are registered in `argparse`/`FACTORY`; the other `TARGET_TYPE` mode files are unreachable stubs. `labels.json` comes from the dataset, not from preprocessing.

3. **Collect** — `collect_dataset.sh` iterates scenes → `collect_scene.sh` iterates task groups → `collect_group.sh` runs one execution in tmux windows (`ROS-Core`, `GCOPTER`, `Gsplat-Renderer`, `GSPC-Publiser`, `Rviz`, `Goal Sender`, `Data Saver`). Live loop:
   ```
   goal_sender → /uav_actions → gcopter (A* + SFC + MINCO) → /planning/pos_cmd
                → so3_control → so3_quadrotor_simulator → /drone_0_visual_slam/odom
   gsplat_renderer (at odom) → /camera{0..3}_gsplat/image/{rgb,depth} → data_saver → images/ + data.csv
   ```
   Cameras: `camera0` front, `camera1` back, `camera2` left, `camera3` right (640×480 @ 30 Hz, gimbal-stabilized by default). `gspc_publisher` publishes `/mid360/points` from the denoised PLY. The planner does **not** subscribe to it; obstacle avoidance uses the static inflated `.occ`.

4. **Manage** — `run_manager.sh` → `scripts/utils/data_manager.sh` → `src/tools/data_manager/*`: `move` validated scenes to `data/ready/`, `enrich` prompts with a VLM, `index`, `check` (interactive GUI trajectory QC, run manually).

### ROS workspaces

- `src/ros_ws/planner/` — GCOPTER. Entry `gcopter/src/gcopter_node.cpp`, FSM `gcopter_fsm.cpp`, optimizer `gcopter_optimizer.cpp`, launch `gcopter/launch/run_in_collect.launch`; shared sim stack under `planner/src/utils/` (`so3_control`, `so3_quadrotor_simulator`, `quadrotor_msgs`, ...).
- `src/ros_ws/ros_utils/` — `gsplat_renderer` (RGB/depth), `gspc_publisher` (`/mid360/points`), `data_collection` (`pub_goal.py`, `pub_yaw.py`, `data_saver.py`), `ROS-TCP-Endpoint` (Unity bridge).
- Other key topics: `/waypoint_list`, `/planning/yaw_cmd`, `/traj_done`, `/goal_adjusted`, `/target_reached`.

### Python environments — do not mix

| Environment | Used for |
|---|---|
| Host `.venv` | `gs_denoise.py` only |
| Host system `python3` | `voxel_octree.py` |
| Container `/opt/diffrobot` (Py 3.10) | collection, `targets_generator`, `data_manager` |
| `splat-transform` container | decompress / voxelize |
| `inference_client` (library, no CLI) | imported by `data_manager/prompts_enricher.py`, runs under `/opt/diffrobot` python3 |

### Configuration

`scripts/config.sh` is the single parameter source. It exports everything and dispatches `${TARGET_TYPE}_params`; adding a `TARGET_TYPE` requires a matching function or sourcing aborts. `TARGET_SCENE_NAME=""` means all scenes (the default is one scene, so an unmatched name is a no-op). `DATASETS_DIR` points at an external drive; `container_create.sh` mounts it only if the directory exists, otherwise warns and skips.

### Data layout and resumability

```
data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group>/<execution>/<target>/
data/ready/<DATASET>/<scene>/<TARGET_TYPE>/
data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt
```

Scenes listed in `finished_*` or `failed_*` are skipped; partially collected scenes resume from the highest existing group number. `collect_dataset.sh` exit codes: 0 ok, 1 partial, 2 all groups failed, 3 planner crash, 4 target-generation fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (the 3/4 handlers have `record_failed_scene` commented out), so those scenes are retried. `src/temp/` is wiped at the start of every scene and is the hand-off between `collect_scene.sh`, `gcopter.sh`, `offset.sh`, and `goal_sender.sh` (`task.txt`, `scene.txt`, `offset.txt`).

## Verified inconsistencies

- `UNITY_ENABLED=True` makes `collect_group.sh:167` invoke `scripts/utils/ros_bridge.sh`, which does not exist; the actual bridge launcher is `scripts/utils/tcp.sh` (`ros_tcp_endpoint/endpoint.launch`).
- `.envs/example_*.env` set `CONNECTION_MODE`, but `scripts/utils/data_manager.sh enrich` reads `MODE` (default `ssh`). An api env without `MODE` attempts an SSH tunnel.
- `README.md`'s build command references `Dockerfiles/Dockerfile`; the actual file is `Dockerfiles/Dockerfile.base`.

## Where to read more

- `src/tools/*/README.md` (Chinese) for per-tool behavior and parameters.
- `AGENTS.md` for pipeline conventions and the emoji-prefixed commit style.
- `scripts/config.sh` for every tunable.

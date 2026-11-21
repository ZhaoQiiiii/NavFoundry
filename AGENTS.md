# AGENTS.md

3D Gaussian Splatting scene + ROS drone data-collection pipeline. Turns compressed 3DGS indoor scenes into drone navigation trajectories and multi-view sensor data for VLN / embodied AI.

## Run everything in Docker

All real work happens inside the `zero-foundry:latest` container. Entry scripts auto-create/attach the container via `utils/container_create.sh` — don't run ROS nodes, catkin, or the tools on the host directly. It refuses to recreate the container while the `zero-foundry` tmux session (the collection run) is alive, or when the base image is missing. Host is only used for `.venv` preprocessing steps (see below).

Run everything below from `scripts/` (all entry scripts source `config.sh` first):

```bash
./install_docker.sh            # one-time: Docker + NVIDIA toolkit
./build.sh                     # one-shot: .venv + images + catkin build
./utils/build_image.sh         # zero-foundry:latest + splat-transform:latest, skips existing (--force rebuilds, --no-proxy skips proxy)
./utils/setup_venv.sh          # host .venv (numpy/scipy/openai/Pillow)
./utils/build_code.sh [--clean|--rebuild] [all|gcopter|ros-utils]   # catkin build in container
./run_preprocess.sh [--clean]
./run_collect.sh
./run_manager.sh [scan|move|all|check <scene>]               # default all
./utils/container_bash.sh      # shell into the container
```

There is **no test, lint, or CI setup** — verification is running the scripts above. `run_generate.sh` is a stub (TODO).

## Two-container hard constraint

- `zero-foundry:latest` (Ubuntu 20.04 / ROS Noetic) does collection, mapping, planning.
- `splat-transform` does GPU point-cloud decompress/voxelize only (its module needs `GLIBC_2.32`; focal is locked to 2.31). **Do not merge the images.**

## Python environments are split — do not mix

- Host `.venv` (root, numpy/scipy/openai/Pillow): `run_preprocess.sh` uses it only for denoise (`gs_denoise.py`, via `.venv/bin/python`). Its occupancy step (`voxel_octree.py`) runs with host system `python3`, **not** `.venv`.
- In-container `/opt/diffrobot` venv (Python 3.10, torch/gsplat/pandas/...): used for collection, targets generation, and data management. `run_collect.sh`/`run_manager.sh` activate it explicitly.
- `decompress.sh` / `voxelize.sh` run in `splat-transform` with `--user` + GPU, invoked from `preprocess.sh`.
- `inference_client` is a library (no CLI), imported by `data_manager`'s `prompts_enricher.py`, which runs under the container's `python3` (`/opt/diffrobot`), not the host `.venv`.

## Config hub

`scripts/config.sh` is the single parameter source, exported via `export`, dispatched per task by a `${TARGET_TYPE}_params` function. Adding a `TARGET_TYPE` requires a matching function or config sourcing aborts.

- Only `point`, `object`, `pattern`, `orbit` are wired into `targets_generator`. `roaming`/`tracking`/`traverse`/`aerobatic`/`bypass` have `_params` stubs but no generator mode — they fail argument parsing.
- `TARGET_SCENE_NAME=""` means all scenes; `TARGET_SCENE_NAME` defaults to one scene, so expect a no-op run if it doesn't match the dataset.
- `DATASETS_DIR` in config points at an external drive; `container_create.sh` only mounts it if the dir exists (else prints a warning and skips).

## Preprocess / planning quirks

- Preprocess produces two `.occ` maps sharing origin/dims/resolution: `3dgs.occ` (raw) and `3dgs_inflated.occ` (pre-dilated). gcopter and `targets_generator` **both read the inflated one** — keep them consistent. `utils/preprocess.sh:139` hardcodes `--resolution 0.1 --inflate-radius 0.3`; there is no `INFLATE_RADIUS` knob in `config.sh`.
- Planner does **not** subscribe to `/mid360/points`; obstacle avoidance uses the static inflated `.occ`.

## Layout

- `scripts/` — orchestration. `config.sh` (params), `run_*.sh` (entry points), `utils/*.sh` (pipeline/tooling: `collect_scene.sh`, `collect_group.sh`, `splat-transform_tools.sh`, ...), `runtime/*.sh` (per-node launch: `gcopter.sh`, `gsplat_renderer.sh`, `goal_sender.sh`, ...).
- `src/planner/GCOPTER/` — **the workspace collection uses** (submodule, `inno` branch): a catkin workspace with `src/gcopter` (collection node: A\* front-end, `GcopterWayptS3` MINCO optimizer, `/waypoint_list` for continuous tasks, FOV markers), `src/utils/` (sim stack: `so3_control`, `so3_quadrotor_simulator`, `quadrotor_msgs`, ...) and `src/map_gen` (`mockamap`, used only by the upstream demo). Both `gcopter_node` (collection) and `global_planning` (upstream demo) targets build. Supports both discrete (`point`/`object`) and continuous (`pattern`/`orbit`) tasks.
- `src/planner/SUPER/` — submodule (`inno` branch), the SUPER planner upstream. Catkin workspace root (`src/CMakeLists.txt`) with packages under `src/`: `super_planner`, `mars_uav_sim`, `rog_map`, `mission_planner`. **Not built by `build_code.sh`** — reference code only.
- `src/ros_utils/` — catkin workspace. Packages under `src/ros_utils/src/`: `gspc_publisher` (`/mid360/points` from denoised PLY), `ROS-TCP-Endpoint` (Unity bridge, `UNITY_ENABLED`). Plain `python3` script nodes under `src/ros_utils/scripts/`: `gsplat_renderer` (RGB/depth from PLY), `data_collection` (goal/yaw senders + `data_saver.py`).
- `src/tools/` — standalone: `splat-transform_tools`, `targets_generator`, `data_manager`, `inference_client` (library, no CLI), `gs_metadata_generator` (independent annotation side-branch, not on the main path).
- Key topics: `/uav_actions`, `/waypoint_list`, `/planning/pos_cmd`, `/drone_0_visual_slam/odom`.

## Data & resumability

- `data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group#>/`; validated data moves to `data/ready/...`.
- Progress tracked in `data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt`; collection skips finished/failed/partially-done scenes and resumes.
- `collect_dataset.sh` exit codes are meaningful: 0 ok, 1 partial, 2 all-groups-failed, 3 planner crash, 4 target-gen fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (handlers 3/4 have `record_failed_scene` commented out), so those scenes get retried.
- Git-ignored artifacts: `temp/`, `datasets/`, `data/`, `logs/`, `build/`, `devel/`, `.catkin_tools/`, `.venv/`. Don't commit or expand them.

## Conventions

- Shell comments are in Chinese; Python tool docs in `src/tools/*/README.md` are Chinese and worth reading before editing a tool.
- Commit messages are emoji-prefixed conventional commits (`✨ feat:`, `🐛 fix:`, `🎨 style:`, `🔧 chore:`). Active work is on feature branches (e.g. `gcopter-super`), not `main`.
- `.envs/vllm.env` holds credentials and is git-ignored; only `example_*.env` templates are tracked. Never commit secrets.
- `data_manager.sh enrich` reads `.envs/vllm.env`: `MODE=ssh` opens an SSH tunnel to a self-hosted vLLM, `MODE=api` calls the cloud endpoint directly. A missing env file silently skips enrichment.
- `build_code.sh --clean` cleans only (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.

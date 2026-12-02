# AGENTS.md

3D Gaussian Splatting scene + ROS drone data-collection pipeline. Turns compressed 3DGS indoor scenes into drone navigation trajectories and multi-view sensor data for VLN / embodied AI.

## Run everything in Docker

All real work happens inside the `zero-foundry:latest` container. Entry scripts create/enter the container via `utils/container.sh` (`create` / `enter`) — don't run ROS nodes, catkin, or the tools on the host directly. `--recreate` refuses while a collection is alive (`collect_session.sh is-running` or a non-`Idle` `zero-foundry` tmux window) or when the base image is missing; stale tmux/state leftovers are cleaned automatically, and `--force` stops a live collection first. Host is only used for `.venv` preprocessing steps (see below).

Run everything below from `scripts/` (all entry scripts source `config.sh` first):

```bash
./install_docker.sh            # one-time: Docker + NVIDIA toolkit
./build_docker.sh              # zero-foundry:latest + splat-transform:latest (base builds robokit:latest first), skips existing (--force rebuilds, --no-proxy skips proxy)
./utils/setup_venv.sh          # host .venv (numpy/scipy/openai/Pillow/plyfile)
./build.sh [--clean|--rebuild] [all|super]   # catkin build in container
./run_preprocess.sh [--clean]
./run_collect.sh [--force]     # --force stops a running collection before recreating
./run_manager.sh [scan|move|all|check <scene>]               # default all
./utils/container.sh enter     # shell into the container
```

There is **no test, lint, or CI setup** — verification is running the scripts above. `run_generate.sh` is a stub (TODO).

## Containers

- `zero-foundry:latest` (Ubuntu 20.04 / ROS Noetic + CUDA 12.8.1) does collection, mapping, planning and both RoboKit renders. Batch attempts run one one-shot container per scene attempt (bridge network, per-attempt GPU UUID, no host IPC/net); the interactive `zero-foundry-<user>` container is untouched.
- `splat-transform` does GPU point-cloud decompress/voxelize only (its module needs `GLIBC_2.32`; focal is locked to 2.31). **Do not merge the images.**
- `robokit:latest` is a build-time source image: `build_docker.sh base` builds it from the `runtime/RoboKit` submodule, then `zero-foundry:latest` copies `/opt/uv-python`, `/opt/gsplat-venv`, `/opt/rerun-venv`, `/opt/gsplat-render`, `/opt/lidar-render`, `/opt/rerun-bridge` and `/opt/robokit`. During collection `run_gsplat_render.sh` and `run_lidar_render.sh` exec `/opt/robokit/docker/entrypoint.sh` inside the same container — no Docker socket is mounted.

## Batch collection (single host)

- Entry: `scripts/run_collect_batch.sh` → `runtime/tools/batch_collection/scheduler.py`. Each scene attempt is one one-shot `zero-foundry:latest` container started by `scripts/utils/container.sh create-attempt` and driven by `scripts/batch/attempt_entry.sh`; host `scripts/batch/run_attempt.sh` handles the plan-freeze handshake, logs, timeout, and cleanup.
- Layout: `data/collection_batches/<batch_id>/` with `batch_plan.json`, `state/state.json` (atomic, single-scheduler flock), `plans/<scene_key>/`, `attempts/<scene_key>/<attempt_id>/`, committed `artifacts/<scene_key>/<group_id>/<attempt_id>/`, `groups/<scene_key>/<group_id>/<attempt_id>.json`, and `manifests/batch-v1.json`.
- Plan handshake: the first attempt writes `plan_candidate/` + `plan_ready`; the scheduler validates and freezes to `plans/<scene_key>/` and the attempt's `plan_frozen/`, then writes `go`. Retries run with `--collect-only` and only the missing group ids.
- Batch mode is selected only through `ZF_*` env overrides (`ZF_TEMP_DIR`, `ZF_PLAN_DIR`, `ZF_PLAN_ONLY`, `ZF_OUTPUT_ROOT`, `ZF_GROUP_RESULT_DIR`, `ZF_GROUP_IDS`); the interactive `run_collect.sh` / `collect_dataset.sh` path keeps its defaults.
- Concurrency: `--concurrency auto` is 1 in the first version; manual `N` starts N attempts and backfills as scenes finish. Retries default to 2 attempts per scene. Rerun the same `--batch-id` to resume; `scheduler.py close --partial` (or `run_collect_batch.sh --close-partial`) freezes a partial batch.

## Python environments are split — do not mix

- Host `.venv` (root, numpy/scipy/openai/Pillow): `run_preprocess.sh` uses it only for denoise (`gs_denoise.py`, via `.venv/bin/python`). Its occupancy step (`voxel_octree.py`) runs with host system `python3`, **not** `.venv`.
- In-container `/opt/zero-foundry` venv (Python 3.10: numpy, scipy, cv2, pandas, openai, ...): used for collection, targets generation, and data management. `run_collect.sh`/`run_manager.sh` activate it explicitly.
- RoboKit interpreters copied from `robokit:latest`: `/opt/gsplat-venv` (torch 2.7.0+cu128, gsplat) for GsplatRender, `/opt/rerun-venv` (rerun-sdk 0.32) for RerunBridge, and `/usr/bin/python3` (ROS Noetic) for the renderer ROS bridges. They are independent of `/opt/zero-foundry`.
- `decompress.sh` / `voxelize.sh` run in `splat-transform` with `--user` + GPU, invoked from `preprocess.sh`.
- `inference_client` is a library (no CLI), imported by `data_manager`'s `prompts_enricher.py`, which runs under the container's `python3` (`/opt/zero-foundry`), not the host `.venv`.

## Config hub

`scripts/config.sh` is the single parameter source, exported via `export`, dispatched per task by a `${TARGET_TYPE}_params` function. Adding a `TARGET_TYPE` requires a matching function or config sourcing aborts.

- Only `point`, `object`, `pattern`, `orbit` are wired into `targets_generator`. `roaming`/`tracking`/`traverse`/`aerobatic`/`bypass` have `_params` stubs but no generator mode — they fail argument parsing.
- `TARGET_SCENE_NAME=""` means all scenes; `TARGET_SCENE_NAME` defaults to one scene, so expect a no-op run if it doesn't match the dataset.
- `DATASETS_DIR` in config points at an external drive; `container.sh create` only mounts it if the dir exists (else prints a warning and skips).

## Preprocess / planning quirks

- Preprocess produces two `.occ` maps sharing origin/dims/resolution: `3dgs.occ` (raw) and `3dgs_inflated.occ` (pre-dilated). `targets_generator` reads the inflated one. `utils/preprocess.sh:139` hardcodes `--resolution 0.1 --inflate-radius 0.3`; there is no `INFLATE_RADIUS` knob in `config.sh`.
- LiDAR clouds come from RoboKit `LidarRender` by default (`LIDAR_RENDER_ENABLED=True` in `config.sh`). `run_super.sh` passes a nonexistent `_pcd_path` so `perfect_drone` only publishes odom/TF, and `run_lidar_render.sh` (same container) publishes `/super/sim/cloud_registered` + `/super/sim/global_pc`. Set `LIDAR_RENDER_ENABLED=False` to fall back to the built-in `marsim_render`.

## Layout

- `scripts/` — orchestration. `config.sh` (params), `build_docker.sh` (images), `run_*.sh` (entry points), `utils/*.sh` (pipeline/tooling: `collect_scene.sh`, `collect_group.sh`, `splat-transform_tools.sh`, ...), `runtime/*.sh` (per-node launch: `run_super.sh`, `run_gsplat_render.sh`, `run_lidar_render.sh`, `run_goal_sender.sh`, ...).
- `runtime/SUPER/` — **the planner collection uses**（vendored catkin workspace root，`src/CMakeLists.txt`）：`src/super_planner`（`fsm_node`：ROG-Map 在线建图 + A\* + MINCO，10 Hz 重规划）、`src/rog_map`、`src/mars_uav_sim`（`marsim_render` 从 PCD 渲染 LiDAR，`perfect_drone_sim` 运动学模型）、`src/mission_planner`、`src/rviz_plugins`。本地 fork 额外提供 `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}` 状态信号与 `/super/goal_yaw` 朝向参考；启动由 `scripts/runtime/run_super.sh` 完成。
- `runtime/data_collection/` — plain `python3` nodes, no catkin build: `pub_goal.py` / `pub_yaw.py` (goal + yaw senders) and `data_saver.py`. Launched by `scripts/runtime/run_goal_sender.sh` and `run_data_saver.sh`.
- `runtime/RoboKit/` — submodule; build-time source for `robokit:latest` (GsplatRender RGB/depth, LidarRender LiDAR, RerunBridge), whose tools are copied into `zero-foundry:latest`.
- `runtime/tools/` — standalone: `splat-transform_tools`, `targets_generator`, `data_manager`, `inference_client` (library, no CLI), `gs_metadata_generator` (independent annotation side-branch, not on the main path).
- Key topics: `/goal_pos`, `/goal_yaw`, `/goals_list`, `/super/planner/pos_cmd`, `/super/sim/lidar_slam/odom`, `/super/sim/cloud_registered`, `/super/fsm/{traj_done,goal_adjusted,goal_abandoned}`, `/gsplat_render/camera0/{color,depth}/image`.

## Data & resumability

- `data/staging/<DATASET>/<scene>/<TARGET_TYPE>/<group#>/`; validated data moves to `data/ready/...`.
- Progress tracked in `data/staging/<DATASET>/progress/{finished,failed}_<TARGET_TYPE>.txt`; collection skips finished/failed/partially-done scenes and resumes.
- `collect_dataset.sh` exit codes are meaningful: 0 ok, 1 partial, 2 all-groups-failed, 3 planner crash, 4 target-gen fail, 99 user abort, 404 unknown. Only exit 2 is written to `failed_*` (handlers 3/4 have `record_failed_scene` commented out), so those scenes get retried.
- A required renderer exiting mid-group makes `collect_group.sh` exit 5. `collect_scene.sh` records that group as failed (not timeout or planner crash), drops the group's residual data, and continues with the next group.
- Batch state is separate from `data/staging` progress: `data/collection_batches/<batch_id>/state/state.json` records committed groups; a committed logical group is not recollected while its manifest and state entry exist.
- Git-ignored artifacts: `temp/`, `datasets/`, `data/`, `logs/`, `build/`, `devel/`, `.catkin_tools/`, `.venv/`. Don't commit or expand them.

## Conventions

- Shell comments are in Chinese; Python tool docs in `runtime/tools/*/README.md` are Chinese and worth reading before editing a tool.
- Commit messages are emoji-prefixed conventional commits (`✨ feat:`, `🐛 fix:`, `🎨 style:`, `🔧 chore:`). Active work is on feature branches (e.g. `gcopter-super`), not `main`.
- `.envs/vllm.env` holds credentials and is git-ignored; only `example_*.env` templates are tracked. Never commit secrets.
- `data_manager.sh enrich` reads `.envs/vllm.env`: `MODE=ssh` opens an SSH tunnel to a self-hosted vLLM, `MODE=api` calls the cloud endpoint directly. A missing env file silently skips enrichment.
- `build.sh --clean` cleans only (skips compilation); `--rebuild` cleans then builds; no flag builds without cleaning.

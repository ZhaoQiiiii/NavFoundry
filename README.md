# ZeroFoundry

ZeroFoundry is a drone data pipeline repository with two independent modules that do not share Python environments, Docker images or configuration directories:

- **Scene2Data** converts reconstructed 3DGS scenes into navigation collection sequences, driving the SUPER planner and perfect_drone simulator with RoboKit rendering.
- **Video2Data** is the main video pipeline covering registration, quality inspection, analysis, ViPE trajectory estimation and sequence export, with final independent verification.

Both modules share the sequence data contract in [`shared/sequence_data`](shared/sequence_data), the dataset export contract in [`shared/sequence_export`](shared/sequence_export), and the read-only dataset loader.

## Repository structure

| Path | Purpose |
| --- | --- |
| `pipelines/scene2data/` | Scene collection module (independent `.venv`, images and configuration) |
| `pipelines/video2data/` | Video main chain (Python package, review page and scripts) |
| `shared/` | Shared pure-NumPy sequence contract, reader, export helpers and training loader |
| `docker/` | Dockerfiles for Scene2Data collection, rendering and preprocessing images |
| `docs/` | Architecture, pipeline and data-format documentation |

The entry points of both modules live in their own `scripts/` directories and use separate Python environments; they share only the data contract and read-only loader under `shared/sequence_data` and the dataset export helpers under `shared/sequence_export`.

## Scene2Data

Scene2Data converts reconstructed 3DGS scenes into navigation collection sequences for ZeroFoundry. It preprocesses each scene into navigation assets, plans discrete targets, runs the SUPER planner and perfect_drone simulator with RoboKit rendering, and publishes finalized sequences. The module has its own Python environment, Docker images and configuration; it shares the sequence reader contract in [`shared/sequence_data`](shared/sequence_data) and the dataset export contract in [`shared/sequence_export`](shared/sequence_export) with `video2data`.

```text
preprocess → plan → freeze → collect → publish → preview
```

- `preprocess`: decompress, denoise and voxelize the scene into `mesh_surface.pcd` and `3dgs.collision.glb`; the unpacked `3dgs.ply` stays at the scene root
- `plan`: generate discrete targets (spacing capped at `4.5m`, 90% of `planning_horizon=5.0m`) and task plans; batch mode writes a candidate plan and waits for the scheduler to freeze it
- `collect`: run `roscore`, SUPER and perfect_drone in a collection container while the renderer service supplies gsplat/LiDAR rendering; the goal watchdog ends unreachable targets with exit code `42`
- `publish`: DataSaver buffers one target (payload cap 4 GiB), attempts fixed-rate resampling at `capture_fps` when safe (2+ frames, source gap <= 0.5s, span >= one frame period), and otherwise publishes source timestamps; `meta.time_sampling` is `uniform` only when `np.allclose(np.diff(timestamps), median_diff, rtol=1e-6, atol=1e-9)` holds, otherwise `source_pts`; `record.json` with `status=ok` and `exit_code=0` is the publication marker
- `preview`: build a shared-layout single-file `review.html` with a right-column 3DGS scene viewer, keep/reject review controls and serve it with `view.sh`

The collection container stays headless. `collection.rviz: true` starts a host-network RViz sidecar on the host.

### Output layout

```text
data/<dataset>/
├── dataset.json           # shared manifest (sequence), refreshed at collection end
├── review.html            # single-file preview refreshed with dataset.json
├── preview_3dgs/          # relative symlinks to source scene 3dgs.ply (not copied)
│   └── <scene>.ply
└── <scene>/
    ├── states.json        # collection status, exit codes and failed target regions
    ├── records.json       # rebuildable scene summary (zero-foundry/scene-records)
    └── g001_t001/         # one published sequence (g<group>_t<target>, 3+ digits)
        ├── depth.npy      # float32 metres, NaN invalid; timeline per meta.time_sampling
        ├── trajectory.npz # float64 p/q/v/a/j
        ├── timestamps.npy # float64 seconds
        ├── meta.json      # camera, time sampling and world_from_sequence
        ├── record.json    # schema sequence, SHA-256 file entries
        └── rgb.npy        # optional when record_color=true
```

- Only flat `<scene>/g<group>_t<target>` sequences are indexed; legacy `<group>/<target>` directories are ignored.
- `collect.sh` refreshes `dataset.json` and `review.html` in place when collection finishes (best-effort; export failure does not change the collection exit code). Manual refresh: `python pipelines/scene2data/tools/data_manager/export_dataset.py --dataset-dir <dataset> --source-dir <source_dataset>`. The exporter creates `preview_3dgs/<scene>.ply` relative symlinks to the source scene `3dgs.ply` (no PLY copy); if a link or target file is missing, the preview shows `未找到 3DGS 文件`.
- Batch mode prepares missing scene assets on the host with the same `runtime/utils/preprocess.sh` before creating a scene container, serialized by a per-scene lock, and writes the same manifest under the batch directory at freeze/close via `tools/data_manager/export_batch.py`.
- `base.yaml` defaults to `task.groups: 10` and `task.targets: 5` per scene.
- Targets are recorded in the sequence-local frame at frame 0; `world_from_sequence` maps them to the simulator z-up world and is kept in `meta.json`. `meta.pose_subject` is `body`, `meta.subject_axes` is `flu_x_forward_y_left_z_up`, and `meta.reference_axes` is `simulator_world_z_up`. No standalone goal file is generated.

The shared loader reads these sequences without source-specific branches; see [Shared sequence contract](#shared-sequence-contract).

### Setup

Docker with GPU access is required. From the repository root:

```bash
bash pipelines/scene2data/scripts/setup.sh all
bash pipelines/scene2data/scripts/build.sh
```

`setup.sh all` builds the `zero-foundry:scene2data`, `robokit:latest` and `splat-transform:latest` images and prepares the host `.venv`. Host `.venv` installation tries the Tsinghua, Aliyun, and PyPI mirrors in order. Set `SCENE2DATA_PIP_INDEX_URL` or `PIP_INDEX_URL` to use a single explicit index.

### Usage

Public entry points live in `pipelines/scene2data/scripts/`:

| Entry | Purpose |
| --- | --- |
| `collect.sh` | Collect one scene or a dataset according to YAML `collection.mode`; `--batch` starts multi-container collection |
| `build.sh` | Compile the SUPER workspace in the collection container (`--clean`, `--rebuild`) |
| `setup.sh` | Build images and prepare the host `.venv` |
| `view.sh` | Serve and open the dataset preview locally or over SSH |

```bash
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/collect.sh --batch --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/view.sh --local --config pipelines/scene2data/configs/base.yaml
```

The configuration entry point is `pipelines/scene2data/configs/base.yaml`. Collection deletes and recreates same-name containers, terminating any running tasks.

### Structure

```text
pipelines/scene2data/
  configs/                       Collection YAML configs (base, examples, gsplat params)
  scripts/                       Host entry points (setup.sh, build.sh, collect.sh, view.sh)
  runtime/                       Collection runtime (scene/dataset/group/session scripts)
    renderer_service/            HTTP/JSON renderer service server and client
    utils/                       Preprocess, container, renderer, data-saver and config helpers
  tools/
    batch_collection/            Batch scheduler, plans and manifests
    data_collection/             Sample buffer, DataSaver, target watchdog, state and resampling
    data_manager/                Records, dataset export, preview builder and server
    navigation_eval/             Navigation trial recording and evaluation
    splat-transform_tools/       PLY decompression, denoise and mesh-to-PCD tools
    targets_generator/           Scene grid and discrete target generation
  vendor/SUPER/                  SUPER planner submodule (branch foundry)
  vendor/RoboKit/                RoboKit renderer/tools submodule (branch foundry)
  tests/                         unittest suite
  data/                          Collection output and batch state (gitignored)
  logs/                          Run logs (gitignored)
  renderer/                      Local renderer state directory (gitignored)
  temp/                          Temporary collection files (gitignored)
  .venv/                         Module-local Python environment (gitignored)
```

### Vendor

- [SUPER](https://github.com/ZhaoQiiiii/SUPER): planner and simulation workspace compiled by `build.sh` and run during collection
- [RoboKit](https://github.com/ZhaoQiiiii/RoboKit): gsplat/LiDAR renderer service and bridge tooling under `runtime/renderer_service/`

## Video2Data

Video2Data turns raw videos into reviewable sequence datasets. Only the video main chain is retained; generated-video, screening-experiment and ROS bag branches are removed.

```text
register → quality → analysis → vipe → export → sequence dataset
```

- `register`: validates video and sidecar SHA-256 hashes and records source metadata
- `quality`: decodes frames and checks frame count, PTS gaps, blur, exposure, freeze and flicker
- `analysis`: splits the timeline into analysis windows using scene changes and time boundaries
- `vipe`: estimates camera trajectory, depth maps and intrinsics with ViPE
- `export`: writes verified continuous windows as a `dataset_<id>/` sequence package
- `verify`: re-reads the exported package to validate the sequence index, files and records without rerunning models

`export` is a terminal operation rather than an independent stage; the managed main chain executes four core stages. Estimated trajectories are not real flight-control motion; absolute accuracy is not claimed without an independent reference.

Exported dataset layout:

```text
dataset_<id>/
├── review.html                 self-contained offline review page (shared review template)
├── dataset.json                shared sequence dataset manifest
└── video_<source_sha256>/
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy             optional (record_color=true)
```

### Setup

```bash
bash pipelines/video2data/scripts/setup.sh
```

Optional environment overrides:

- `VIDEO2DATA_PIP_INDEX_URL`: CPU pip `--index-url`.
- `VIDEO2DATA_TORCH_INDEX`: torch wheel index.
- `VIDEO2DATA_VIPE_REPOSITORY`: ViPE git repository or mirror.
- `VIDEO2DATA_VIPE_SOURCE`: pre-populated ViPE source checkout path.
- `VIDEO2DATA_SETUP_OFFLINE`: keep Hugging Face caches offline during weight warmup.
- `HF_ENDPOINT`: Hugging Face endpoint passed to weight warmup.

Existing `.venv` (matching requirements stamp), `.venvs/vipe-src` at the pinned commit, `.venvs/vipe`, and a valid `weights_manifest.json` are reused.

### Usage

Single video:

```bash
bash pipelines/video2data/scripts/run.sh \
  --video-path /absolute/one_clip.mp4
```

Videos directory:

```bash
bash pipelines/video2data/scripts/run.sh \
  --videos-dir /absolute/videos
```

`run.sh` uses `configs/base.yaml` by default. To customize settings, create a new YAML file with `extends: base.yaml` and pass it with `--config`.

Review a dataset and remove rejected sequences:

```bash
bash pipelines/video2data/scripts/review.sh \
  --dataset /path/to/dataset_<id>
```

Direct pipeline CLI entry points:

```bash
# Main chain
PYTHONPATH=pipelines:. python -m video2data.core init --config <runtime-config.json>
PYTHONPATH=pipelines:. python -m video2data.core step --config <runtime-config.json> --run-id <UUID> --stage register

# Unified runtime entry
PYTHONPATH=pipelines:. python -m video2data.core.runtime operators
PYTHONPATH=pipelines:. python -m video2data.core.runtime run --config <run.yaml> --workflow video_to_review
```

The default configuration is `pipelines/video2data/configs/base.yaml`, and the run configuration schema is `pipelines/video2data/core/shared/schemas/run_config.schema.json`.

### Review

The current run does not expose an intermediate web viewer; read step state and results with `python -m video2data.core init/stages/step/result`. Each exported sequence package contains a single self-contained `review.html` that opens directly in a browser for offline review without a local server; decisions are kept in browser `localStorage`. Use `review.sh --dataset <package>` to serve the page locally and apply keep/reject decisions to disk.

### Structure

```text
pipelines/video2data/
  core/                 main pipeline and shared infrastructure
    __main__.py         video pipeline CLI
    runtime/            workflow, orchestration, managed_dataset, prepare_video, config profiles and setup_env
    stages/             registry, four stage implementations, export and verify modules
      analysis/ quality/ register/ vipe/ export/ verify/
    review/             review server and disk cleanup
    shared/             contracts, schemas, storage, lineage, runtime, public reader
      base/ contracts/ io/ lineage/ runtime/ schemas/ storage/ utils/
  configs/              base.yaml / example.yaml
  scripts/              setup.sh / run.sh / review.sh
  tests/                test suite grouped by core / shared / scripts / browser
```

### Tests

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

### Notes and migration

Publishing a review result does not automatically grant training eligibility; missing models, GPU or lineage service fail explicitly or are marked blocked. The legacy nine-stage execution/publish chain and related pages are no longer supported; old-schema exports are incompatible and must be re-exported with current code. When migrating old configurations, remove `common.qwen`, `common.run.annotation_workers`, `phash_distance` and `tasks`; otherwise configuration validation returns `removed_config_field: <path>`.

## Shared sequence contract

Scene2Data and Video2Data write the same per-sequence contract:

- `record.json` uses `schema: "sequence"` with `files` byte/SHA-256 entries
- `depth.npy` is `float32` metres with `NaN` for invalid pixels
- `trajectory.npz` has required `float64` `p`/`q`; trajectories are anchored to the sequence-local frame at frame 0 (`world_from_sequence` is stored in `meta.json`)
- `world_from_sequence` maps `p/q` into a z-up reference world: Video2Data rotates the mean camera up axis to `+Z` and writes `reference_axes: "estimated_gravity_z_up"` and `subject_axes: "OpenCV_right_down_forward"`; the xy origin/yaw and `predicted_metric` scale remain ViPE estimates rather than simulator-map registration
- `timestamps.npy` is `float64` seconds; `meta.time_sampling` is `"uniform"` or `"source_pts"`
- no standalone goal file is generated
- at dataset level, `dataset.json` uses the shared `schema: "sequence"` manifest (producer `video2data` or `scene2data`, counts `sources`/`sequences`/`frames`); its validation and atomic writer live in `shared/sequence_export`, while Video2Data rows additionally keep fields (`video_id`, `split`, `source_frame_range`) alongside `source_id`

A single NumPy-backed loader reads both pipelines without source-specific branches:

```python
from shared.sequence_data import load_sequence_dataset

dataset = load_sequence_dataset("/path/to/dataset")
item = dataset[0]  # depth, depth_valid, timestamps, p/q, optional fields, meta, record
```

## Acknowledgement

[nv-tlabs/vipe](https://github.com/nv-tlabs/vipe)

## License

MIT License. See [LICENSE](LICENSE).

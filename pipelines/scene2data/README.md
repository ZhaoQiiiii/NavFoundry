# Scene2Data

## Intro

Scene2Data converts reconstructed 3DGS scenes into navigation collection sequences for ZeroFoundry. It preprocesses each scene into navigation assets, plans discrete targets, runs the SUPER planner and perfect_drone simulator with RoboKit rendering, and publishes finalized sequences. The module has its own Python environment, Docker images and configuration; it shares the sequence reader contract in [`shared/sequence_data`](../../shared/sequence_data) and the dataset export contract in [`shared/sequence_export`](../../shared/sequence_export) with `video2data`.

```text
preprocess → plan → freeze → collect → publish → preview
```

- `preprocess`: decompress, denoise and voxelize the scene into `mesh_surface.pcd` and `3dgs.collision.glb`; the unpacked `3dgs.ply` stays at the scene root
- `plan`: generate discrete targets (spacing capped at `4.5m`, 90% of `planning_horizon=5.0m`) and task plans; batch mode writes a candidate plan and waits for the scheduler to freeze it
- `collect`: run `roscore`, SUPER and perfect_drone in a collection container while the renderer service supplies gsplat/LiDAR rendering; the goal watchdog ends unreachable targets with exit code `42`
- `publish`: DataSaver buffers one target (payload cap 4 GiB), attempts fixed-rate resampling at `capture_fps` when safe (2+ frames, source gap <= 0.5s, span >= one frame period), and otherwise publishes source timestamps; `meta.time_sampling` is `uniform` only when `np.allclose(np.diff(timestamps), median_diff, rtol=1e-6, atol=1e-9)` holds, otherwise `source_pts`; `record.json` with `status=ok` and `exit_code=0` is the publication marker
- `preview`: build a shared-layout single-file `review.html` with a right-column 3DGS scene viewer, keep/reject review controls and serve it with `view.sh`

### Output layout

```text
data/<dataset>/
├── dataset.json           # shared manifest (sequence), refreshed at collection end
├── review.html             # single-file preview refreshed with dataset.json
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

The shared loader reads these sequences without source-specific branches:


## Setup

Docker with GPU access is required. From the repository root:

```bash
bash pipelines/scene2data/scripts/setup.sh all
bash pipelines/scene2data/scripts/build.sh
```

Host `.venv` installation tries the Tsinghua, Aliyun, and PyPI mirrors in order. Set `SCENE2DATA_PIP_INDEX_URL` or `PIP_INDEX_URL` to use a single explicit index.

## Usage

Public entry points live in `pipelines/scene2data/scripts/`:

| Entry        | Purpose                                                                                                         |
| ------------ | --------------------------------------------------------------------------------------------------------------- |
| `collect.sh` | Collect one scene or a dataset according to YAML `collection.mode`; `--batch` starts multi-container collection |
| `build.sh`   | Compile the SUPER workspace in the collection container (`--clean`, `--rebuild`)                                |
| `setup.sh`   | Build images and prepare the host `.venv`                                                                       |
| `view.sh`    | Serve and open the dataset preview locally or over SSH                                                          |

```bash
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/collect.sh --batch --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/view.sh --local --config pipelines/scene2data/configs/base.yaml
```


## Structure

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

## Vendor

- [SUPER](https://github.com/ZhaoQiiiii/SUPER): planner and simulation workspace compiled by `build.sh` and run during collection
- [RoboKit](https://github.com/ZhaoQiiiii/RoboKit): gsplat/LiDAR renderer service and bridge tooling under `runtime/renderer_service/`

## License

MIT License. See [LICENSE](../../LICENSE).

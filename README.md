# ZeroFoundry

ZeroFoundry is a drone data pipeline repository with two independent modules.

- **Scene2Data** converts reconstructed 3DGS scenes into navigation collection sequences, driving the SUPER planner and perfect_drone simulator with RoboKit rendering.
- **Video2Data** is the main video pipeline covering registration, quality inspection, analysis, ViPE trajectory estimation and sequence export, with final independent verification.


## Scene2Data

Scene2Data converts reconstructed 3DGS scenes into navigation collection sequences for ZeroFoundry. It preprocesses each scene into navigation assets, plans discrete targets, runs the SUPER planner and perfect_drone simulator with RoboKit rendering, and publishes finalized sequences. 

```text
preprocess → plan → collect → export → review
```

- preprocess: decompresses, denoises and voxelizes the scene into navigation assets with splat-transform tools
- plan: generates discrete targets and task plans with targets_generator
- collect: runs SUPER, perfect_drone, the RoboKit renderer service and DataSaver to collect RGB, depth and LiDAR samples
- export: writes the shared dataset.json and self-contained review.html via export_dataset.py / export_batch.py and shared.sequence_export
- review: opens review.html via view.sh to inspect samples and mark keep/reject decisions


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

### Setup

```bash
# build Docker images and prepare .venv
bash pipelines/scene2data/scripts/setup.sh

# compile SUPER workspace in the collection container
bash pipelines/scene2data/scripts/build.sh
```

### Usage

Before running `collect.sh`, configure a YAML config file. `collect.sh` uses `configs/base.yaml` by default; to customize settings, pass a YAML file under `pipelines/scene2data/configs/` with `--config`.

```bash
# collect one scene or dataset
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/zerowam.yaml

# start batch multi-container collection
bash pipelines/scene2data/scripts/collect.sh --batch --config pipelines/scene2data/configs/zerowam.yaml
```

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

- [SUPER](https://github.com/ZhaoQiiiii/SUPER): planner and simulation workspace
- [RoboKit](https://github.com/ZhaoQiiiii/RoboKit): gsplat/LiDAR renderer service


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


### Output layout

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

### Usage

Before running `run.sh`, configure a YAML config file. `run.sh` uses `configs/base.yaml` by default; to customize settings, create a new YAML file with `extends: base.yaml` and pass it with `--config`.


```bash
# run the pipeline on a single video
bash pipelines/video2data/scripts/run.sh \
  --video-path /absolute/one_clip.mp4

# run the pipeline on a directory of videos
bash pipelines/video2data/scripts/run.sh \
  --videos-dir /absolute/videos

# review a dataset and remove rejected sequences
bash pipelines/video2data/scripts/review.sh \
  --dataset /path/to/dataset_<id>
```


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

## Acknowledgement

[nv-tlabs/vipe](https://github.com/nv-tlabs/vipe)

## License

MIT License. See [LICENSE](LICENSE).

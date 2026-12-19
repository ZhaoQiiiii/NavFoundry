# NavFoundry

![NavFoundry overview](assets/teaser.png)

NavFoundry produces navigation sequence datasets from two sources: simulated expert trajectories ([Scene2Data](#scene2data)) and real-world observation sequences estimated from videos ([Video2Data](#video2data)).


## Output layout

Both pipelines export the same per-sequence structure:

```text
<dataset>/
├── dataset.json                  # shared sequence manifest
├── review.html                   # self-contained offline review page
├── reviews.json                  # dataset-level review decisions written by review.sh
├── preview_3dgs/                 # Scene2Data only: relative symlinks to source scene 3dgs.ply
│   └── <scene>.ply
└── <source>/                     # Scene2Data: <scene>; Video2Data: video_<source_sha256>
    ├── states.json               # Scene2Data only: collection status, exit codes and failed target regions
    ├── records.json              # Scene2Data only: rebuildable scene summary
    └── <sequence>/               # Scene2Data: g<group>_t<target>; Video2Data: sequence_<id>
        ├── depth.npy             # float32 metres, NaN invalid; timeline per meta.time_sampling
        ├── trajectory.npz        # float64: Scene2Data p/q/v/a/j; Video2Data p/q/source_frame_indices/intrinsics
        ├── timestamps.npy        # float64 seconds
        ├── meta.json             # camera, time sampling and world_from_sequence
        ├── record.json           # schema sequence, SHA-256 file entries
        ├── rgb.npy               # optional when record_color=true
        └── caption.json          # required motion + VLM semantic caption annotation
```

`review.html` is served by `review.sh` via a local HTTP server; pass `--no-open` on headless hosts.

## Install

Prerequisites: Python 3.11+, conda/mamba, ffmpeg (libx264), Docker with GPU support.

```bash
git clone https://github.com/ZhaoQiiiii/NavFoundry.git
cd NavFoundry

# Scene2Data: build Docker images and prepare .venv
bash pipelines/scene2data/scripts/setup.sh

# Scene2Data: compile SUPER workspace in the collection container
bash pipelines/scene2data/scripts/build.sh

# Video2Data: prepare .venv, ViPE environment and model weights
bash pipelines/video2data/scripts/setup.sh

# Configure the VLM used to generate caption.json (endpoint, model, API key)
bash scripts/setup_caption.sh
```

`scripts/setup_caption.sh` writes Git-ignored `.envs/caption_vlm.json` and `.envs/caption.env` (chmod 600). Use `--check` to verify the config, or `--non-interactive` with `NAV_FOUNDRY_CAPTION_ENDPOINT`, `NAV_FOUNDRY_CAPTION_MODEL` and `NAV_FOUNDRY_CAPTION_API_KEY`. `collect.sh` and `run.sh` load `.envs/caption.env` automatically; direct `python -m shared.sequence_caption` commands can `source .envs/caption.env`.

Video2Data `setup.sh` accepts `VIDEO2DATA_PIP_INDEX_URL` (PyPI mirror) and `VIDEO2DATA_SETUP_OFFLINE=1` (reuse cached ViPE weights). Scene2Data `setup.sh` accepts `SCENE2DATA_PIP_INDEX_URL` or `PIP_INDEX_URL`.

<a id="scene2data" name="scene2data"></a>

## 🗺️ Scene2Data

Scene2Data converts reconstructed 3DGS scenes into navigation sequence datasets. It takes reconstructed 3DGS scenes as input and outputs standardized sequence packages containing RGB, depth, LiDAR samples, trajectories, and offline review pages.

```text
preprocess → plan → collect → export → review
```

- preprocess: decompresses, denoises and voxelizes the scene into navigation assets with splat-transform tools
- plan: generates discrete targets and task plans with targets_generator
- collect: runs SUPER, perfect_drone, the RoboKit renderer service and DataSaver to collect RGB, depth and LiDAR samples
- export: writes the shared dataset.json and self-contained review.html via export_dataset.py / export_batch.py and shared.sequence_export
- review: opens review.html via review.sh to inspect samples and apply keep/reject decisions

### Usage

Before running `collect.sh`, configure a YAML config file. `collect.sh` uses `configs/base.yaml` by default; to customize settings, pass a YAML file under `pipelines/scene2data/configs/` with `--config`. On headless hosts without `DISPLAY`, set `container.visualization_mode: off` in the config.

```bash
# collect one scene or dataset
bash pipelines/scene2data/scripts/collect.sh \
  --config pipelines/scene2data/configs/<config>.yaml

# start batch multi-container collection
bash pipelines/scene2data/scripts/collect.sh \
  --batch \
  --config pipelines/scene2data/configs/<config>.yaml

# review the dataset and apply keep/reject decisions (headless: add --no-open)
bash pipelines/scene2data/scripts/review.sh \
  --dataset /path/to/data/<dataset>
```

### Structure

```text
pipelines/scene2data/
  configs/                       Collection YAML configs (base, examples, gsplat params)
  scripts/                       Host entry points (setup.sh, build.sh, collect.sh, review.sh)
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
  vendors/SUPER/                 Vendored SUPER planner source
  vendors/RoboKit/               Vendored RoboKit renderer/tools source
```

<a id="video2data" name="video2data"></a>

## 🎥 Video2Data

Video2Data converts raw videos into reviewable sequence datasets. It takes raw videos as input and outputs standardized sequence packages containing depth, camera trajectories, timestamps, and offline review pages.

```text
register → quality → analysis → vipe → export → sequence dataset
```

- `register`: validates video and sidecar SHA-256 hashes and records source metadata
- `quality`: decodes frames and checks frame count, PTS gaps, blur, exposure, freeze and flicker
- `analysis`: splits the timeline into analysis windows using scene changes and time boundaries
- `vipe`: estimates camera trajectory, depth maps and intrinsics with ViPE
- `export`: writes verified continuous windows as a `dataset_<id>/` sequence package
- `verify`: re-reads the exported package to validate the sequence index, files and records without rerunning models

### Usage

Before running `run.sh`, configure a YAML config file. `run.sh` uses `configs/base.yaml` by default; to customize settings, create a new YAML file with `extends: base.yaml` and pass it with `--config`.


```bash
# run the pipeline on a single video
bash pipelines/video2data/scripts/run.sh \
  --config pipelines/video2data/configs/<config>.yaml \
  --video-path /absolute/one_clip.mp4

# run the pipeline on a directory of videos
bash pipelines/video2data/scripts/run.sh \
  --config pipelines/video2data/configs/<config>.yaml \
  --videos-dir /absolute/videos

# review a dataset and remove rejected sequences (headless: add --no-open)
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
```

## Acknowledgement

- [SUPER](https://github.com/hku-mars/SUPER): safety-assured high-speed navigation and trajectory planning framework for MAVs, vendored by Scene2Data as its planner.
- [gsplat](https://github.com/nerfstudio-project/gsplat): CUDA-accelerated Gaussian Splatting rasterization library used by [RoboKit](https://github.com/ZhaoQiiiii/RoboKit) to render RGB and depth images for Scene2Data.
- [splat-transform](https://github.com/playcanvas/splat-transform): Gaussian splat conversion toolkit used by Scene2Data to decompress, denoise and voxelize 3DGS scenes.
- [vipe](https://github.com/nv-tlabs/vipe): video pose estimation model used by Video2Data to estimate camera trajectories, depth maps and intrinsics.
- [spatialVID](https://github.com/NJU-3DV/spatialVID): large-scale video dataset with spatial annotations; its pose-to-motion instruction generation and captioning design informed the shared sequence caption pipeline.

## License

MIT License. See [LICENSE](LICENSE).

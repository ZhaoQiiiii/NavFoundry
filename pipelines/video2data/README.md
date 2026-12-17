# Video2Data

## Intro

Video2Data turns raw videos into reviewable sequence datasets:

```text
register → quality → analysis → vipe → export → sequence dataset
```

- `register`: validates video and sidecar SHA-256 hashes and records source metadata
- `quality`: decodes frames and checks frame count, PTS gaps, blur, exposure, freeze and flicker
- `analysis`: splits the timeline into analysis windows using scene changes and time boundaries
- `vipe`: estimates camera trajectory, depth maps and intrinsics with ViPE
- `export`: writes verified continuous windows as a `dataset_<id>/` sequence package
- `verify`: re-reads the exported package to validate the sequence index, files and records without rerunning models

Exported dataset layout:

```text
dataset_<id>/
├── index.html                 self-contained offline review page
├── dataset.json               shared zero-foundry/sequence dataset manifest
└── video_<source_sha256>/
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy             optional (record_color=true)
```

### Unified sequence contract

Scene2Data and Video2Data write the same per-sequence contract:

- `record.json` uses `schema: "zero-foundry/sequence"` with `files` byte/SHA-256 entries
- `depth.npy` is `float32` metres with `NaN` for invalid pixels
- `trajectory.npz` has required `float64` `p`/`q`; trajectories are anchored to the sequence-local frame at frame 0 (`world_from_sequence` is stored in `meta.json`)
- `timestamps.npy` is `float64` seconds; `meta.time_sampling` is `"uniform"` or `"source_pts"`
- no standalone goal file is generated
- at dataset level, `dataset.json` uses the shared `schema: "zero-foundry/sequence"` manifest (producer `video2data`, counts `sources`/`sequences`/`frames`); its validation and atomic writer live in `shared/sequence_export`, while rows keep Video2Data fields (`video_id`, `split`, `source_frame_range`) alongside `source_id`

A single NumPy-backed loader reads both pipelines without source-specific branches:

```python
from shared.sequence_data import load_sequence_dataset

dataset = load_sequence_dataset("/path/to/dataset")
item = dataset[0]  # depth, depth_valid, timestamps, p/q, optional fields, meta, record
```

## Setup

```bash
bash pipelines/video2data/scripts/setup.sh
```

## Usage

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

Review dataset and remove rejected sequences:

```bash
bash pipelines/video2data/scripts/review.sh \
  --dataset /path/to/dataset_<id>
```

## Structure

```text
pipelines/video2data/
  core/                 main pipeline and shared infrastructure
    __main__.py         video pipeline CLI
    runtime/            workflow, orchestration, managed_dataset, prepare_video, config profiles and setup_env
    stages/             registry, four stage implementations, export and verify modules
      analysis/ quality/ register/ vipe/ export/ verify/
    review/             review server and disk cleanup
    shared/             contracts, schemas, storage, lineage, runtime, public reader
      base/ contracts/ io/ lineage/ runtime/ schemas/ sequence_data/ storage/ utils/
  configs/              base.yaml / example.yaml
  scripts/              setup.sh / run.sh / review.sh
```

## Acknowledgement

[nv-tlabs/vipe](https://github.com/nv-tlabs/vipe)

## License

MIT License. See [LICENSE](../../LICENSE).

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
├── dataset.json               root-relative source/sequence index
└── video_<source_sha256>/
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy             optional (record_color=true)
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

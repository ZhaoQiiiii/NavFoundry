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
- `verify`: re-reads Run artifacts and the exported package to validate manifests, hashes and lineage without rerunning models

Exported dataset layout:

```text
dataset_<id>/
├── index.html                 self-contained offline review page
├── manifest.json
├── dataset.json               root-relative source/sequence index
├── lineage.json               machine-readable lineage
├── reports/
│   ├── summary.json
│   └── duplicates.json
└── video_<source_sha256>/
    ├── source.json
    ├── reports/
    │   ├── summary.json
    │   ├── stages/{register,quality,analysis,vipe,geometry,sampling}.json
    │   └── evidence/<range_id>/<file>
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

## Structure

```text
pipelines/video2data/
  core/                 main pipeline and shared infrastructure
    __main__.py         video pipeline CLI
    orch/               orchestration, run state, managed pipeline entry
    stages/             registry and four stage implementations
    export/             sequence export, reports, lineage, timing, offline review page
    verify/             run / dataset verification and benchmarks
    profiles/           config entry points, validation, and setup_env.py
    shared/             contracts, schemas, storage, lineage, runtime, public reader
      base/ contracts/ io/ lineage/ runtime/ schemas/ sequence_data/ storage/ utils/
  configs/              base.yaml / example.yaml
  scripts/              setup.sh / run.sh
```

## Acknowledgement

[nv-tlabs/vipe](https://github.com/nv-tlabs/vipe)

## License

MIT License. See [LICENSE](../../LICENSE).

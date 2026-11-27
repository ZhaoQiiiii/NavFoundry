#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

config="${1:-/ML-vePFS/infra_rd/chloe/data_pipeline_new/wam_pipeline/configs/example/format_convert.py}"
output_date="${2:-$(TZ=Asia/Shanghai date +%y%m%d)}"

python "${ROOT}/wam_pipeline/workflows/wam_workflow.py" --config "${config}"
exit 0

# Collect every delivery episode.json into:
#   <output_path>/out_json/<task_name>_<today>_<episode_count>.jsonl
# The date defaults to today's date in Asia/Shanghai (YYMMDD), and can be
# overridden with the second script argument.
python - "${config}" "${output_date}" <<'PY'
import importlib.util
import json
import os
import sys
from pathlib import Path

import h5py

config_path = Path(sys.argv[1]).resolve()
output_date = sys.argv[2]

spec = importlib.util.spec_from_file_location("workflow_config", config_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load workflow config: {config_path}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

data_config = module.workflow["data"]
output_path = Path(data_config["output_path"]).resolve()

input_paths = data_config["input_path"]
if isinstance(input_paths, (str, Path)):
    input_paths = [input_paths]

task_names = list(dict.fromkeys(
    Path(path).resolve().parent.parent.name for path in input_paths
))
task_name = task_names[0]
if len(task_names) > 1:
    print(
        f"Input task names differ: {task_names}; "
        f"using the first one for the output filename: {task_name}"
    )

task_dirs = [output_path / name for name in task_names]
missing_task_dirs = [path for path in task_dirs if not path.is_dir()]
if missing_task_dirs:
    raise NotADirectoryError(
        f"Task output directories not found: {missing_task_dirs}"
    )

# Backfill delivery JSON for older converted episodes that only contain HDF5.
backfilled_count = 0
for task_dir in task_dirs:
    for hdf5_path in sorted(task_dir.rglob("episode.hdf5")):
        episode_path = hdf5_path.with_name("episode.json")
        if episode_path.exists():
            continue

        with h5py.File(hdf5_path, "r") as hdf5_file:
            episode_id = hdf5_file.attrs.get("episode_id")
        if isinstance(episode_id, bytes):
            episode_id = episode_id.decode("utf-8")
        if not episode_id:
            raise ValueError(f"Missing episode_id attribute: {hdf5_path}")

        episode = {
            "episode_id": str(episode_id),
            "is_valid": True,
            "episode_file": str(hdf5_path.resolve()),
        }
        temp_episode_path = episode_path.with_suffix(".json.tmp")
        with temp_episode_path.open("w", encoding="utf-8") as episode_file:
            json.dump(episode, episode_file, ensure_ascii=False, indent=2)
        os.replace(temp_episode_path, episode_path)
        backfilled_count += 1

episode_paths = sorted(
    episode_path
    for task_dir in task_dirs
    for episode_path in task_dir.rglob("episode.json")
)
print(f"Backfilled {backfilled_count} missing episode.json files")

out_dir = output_path / "out_json"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"{task_name}_{output_date}_{len(episode_paths)}.jsonl"
tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

with tmp_path.open("w", encoding="utf-8") as output_file:
    for episode_path in episode_paths:
        with episode_path.open("r", encoding="utf-8") as episode_file:
            episode = json.load(episode_file)
        output_file.write(json.dumps(episode, ensure_ascii=False) + "\n")

os.replace(tmp_path, out_path)
print(f"Collected {len(episode_paths)} episode.json files into {out_path}")
PY

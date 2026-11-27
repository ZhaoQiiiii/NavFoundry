#!/usr/bin/env bash
# Manual GPU smoke test for the camera_pose operator (NOT a production entrypoint).
#
# Runs the real vipe pipeline on a small input via the example config and checks
# that camera_pose/<video_id>.txt files appear. Requires an interpreter with
# torch + the vipe CUDA extension available (same-process import of
# submodules/vipe source). Run on a GPU machine.
#
# Usage:
#   bash tests/vipe/smoke_test_camera_pose.sh [CONFIG]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${1:-${ROOT}/wm_pipeline/configs/example/camera_pose.py}"

echo "=== camera_pose smoke test ==="
echo "ROOT:   ${ROOT}"
echo "CONFIG: ${CONFIG}"
echo "NOTE:   needs torch + vipe CUDA ext on PATH; runs real SLAM on GPU."
echo ""

python "${ROOT}/wm_pipeline/workflows/wm_workflow.py" --config "${CONFIG}"

# Report produced txt files (output_path comes from the config's data block).
OUT="$(python - "$CONFIG" <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cfg", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(m.workflow["data"]["output_path"])
PY
)"
echo ""
echo "camera_pose txt files under ${OUT}/camera_pose:"
ls -1 "${OUT}/camera_pose" 2>/dev/null | head || echo "  (none — check the run log above)"

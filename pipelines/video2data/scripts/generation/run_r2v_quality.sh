#!/usr/bin/env bash
# 账号密码由环境或终端交互提供。不要把密码写进脚本、参数或数据清单。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
action="${1:?prepare/run/resume/status/assess/freeze/verify/publish/serve}"
shift
case "$action" in
  prepare) exec "${PIPELINE_PYTHON:-python3}" -m video2data.tasks.processing.standardize.r2v_reference "$@" ;;
  run|resume|status|auto) exec "${PIPELINE_PYTHON:-python3}" -m video2data.workflows.generated_video_to_review.r2v_quality "$action" "$@" ;;
  assess|freeze|verify) exec "${PIPELINE_PYTHON:-python3}" -m video2data.tasks.evaluation.dataset_statistics.r2v_quality "$action" "$@" ;;
  publish) exec "${PIPELINE_PYTHON:-python3}" -m video2data.web.backend.r2v_quality "$@" ;;
  scene-run) exec "${PIPELINE_PYTHON:-python3}" -m video2data.workflows.generated_video_to_review.scene_variations "$@" ;;
  local-pilot-prepare) exec "${PIPELINE_PYTHON:-python3}" -m scripts.generation.prepare_local_reference_pilot "$@" ;;
  variations-prepare) exec "${PIPELINE_PYTHON:-python3}" -m scripts.generation.prepare_asset_variations "$@" ;;
  game-prepare) exec "${PIPELINE_PYTHON:-python3}" -m scripts.generation.prepare_game_art "$@" ;;
  scene-verify) exec "${PIPELINE_PYTHON:-python3}" -m video2data.tasks.evaluation.dataset_statistics.scene_variations "$@" ;;
  serve) exec "${PIPELINE_PYTHON:-python3}" -m video2data.web.backend.static_server "$@" ;;
  *) printf 'Unknown action: %s\n' "$action" >&2; exit 2 ;;
esac

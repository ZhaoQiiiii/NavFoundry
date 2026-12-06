#!/usr/bin/env bash
# 普通美术素材的一次启动入口；同配置再次运行只恢复，成功结果先验哈希。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
config=""; service_profile=""; batch_root=""; public_dir=""; preset=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) config="$2"; shift 2 ;;
    --service-profile) service_profile="$2"; shift 2 ;;
    --root) batch_root="$2"; shift 2 ;;
    --public) public_dir="$2"; shift 2 ;;
    --preset) preset="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$config" && -n "$service_profile" && -n "$batch_root" && -n "$public_dir" ]] || {
  echo 'Required: --config --service-profile --root --public' >&2; exit 2;
}
preset_args=()
[[ -n "$preset" ]] && preset_args=(--preset "$preset")
"${PIPELINE_PYTHON:-python3}" -m scripts.generation.prepare_asset_variations \
  --config "$config" --service-profile "$service_profile" --root "$batch_root" --public "$public_dir" \
  "${preset_args[@]}"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.generated_video_to_review.r2v_quality \
  auto --config "$batch_root/plan.json" --public "$public_dir"

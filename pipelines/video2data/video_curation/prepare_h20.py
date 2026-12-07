"""Read existing, already-downloaded inputs; never download or regenerate."""
import argparse
from video2data.common.storage.local import read_json, atomic_json
from .media import DEFAULTS


def prepare(output):
    generated = read_json('/home/ubuntu/miles-minimax-import-20261020/config.json')["inputs"]
    spatial = read_json('/home/ubuntu/miles-drone-multisource-20261016/configs/spatialvid_hq_paired.json')["inputs"]
    fields = ["sample_id","path","sha256","instruction","generation_id","prompt_id","video_prompt","generation_config","spec","origin_uri"]
    rows = [{**{k:r[k] for k in fields if k in r}, "kind":"generated", "rights_status":"internal_review_only",
             "old_ai_result":"not_reused_as_current_inference"} for r in generated]
    video = next(r for r in spatial if r["role"] == "video")
    sidecars = [{k:r[k] for k in ("path","sha256","role","source_version","origin_uri","origin_archive_url") if k in r} for r in spatial if r["role"] != "video"]
    caption = read_json(next(r["path"] for r in sidecars if r["role"] == "caption"))
    rows.append(dict(sample_id="spatialvid_a5303d8f",kind="spatialvid",path=video["path"],sha256=video["sha256"],
        sidecars=sidecars,caption=caption,reference_caption=caption,instruction=None,
        license=video["license"],rights_status="noncommercial_review_only_not_training",source_version=video.get("source_version"),
        origin_uri=video.get("origin_archive_url"),archive_integrity=video.get("archive_integrity"),
        pose_contract="source_w2c_tx_ty_tz_qx_qy_qz_qw_normalized_intrinsics"))
    if len(rows) != 10 or len(generated) != 9:
        raise ValueError("input_scope_changed")
    config=dict(root="/diff/workspace/miles-video-curation-v1",namespace="wfzf_video_curation_cpu_v1_20261022",
        lineage_endpoint="http://127.0.0.1:15000",gpu_enabled=False,parameters=DEFAULTS,
        qwen=dict(endpoint="http://127.0.0.1:18114/v1/chat/completions",model="Qwen/Qwen3.5-9B",revision=None,weights_manifest=None),
        vipe=dict(executable="vipe",commit=None,weights_manifest=None),inputs=rows)
    atomic_json(output,config)
    return {"config":output,"samples":len(rows),"gpu_enabled":False}


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("output");args=p.parse_args()
    print(prepare(args.output))

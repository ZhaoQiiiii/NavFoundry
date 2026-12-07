"""Lock already-present weights; produce a separate GPU run config, never modify CPU releases."""
import argparse
from pathlib import Path
from video2data.common.storage.local import atomic_json, read_json, sha256, digest


def prepare(base, output):
    cfg = read_json(base)
    target = Path(output).parent
    model = Path("/diff/models/Qwen/Qwen3.5-9B")
    lock = target/"qwen-weights.json"
    files = read_json(lock)["files"] if lock.exists() else [dict(path=str(p), sha256=sha256(p), size=p.stat().st_size)
             for p in sorted(model.iterdir()) if p.is_file() and p.suffix in {".json", ".safetensors", ".jinja", ".txt"}]
    local=target/"qwen-model"
    if local.exists() and all((local/Path(r["path"]).name).exists() and (local/Path(r["path"]).name).stat().st_size==r["size"] for r in files):
        # The later service preflight independently rehashes the local copy.
        files=[dict(r,origin_path=r.get("origin_path",r["path"]),path=str(local/Path(r["path"]).name)) for r in files]
        model=local
    atomic_json(lock, {"model":"Qwen/Qwen3.5-9B", "files":files,
        "revision_type":"local_content_sha256", "revision":digest(files),
        "cached_config_hf_revision":"c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "remote_weight_identity_verified":False})
    cfg["gpu_enabled"] = True
    cfg["namespace"] = "wfzf_video_curation_gpu_v1_20261022"
    cfg["qwen"].update(path=str(model), revision="local-sha256:"+digest(files), weights_manifest=str(lock),
        python="/diff/miniconda3/envs/vllm-demo-zm-h20/bin/python", backend="vllm",
        managed_service=True, gpu=0, port=18114, startup_timeout=900, timeout_seconds=300,
        environment={"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1"})
    cfg["vipe"].update(executable="/home/ubuntu/miles-video-curation-v1/gpu/vipe-venv/bin/vipe",
        python="/home/ubuntu/miles-video-curation-v1/gpu/vipe-venv/bin/python", optional_flash_attention=False,
        commit="8c9f36144e08d8f8c8cf60d20ad70c100d9cff07", weights_manifest=str(target/"vipe-weights.json"), gpu=0,
        timeout_seconds=1800, environment={"TORCH_HOME":"/home/ubuntu/miles-video-curation-v1/gpu/cache/torch",
        "HF_HOME":"/home/ubuntu/miles-video-curation-v1/gpu/cache/hf", "HF_ENDPOINT":"https://hf-mirror.com",
        "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1"})
    atomic_json(output, cfg)
    return {"config":str(output), "locked_qwen_files":len(files)}


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("base"); p.add_argument("output")
    args=p.parse_args(); print(prepare(args.base,args.output))

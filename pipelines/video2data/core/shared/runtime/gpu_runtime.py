"""GPU environment and weight verification used by the ViPE subprocess."""
import os
from pathlib import Path

from video2data.core.shared.storage.local import digest, read_json, sha256

_verified = {}


def verify_weights(path):
    manifest = read_json(path)
    if not manifest.get("files"):
        raise ValueError("empty_model_weight_manifest")
    signature = [(r["path"], Path(r["path"]).stat().st_size, Path(r["path"]).stat().st_mtime_ns)
                 for r in manifest["files"]]
    key = digest([sha256(path), signature])
    if key not in _verified:
        for row in manifest["files"]:
            if sha256(row["path"]) != row["sha256"]:
                raise ValueError("model_weight_hash_mismatch")
        _verified[key] = True
    return sha256(path)


def gpu_environment(config):
    env = os.environ.copy()
    # Inference must not discover an external endpoint or send telemetry.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES=str(config.get("gpu", 0)), OMP_NUM_THREADS="4",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
    allowed = {"HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_HOME", "HF_ENDPOINT"}
    if set(config.get("environment", {})) - allowed:
        raise ValueError("unapproved_model_environment_key")
    env.update(config.get("environment", {}))
    if config.get("python"):
        env["PATH"] = str(Path(config["python"]).parent) + os.pathsep + env.get("PATH", "")
    return env

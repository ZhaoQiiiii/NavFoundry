"""Owned, loopback-only GPU services. Never stop a process started by someone else."""
import contextlib
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import requests

from video2data.shared.storage.local import atomic_json, digest, read_json, sha256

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


@contextlib.contextmanager
def qwen_service(config, folder):
    """Start one GPU only for the Qwen phase, and reap only our process group."""
    if not config.get("managed_service"):
        yield
        return
    port = int(config.get("port", 18114))
    with socket.socket() as check:
        if check.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError("qwen_port_already_owned")
    verify_weights(config["weights_manifest"])
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    command = [config["python"], "-m", "vllm.entrypoints.openai.api_server",
               "--model", config["path"], "--served-model-name", config["model"],
               "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", "1",
               "--gpu-memory-utilization", str(config.get("gpu_memory_utilization", .65)),
               "--max-model-len", "16384", "--max-num-seqs", "1",
               "--limit-mm-per-prompt", '{"image":24}', "--gdn-prefill-backend", "triton", "--enforce-eager"]
    if config.get("backend") == "transformers_local":
        command = [config["python"], str(Path(__file__).with_name("qwen_worker.py")),
                   "--path", config["path"], "--name", config["model"], "--port", str(port)]
    started = time.monotonic()
    status = dict(command=command, gpu=config.get("gpu", 0), status="starting")
    with (folder/"service.log").open("ab") as log:
        process = subprocess.Popen(command, env=gpu_environment(config), stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        status["pid"] = process.pid
        atomic_json(folder/"service.json", status)
        try:
            session = requests.Session(); session.trust_env = False
            while time.monotonic()-started < config.get("startup_timeout", 600):
                if process.poll() is not None:
                    raise RuntimeError("local_qwen_start_failed")
                try:
                    response = session.get(f"http://127.0.0.1:{port}/v1/models", timeout=3)
                    if response.ok and any(m["id"] == config["model"] for m in response.json()["data"]):
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("local_qwen_start_timeout")
            status.update(status="ready", startup_seconds=time.monotonic()-started)
            atomic_json(folder/"service.json", status)
            yield
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
            status.update(status="stopped", exit_code=process.returncode, seconds=time.monotonic()-started)
            atomic_json(folder/"service.json", status)

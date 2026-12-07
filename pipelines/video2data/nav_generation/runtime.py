"""Private H3 runtime; read-only dependencies, owned processes, loopback only."""
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import requests

from video2data.common.storage.local import atomic_json, sha256, read_json, digest
from video2data.video_curation.gpu_runtime import verify_weights
from .vendor import command_environment


class UnresolvedGeneration(ValueError):
    """Keep the owned service alive so an existing job can be queried again."""


def process_identity(pid):
    path = Path('/proc') / str(pid) / 'stat'
    try:
        return path.read_text().rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def idle_gpus(gpus):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    used = {int(r.split(",")[0]): int(r.split(",")[1]) for r in out.splitlines()}
    if any(used.get(int(g), 10**9) > 512 for g in gpus):
        raise ValueError("gpu_owned_or_unavailable")


def setup_environment(base_python, dependency_site, target):
    """Do not repair the shared broken symlink or install into the shared env."""
    target = Path(target)
    if not (target / "bin/python").exists():
        subprocess.run([base_python, "-m", "venv", "--without-pip", str(target)], check=True)
    python = target / "bin/python"
    site = Path(subprocess.check_output([str(python), "-c", "import site;print(site.getsitepackages()[0])"], text=True).strip())
    pth = site / "colleague_readonly_dependencies.pth"
    content = str(Path(dependency_site).resolve()) + "\n"
    if pth.exists() and pth.read_text() != content:
        raise ValueError("environment_dependency_root_changed")
    pth.write_text(content)
    probe = subprocess.run([str(python), "-c", "import sys,json,torch,vllm;import importlib.metadata as m;print(json.dumps({'python':sys.version,'torch':torch.__version__,'vllm':m.version('vllm'),'cuda':torch.version.cuda}))"], capture_output=True, text=True)
    atomic_json(target / "environment.json", dict(dependency_mode="read_only_shared_packages_isolated_interpreter", dependency_site=dependency_site,
                dependency_hashes={p.parent.name:sha256(p) for p in Path(dependency_site).glob("*.dist-info/METADATA")},
                exit_code=probe.returncode, stdout=probe.stdout, stderr=probe.stderr[-6000:]))
    if probe.returncode:
        raise RuntimeError("minimax_environment_import_failed")
    return str(python)


@contextlib.contextmanager
def minimax_service(config, vendor, app, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'service.json'
    if receipt.exists():
        previous = read_json(receipt)
        if previous.get('status') == 'awaiting_resume':
            if previous.get('config_sha256') != digest(config) or not previous.get('process_identity') or process_identity(previous['pid']) != previous['process_identity']:
                raise ValueError('previous_generation_service_lost_do_not_resubmit')
            session = requests.Session(); session.trust_env = False
            if not session.get(f"http://127.0.0.1:{config['port']}/health", timeout=5).ok:
                raise ValueError('previous_generation_service_not_ready')
            try:
                yield
            except UnresolvedGeneration:
                raise
            else:
                os.killpg(previous['pid'], signal.SIGTERM)
                previous['status'] = 'stopped_after_resume'
                atomic_json(receipt, previous)
            return
    idle_gpus(config["gpus"])
    port = config["port"]
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError("minimax_port_already_owned")
    verify_weights(config["weights_manifest"])
    from nav_t2v.quality_settings import lora_metadata
    lora = lora_metadata(config["lora"])
    env = command_environment(vendor, app)
    env.update(CUDA_VISIBLE_DEVICES=",".join(map(str, config["gpus"])),
        PYTHONPATH=os.pathsep.join([str(vendor), str(vendor / "third_party/h3_runtime"), str(app)]),
        PATH=str(Path(config["python"]).parent)+os.pathsep+env.get("PATH", ""),
        MINIMAX_H3_LORA_PATH=config["lora"], MINIMAX_H3_LORA_ALPHA=str(lora["effective_coefficient"]),
        MINIMAX_H3_LORA_EXPECTED_TARGETS="312", MINIMAX_H3_ROPE_ENABLE="0",
        VLLM_OMNI_ENABLE_BI_LONG_SHM_BRIDGE="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_OMNI_VIDEO_SYNC_TIMEOUT="1800", FLASHINFER_DISABLE_VERSION_CHECK="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
        NAV_T2V_QUALITY_DEBUG_ROOT=config["quality_debug_root"])
    n = str(len(config["gpus"]))
    command = [config["python"], "-m", "vllm.entrypoints.cli.main", "serve", config["model"],
        "--trust-remote-code", "--host", "127.0.0.1", "--port", str(port),
        "--num-gpus", n, "--usp", "1", "--tensor-parallel-size", n, "--ring", "1",
        "--text-encoder-tp-size", n, "--vae-patch-parallel-size", n, "--vae-parallel-mode", "tile",
        "--vae-use-tiling", "--diffusion-attention-backend", "SAGE_ATTN",
        "--init-timeout", "1800", "--stage-init-timeout", "1800", "--omni"]
    start = time.monotonic()
    state = dict(command=command, gpus=config["gpus"], lora=lora, status="starting", config_sha256=digest(config))
    with (folder / "service.log").open("ab") as log:
        p = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        state.update(pid=p.pid, process_identity=process_identity(p.pid)); atomic_json(folder / "service.json", state)
        keep = False
        try:
            session = requests.Session(); session.trust_env = False
            while time.monotonic() - start < 1800:
                if p.poll() is not None:
                    raise RuntimeError("minimax_start_failed")
                try:
                    if session.get(f"http://127.0.0.1:{port}/health", timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(3)
            else:
                raise TimeoutError("minimax_start_timeout")
            state.update(status="ready", startup_seconds=time.monotonic()-start)
            atomic_json(folder / "service.json", state)
            yield
        except UnresolvedGeneration:
            keep = True
            state.update(status='awaiting_resume', seconds=time.monotonic()-start)
            atomic_json(receipt, state)
            raise
        finally:
            if not keep and p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL);p.wait(timeout=15)
            if not keep:
                state.update(status="stopped", exit_code=p.returncode, seconds=time.monotonic()-start)
                atomic_json(folder / "service.json", state)

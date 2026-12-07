"""Lifecycle of a task-owned copy of the Demo Pi3 worker on the same host."""
import contextlib
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
import requests
from video2data.common.storage.local import atomic_json, sha256
from .gpu_runtime import gpu_environment, verify_weights

@contextlib.contextmanager
def pi3_service(config, folder):
    if not config.get('managed_service'):
        yield
        return
    if config['protocol'] not in {'demo_worker','pi3x_reconstruct'}:
        raise ValueError('pi3_managed_protocol_unsupported')
    port = int(config.get('port', 18129))
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1', port)) == 0:
            raise ValueError('pi3_port_already_owned')
    verify_weights(config['weights_manifest'])
    for row in config['source_files']:
        if sha256(row['path']) != row['sha256']:
            raise ValueError('pi3_source_hash_mismatch')
    env = gpu_environment(config)
    env.update(PI3_SERVER_HOST='127.0.0.1', PI3_SERVER_PORT=str(port),
        PI3_CKPT=config['checkpoint'], PI3_DEVICE='cuda:0', PI3_MODEL_MODE='full',
        PI3_INTERVAL=str(config.get('interval', 3)), PI3_PIXEL_LIMIT=str(config.get('pixel_limit', 200000)),
        PI3_TRAJ_FAST_HEAD='1', PI3_ENABLE_MOGE_SCALE='0', PI3_SCALE_SOURCE='none',
        PI3_WARMUP='0', PI3_API_KEY='', PYTHONUNBUFFERED='1')
    folder=Path(folder);folder.mkdir(parents=True, exist_ok=True)
    command=[config['python'], config['worker'], '--pi3-worker']
    if config['protocol']=='pi3x_reconstruct':
        runtime_config=folder/'worker_config.json'
        atomic_json(runtime_config,config)
        command=[config['python'],str(Path(__file__).with_name('pi3x_worker.py')),'--config',str(runtime_config)]
    status=dict(command=command, gpu=config.get('gpu',0), status='starting')
    began=time.monotonic()
    with (folder/'service.log').open('ab') as log:
        process=subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status['pid']=process.pid
        atomic_json(folder/'service.json',status)
        try:
            session=requests.Session();session.trust_env=False
            while time.monotonic()-began < config.get('startup_timeout',300):
                if process.poll() is not None:raise RuntimeError('pi3_worker_start_failed')
                try:
                    response=session.get(f'http://127.0.0.1:{port}/health',timeout=3)
                    if response.ok and response.json().get('status')=='ok':break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('pi3_worker_start_timeout')
            status.update(status='ready',startup_seconds=time.monotonic()-began)
            atomic_json(folder/'service.json',status)
            yield
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            status.update(status='stopped',exit_code=process.returncode,seconds=time.monotonic()-began)
            atomic_json(folder/'service.json',status)

"""Start only this loopback UI; does not manage or stop any pre-existing services."""
import json
import os
import socket
import subprocess
import sys
import argparse
from pathlib import Path
from video2data.common.storage.local import atomic_json,read_json


def main():
    base=Path('/home/ubuntu/miles-video-curation-v1')
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(base/'config.json'))
    p.add_argument('--port',type=int,default=18113);p.add_argument('--run-id');args=p.parse_args()
    cfg=read_json(args.config);run=args.run_id or read_json(Path(cfg['root'])/'latest.json')['run_id']
    port=args.port
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',port))==0:
            raise ValueError('port_already_in_use_do_not_replace_service')
    with (base/f'review-server-{port}.log').open('ab') as log:
        p=subprocess.Popen([sys.executable,'-m','video2data.video_curation','serve','--config',args.config,
            '--run-id',run,'--port',str(port)],cwd=base/'app',stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    info=dict(pid=p.pid,run_id=run,host='127.0.0.1',port=port)
    atomic_json(base/f'review-server-{port}.json',info)
    print(json.dumps(info))


if __name__=='__main__':main()

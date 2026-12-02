"""Two-minute, loopback-only synthetic UI fixture; never writes a real review."""
import argparse
import json
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from drone_pipeline.video_curation.test_curation import config
from drone_pipeline.video_curation.workflow import Workflow
from drone_pipeline.video_curation.server import handler


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18116);a=p.parse_args()
    root=Path(tempfile.mkdtemp(prefix='browser-fixture-',dir='/home/ubuntu/miles-video-curation-v1'))
    cfg=config.__wrapped__(root);worker=Workflow(cfg);result=worker.execute()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(worker.root,worker.id))
    timer=threading.Timer(120,server.shutdown);timer.start()
    print(json.dumps({'ready':True,'synthetic_test_only':True,'port':a.port,'run_id':worker.id,'root':str(root)}),flush=True)
    try:server.serve_forever()
    finally:timer.cancel();server.server_close()

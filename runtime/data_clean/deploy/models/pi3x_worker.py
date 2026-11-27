"""Task-owned Pi3X worker. RGB-only, explicit decoded frame indexes, loopback only.

Uses the pinned Pi3X source/weights from config. Model scales translations once;
we never apply metric a second time or claim metric ground truth. Dense outputs
are computed by the model but not exported as a depth/point-cloud product.
"""
import argparse
import hashlib
import importlib
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import time


def selected_indices(count, interval, maximum, policy="legacy_stride"):
    """短序列逐帧；长序列在预算内均匀覆盖。只选真实帧，不插值造点。

    legacy_stride 仅用于复跑旧配置；dense_v1 不再让短视频默认每十帧取一帧。
    """
    if count < 2 or interval < 1 or maximum < 2:
        raise ValueError('pi3x_invalid_sampling_scope')
    if policy == "dense_v1":
        n=min(count,maximum)
        return [round(i*(count-1)/(n-1)) for i in range(n)]
    if policy != "legacy_stride":raise ValueError("pi3x_unknown_sampling_policy")
    stride=max(interval,math.ceil((count-1)/(maximum-1)))
    return list(range(0,count-1,stride))+[count-1]


def checked_video(path, root, allowed_inputs=()):
    path=Path(path);root=Path(root).resolve()
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError('pi3x_input_outside_run_root')
    if not path.resolve().is_relative_to(root):
        match=next((r for r in allowed_inputs if Path(r['path']).resolve()==path.resolve()),None)
        if not match:raise ValueError('pi3x_input_outside_run_root')
        h=hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(1024*1024),b''):h.update(chunk)
        if h.hexdigest()!=match['sha256']:raise ValueError('pi3x_input_hash_mismatch')
    return path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    cfg=json.loads(Path(parser.parse_args().config).read_text())
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0,cfg['source_root'])
    Pi3X=getattr(importlib.import_module(cfg['model_module']),'Pi3X')
    model=Pi3X(use_multimodal=True).eval()
    # Full strict matching first: never ignore absent geometry/metric weights.
    model.load_state_dict(load_file(cfg['checkpoint']),strict=True)
    model.to('cuda:0')
    torch.set_num_threads(4)

    def reconstruct(path):
        started=time.monotonic()
        cap=cv2.VideoCapture(str(path));frames=[]
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                frames.append(frame)
        finally:cap.release()
        count=len(frames)
        policy=cfg.get('sampling_policy','legacy_stride')
        indexes=selected_indices(count,cfg.get('interval',10),cfg.get('max_frames',24),policy)
        height,width=frames[0].shape[:2]
        scale=math.sqrt(cfg.get('pixel_limit',160000)/(width*height))
        w=max(14,int(width*scale/14)*14);h=max(14,int(height*scale/14)*14)
        images=[]
        for i in indexes:
            im=Image.fromarray(cv2.cvtColor(frames[i],cv2.COLOR_BGR2RGB)).resize((w,h),Image.Resampling.LANCZOS)
            images.append(torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.)
        del frames
        imgs=torch.stack(images).unsqueeze(0).to('cuda:0');del images
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();inference=time.monotonic()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(imgs=imgs)
        torch.cuda.synchronize();elapsed=time.monotonic()-inference
        poses=out['camera_poses'][0].float().cpu().numpy()
        metric=float(out['metric'].float().cpu().reshape(-1)[0])
        peak=int(torch.cuda.max_memory_allocated())
        del out,imgs
        torch.cuda.empty_cache()
        return dict(model='Pi3X',revision=cfg['revision'],coordinate_convention='OpenCV camera-to-world',
            camera_poses=poses.tolist(),frame_indices=indexes,intrinsics=None,metric_scale=metric,
            metric_ground_truth=False,scale_policy='already_applied_by_model_no_second_multiplier',
            sampling=dict(policy=policy,decoded_frames=count,selected_frames=len(indexes),
                full_frame_coverage=len(indexes)==count,max_frame_gap=max(b-a for a,b in zip(indexes,indexes[1:])),
                frame_indices=indexes,width=w,height=h,
                interval=cfg.get('interval',10),max_frames=cfg.get('max_frames',24),
                first_last_included=True),
            inference_seconds=elapsed,seconds=time.monotonic()-started,peak_allocated_bytes=peak)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,value):
            data=json.dumps(value,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            self.send(200 if self.path=='/health' else 404,dict(status='ok',model='Pi3X',revision=cfg['revision']))
        def do_POST(self):
            if self.path!='/v1/reconstruct':self.send(404,dict(error='not_found'));return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=8192:raise ValueError('invalid_request_size')
                value=json.loads(self.rfile.read(length))
                path=checked_video(value['video_path'],cfg['allowed_root'],cfg.get('allowed_inputs',()))
                self.send(200,reconstruct(path))
            except Exception as error:
                print('Pi3X request failed: '+type(error).__name__,flush=True)
                self.send(500,dict(error=type(error).__name__))
    HTTPServer(('127.0.0.1',int(cfg['port'])),Handler).serve_forever()


if __name__=='__main__':main()

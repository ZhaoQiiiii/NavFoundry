"""Freeze a bounded Pi3 Demo validation configuration from an existing video run."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))

from video2data.common.storage.local import atomic_json, read_json, sha256, digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--output',required=True)
    p.add_argument('--root',required=True);p.add_argument('--sample',default='object_bypass')
    p.add_argument('--worker',default='/diff/hj/worldmodel/pipeline/model_servers/pi3_worker.py')
    p.add_argument('--python',default='/diff/miniconda3/envs/pi3-dcb/bin/python')
    p.add_argument('--checkpoint',default='/diff/workspace/dcb/Pi3/model.safetensors')
    a=p.parse_args();cfg=read_json(a.base)
    inputs=[r for r in cfg['inputs'] if r['sample_id']==a.sample or r['kind']=='spatialvid']
    if not any(r['sample_id']==a.sample for r in inputs):raise ValueError('requested_sample_missing')
    worker=Path(a.worker)
    candidates=[worker,worker.with_name('pi3_helper.py')]+sorted((worker.parent/'pi3_model').rglob('*.py'))
    source_files=[dict(path=str(f),sha256=sha256(f)) for f in candidates if '__pycache__' not in f.parts]
    folder=Path(a.output).parent;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'pi3-weights.local.json'
    atomic_json(lock,{'files':[dict(path=a.checkpoint,sha256=sha256(a.checkpoint))]})
    cfg.update(root=a.root,namespace='wfzf_layout_pi3_review_20261023',inputs=inputs,
        trajectory={'backend':'pi3'},pi3=dict(protocol='demo_worker',endpoint='http://127.0.0.1:18129/infer_traj',
        model='Pi3-Demo-full',revision='sha256:'+digest(source_files),source_files=source_files,
        weights_manifest=str(lock),checkpoint=a.checkpoint,worker=str(worker),python=a.python,
        interval=3,pixel_limit=200000,scale_source='none',gpu=0,port=18129,managed_service=True,
        startup_timeout=300,timeout_seconds=300))
    cfg.pop('upstream',None)
    atomic_json(a.output,cfg)
    print({'samples':[r['sample_id'] for r in inputs],'pi3_source_files':len(source_files),'revision':cfg['pi3']['revision']})

if __name__=='__main__':main()

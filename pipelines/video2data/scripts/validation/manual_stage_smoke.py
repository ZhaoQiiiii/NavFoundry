"""Real SpatialVID CPU-only manual smoke; each stage runs in a new process.

Never calls annotation, a trajectory model, or publication. Writes a fresh run,
never modifies the source config, input files or an earlier release.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))

from video2data.common.storage.local import atomic_json, read_json, sha256


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-config',required=True)
    p.add_argument('--root',required=True)
    p.add_argument('--namespace',required=True)
    p.add_argument('--sample-id',default='spatialvid_387a5ebc')
    args=p.parse_args()
    root=Path(args.root).resolve()
    if root.exists():raise ValueError('smoke_requires_fresh_root')
    cfg=read_json(args.source_config)
    cfg['inputs']=[s for s in cfg['inputs'] if s['sample_id']==args.sample_id]
    if len(cfg['inputs'])!=1 or cfg['inputs'][0]['kind']!='spatialvid':
        raise ValueError('spatialvid_sample_required')
    cfg.update(root=str(root),namespace=args.namespace,gpu_enabled=False,lineage_naming='zh_v1')
    config=root/'manual.local.json'
    atomic_json(config,cfg)
    prefix=[sys.executable,'-m','video2data.workflows.web_video_to_dataset']
    def invoke(action,*extra,expected=0):
        started=time.monotonic()
        environment = os.environ.copy()
        runtime = str(Path(__file__).resolve().parents[4] / 'pipelines')
        environment['PYTHONPATH'] = os.pathsep.join(filter(None, [environment.get('PYTHONPATH'), runtime]))
        r=subprocess.run(prefix+[action,'--config',str(config),*extra],text=True,capture_output=True,env=environment)
        if r.returncode!=expected:raise RuntimeError('unexpected_cli_status_'+action)
        return json.loads(r.stdout),time.monotonic()-started
    init,_=invoke('init');rid=init['run_id'];run=root/'runs'/rid
    selected=['--run-id',rid]; stages=[]
    missing,_=invoke('step',*selected,'--stage','annotation',expected=2)
    assert missing['error']=='missing_dependency_register'
    for name in ('register','quality','duplicates','analysis','source_pose','vipe'):
        output,seconds=invoke('step',*selected,'--stage',name)
        stages.append(dict(stage=name,wall_seconds=seconds,execution=output['execution'],
            samples=output['samples'],lineage=output.get('lineage_delivery')))
    manifest=run/'stages/quality.json';before=(sha256(manifest),manifest.stat().st_mtime_ns)
    reused,seconds=invoke('step',*selected,'--stage','quality')
    assert reused['reused'] and not reused['model_called']
    assert before==(sha256(manifest),manifest.stat().st_mtime_ns)
    status,_=invoke('stages',*selected)
    assert status['next_stage']=='qwen'
    assert not (run/'stages/qwen.state.json').exists()
    assert not (run/'publication.json').exists()
    report=dict(run_id=rid,root=str(root),config=str(config),sample_id=args.sample_id,
        stages=stages,missing_dependency_rejected=True,quality_reused_without_rewrite=True,
        reuse_wall_seconds=seconds,model_called=False,next_stage='qwen',status=status,
        scope='真实单样本，独立进程运行六阶段；标注、语义检查、切分、发布本次未执行')
    atomic_json(root/'manual_validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='status'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

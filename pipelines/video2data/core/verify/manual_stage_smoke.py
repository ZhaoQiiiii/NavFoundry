"""Real video-input CPU-only manual smoke; each stage runs in a new process.

Runs only register through analysis. Never calls ViPE or writes legacy exports.
Writes a fresh run, never modifies the source config, input files or an earlier release.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))

from video2data.core.shared.storage.local import atomic_json, read_json, sha256


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-config',required=True)
    p.add_argument('--root',required=True)
    p.add_argument('--namespace',required=True)
    p.add_argument('--sample-id',required=True)
    args=p.parse_args()
    root=Path(args.root).resolve()
    if root.exists():raise ValueError('smoke_requires_fresh_root')
    cfg=read_json(args.source_config)
    cfg['inputs']=[s for s in cfg['inputs'] if s['sample_id']==args.sample_id]
    if len(cfg['inputs'])!=1 or cfg['inputs'][0]['kind']!='video':
        raise ValueError('video_sample_required')
    cfg.update(root=str(root),namespace=args.namespace,gpu_enabled=False,lineage_naming='zh_v1')
    config=root/'manual.local.json'
    atomic_json(config,cfg)
    prefix=[sys.executable,'-m','video2data.core']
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
    illegal,_=invoke('step',*selected,'--stage','annotation',expected=2)
    assert illegal['error']=='unknown_stage'
    missing,_=invoke('step',*selected,'--stage','analysis',expected=2)
    assert missing['error']=='missing_dependency_register'
    for name in ('register','quality','analysis'):
        output,seconds=invoke('step',*selected,'--stage',name)
        stages.append(dict(stage=name,wall_seconds=seconds,execution=output['execution'],
            samples=output['samples'],lineage=output.get('lineage_delivery')))
    manifest=run/'stages/quality.json';before=(sha256(manifest),manifest.stat().st_mtime_ns)
    reused,seconds=invoke('step',*selected,'--stage','quality')
    assert reused['reused'] and not reused['model_called']
    assert before==(sha256(manifest),manifest.stat().st_mtime_ns)
    status,_=invoke('stages',*selected)
    assert status['next_stage']=='vipe'
    assert not (run/'stages/vipe.state.json').exists()
    report=dict(run_id=rid,root=str(root),config=str(config),sample_id=args.sample_id,
        stages=stages,missing_dependency_rejected=True,quality_reused_without_rewrite=True,
        reuse_wall_seconds=seconds,model_called=False,next_stage='vipe',status=status,
        scope='真实单样本，独立进程依次运行 register、quality、analysis；ViPE 本次未执行')
    atomic_json(root/'manual_validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='status'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

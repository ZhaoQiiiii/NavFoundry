"""多数据集批量入口：把一个计划拆成若干可独立恢复的运行。

输入：plan.json（各来源的输入清单、配置模板、输出根目录）。
输出：每组固定 config/Run ID、每阶段状态与耗时、批次汇总。
每阶段用独立 CLI 进程调用 manual.step；这里不实现画质算法、不直接调用模型。
prepare 只冻结计划，run 才计算。原始视频和已经发布的版本不能被批次重跑覆盖。
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common.storage.local import atomic_json, read_json, sha256, locked
from drone_pipeline.configs.sections import load_batch_plan, load_video_template
from drone_pipeline.tasks.registry import VIDEO_ORDER
from .manual import initialize


def prepare(plan_path):
    """把数据集计划转换为固定配置和 Run ID。
    已存在的配置内容必须相同；新的输入/参数用新的输出 root，避免混入旧批次。
    """
    plan=load_batch_plan(plan_path);base=Path(plan['root']);jobs=[]
    for group in plan['datasets']:
        cfg=load_video_template(group.get('template',plan['template']))
        inputs=read_json(group['inputs'])['inputs']
        if not 1<=len(inputs)<=64:raise ValueError('batch_group_scope_invalid')
        cfg.update(root=str(base/group['name']),namespace=group.get('namespace',group['name']+'_Caption_v1_20261026'),
            batch_limit=64,lineage_naming='zh_v2',inputs=inputs,annotation_workers=2)
        cfg['parameters'].update(segmentation_strategy='scene',scene_detector='adaptive_fade',
            adaptive_threshold=3.0,adaptive_min_content=15.,fade_threshold=12.,scene_min_frames=15,max_seconds=10.)
        # 不同来源可有不同分析时长；不再把所有数据集强行固定成一套配置。
        overrides=group.get('parameters',{})
        if set(overrides)-set(cfg['parameters']):raise ValueError('unknown_dataset_parameter')
        cfg['parameters'].update(overrides)
        # Respect the model budget frozen in the template, including audit requests.
        cfg['qwen'].setdefault('max_output_tokens',2048)
        cfg['qwen'].setdefault('truncation_retry_tokens',3072)
        cfg['dataset_group']=group['name']
        if 'pi3' in cfg:
            if cfg['pi3'].get('protocol')=='pi3x_reconstruct':
                # 新批次短视频逐帧估计；显存预算写进配置和 checkpoint 身份。
                cfg['pi3'].update(sampling_policy='dense_v1',interval=1,max_frames=128)
                sampling=group.get('pi3_sampling',{})
                if set(sampling)-{'max_frames'}:raise ValueError('unknown_pi3_sampling_override')
                cfg['pi3'].update(sampling)
                if not isinstance(cfg['pi3']['max_frames'],int) or not 2<=cfg['pi3']['max_frames']<=256:
                    raise ValueError('pi3_frame_budget_out_of_range')
            cfg['pi3']['allowed_root']=cfg['root']
            cfg['pi3']['allowed_inputs']=[dict(path=r['path'],sha256=r['sha256']) for r in inputs]
        config=base/'configs'/(group['name']+'.json')
        if config.exists() and read_json(config)!=cfg:raise ValueError('changed_batch_config_use_new_root')
        atomic_json(config,cfg)
        receipt=base/'jobs'/(group['name']+'.json')
        if receipt.exists():job=read_json(receipt)
        else:
            result=initialize(cfg)
            job=dict(name=group['name'],display_name=group.get('display_name'),config=str(config),root=cfg['root'],run_id=result['run_id'],
                     input_count=len(inputs),config_sha256=sha256(config))
            atomic_json(receipt,job)
        jobs.append(job)
    atomic_json(base/'jobs.json',dict(jobs=jobs,total_samples=sum(j['input_count'] for j in jobs)))
    return jobs


def run_group(job, stages=VIDEO_ORDER):
    """依次启动一组样本的阶段 CLI，并保存耗时与退出状态。
    已发布的组只重新验收；最终必须 full_plan_complete=True 才算该组完成。
    """
    root=Path(job['root']);status=root/'batch_status.json';receipts=[]
    if sha256(job['config'])!=job['config_sha256']:raise ValueError('batch_config_changed')
    if (root/'runs'/job['run_id']/'publication.json').exists():
        from .workflow import verify
        result=verify(root,job['run_id'],live=True)
        atomic_json(root/'batch_recheck.json',result)
        return result.get('full_plan_complete') is True
    for stage in stages:
        receipt=root/'stage_commands'/(stage+'.json')
        atomic_json(status,dict(name=job['name'],run_id=job['run_id'],stage=stage,status='running',receipts=receipts))
        started=time.monotonic()
        cmd=[sys.executable,'-m','drone_pipeline.workflows.web_video_to_dataset','step',
            '--config',job['config'],'--run-id',job['run_id'],'--stage',stage]
        result=subprocess.run(cmd,capture_output=True,text=True,env=os.environ.copy())
        try:value=json.loads(result.stdout)
        except ValueError:value={'error':'stage_returned_non_json'}
        record=dict(stage=stage,exit_code=result.returncode,seconds=time.monotonic()-started,
                    execution=value.get('execution'),samples=value.get('samples'),error=value.get('error'),
                    verification=value.get('verification'))
        atomic_json(receipt,record);receipts.append(record)
        print(json.dumps(dict(dataset=job['name'],**record),ensure_ascii=False),flush=True)
        # A failed stage cannot silently become a completed dataset.
        if result.returncode and value.get('execution')!='partial':
            atomic_json(status,dict(name=job['name'],run_id=job['run_id'],status='blocked',stage=stage,receipts=receipts))
            return False
    verified = bool(receipts and (receipts[-1].get('verification') or {}).get('full_plan_complete'))
    atomic_json(status,dict(name=job['name'],run_id=job['run_id'],status='completed' if verified else 'needs_attention',receipts=receipts))
    return verified


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','status']);p.add_argument('--plan',required=True)
    p.add_argument('--dataset');args=p.parse_args();plan=load_batch_plan(args.plan);root=Path(plan['root'])
    if args.action=='prepare':print(json.dumps(prepare(args.plan)));return
    jobs=read_json(root/'jobs.json')['jobs'];jobs=[j for j in jobs if not args.dataset or j['name']==args.dataset]
    if not jobs: p.error('没有匹配的数据集，请检查 --dataset 和计划中的 name。')
    if args.action=='status':
        print(json.dumps([dict(j,status=read_json(Path(j['root'])/'batch_status.json') if (Path(j['root'])/'batch_status.json').exists() else 'not_started') for j in jobs],ensure_ascii=False));return
    with locked(root/'batch.lock'):
        outcomes={j['name']:run_group(j) for j in jobs}
        atomic_json(root/'batch_summary.json',dict(outcomes=outcomes,all_completed=all(outcomes.values())))
    if not all(outcomes.values()):raise SystemExit(2)


if __name__=='__main__':main()

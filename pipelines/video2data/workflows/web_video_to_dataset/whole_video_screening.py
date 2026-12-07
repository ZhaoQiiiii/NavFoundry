"""Whole short clip, two calls: blind physical observation, then Prompt check.

This is a NEW experiment protocol. Windowed results remain frozen and are never
relabelled as two-call results. Development runs cannot silently become full
runs; the coordinator first records its regression review in selection.json.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import signal
import threading
import time

from video2data.common.inference.codex_cli import vision_call
from video2data.common.storage.local import atomic_json,atomic_bytes,digest,locked,read_json,sha256
from video2data.tasks.annotation.vlm_caption import prompt_video_screening as protocol
from video2data.tasks.processing.filter import prompt_video_evidence as evidence_op
from video2data.workflows.web_video_to_dataset import prompt_video_screening as base

VERSION='whole-video-two-pass-v1'
FOCUS=['gap_crossing_5667c6cbd96d','translation_1d99a5f303a3',
       'going_forward_5a5f05c85a3f','specific_shaped_trajectory_e9e978ecab82',
       'going_forward_d15fc3832f8f','gap_crossing_d533007e2698',
       'spatial_grounding_8b72df8addb2','gap_crossing_e14e0c7d9efb',
       'landing_in_objects_d4a0786cefe7','surrounding_objects_86c84ccedd6d']


def system(phase):
    text=protocol.system_prompt(phase)+'\n本次图片覆盖完整原视频，不是4秒局部窗口；真实首尾帧均已提供，帧号及PTS是原视频坐标。'
    if phase=='prompt':
        text+='\nprior_observation是同一视频在未提供生成Prompt时的独立观察，不是人工真值。先核对实际图像，再比较要求。不得为迎合Prompt修改第一步；两步有具体矛盾时保留待确认并写清楚。'
    return text


def prepare(root,baseline,repo):
    root,baseline,repo=Path(root).resolve(),Path(baseline).resolve(),Path(repo).resolve()
    evidence_op.verify_frozen(baseline,check_images=True)
    if root.exists() and any(root.iterdir()):raise ValueError('new_experiment_directory_required')
    rows=base.rows(baseline)
    for row in rows:
        row['windows']=[dict(window_id='whole_video',start_s=row['frames'][0]['pts_s'],
            end_s=row['frames'][-1]['pts_s'],frame_ids=[f['frame_id'] for f in row['frames']])]
    # Complete scene groups stay together; no answers or human reason text are
    # read here. The named regression cases were fixed before this protocol.
    groups={}
    for row in rows:groups.setdefault(row['scene_group_id'],[]).append(row)
    chosen={r['scene_group_id'] for r in rows if r['sample_id'] in FOCUS}
    count=Counter(r['task_id'] for key in chosen for r in groups[key])
    keys=sorted(groups);random.Random(42).shuffle(keys)
    for key in keys:
        if key not in chosen and any(count[r['task_id']]<3 for r in groups[key]):
            chosen.add(key);count.update(r['task_id'] for r in groups[key])
    dev=[r['sample_id'] for r in rows if r['scene_group_id'] in chosen]
    validation=[r['sample_id'] for r in rows if r['scene_group_id'] not in chosen]
    evidence_op.assert_blind(rows)
    root.mkdir(parents=True)
    atomic_bytes(root/'input.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode())
    atomic_json(root/'split.json',dict(seed=42,development=dev,validation=validation,
        development_task_counts=dict(count),scene_groups_disjoint=True,
        scope='new-protocol tuning split; not previously unseen videos'))
    atomic_json(root/'protocol.json',dict(version=VERSION,
        phases={p:system(p) for p in ['physical','prompt']},phase_order=['physical','prompt'],
        source_cadence_fps=8,whole_clip=True,baseline_calls_per_model=720,
        prior_observation='same_sample_blind_pass_only',
        human_confirmation_required=True,training_eligible=False))
    for name in ['common','video2data','core','deploy']:
        for p in (repo/name).rglob('*'):
            if p.is_file() and p.suffix in {'.py','.json','.yaml','.yml'} and '__pycache__' not in p.parts:
                q=root/'code'/p.relative_to(repo);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    frozen=read_json(baseline/'FROZEN.json')
    frozen.update(schema_version=VERSION,input_sha256=sha256(root/'input.jsonl'),
        protocol_sha256=sha256(root/'protocol.json'),code_sha256=evidence_op.code_identity(root/'code'),
        workflow_sha256=sha256(root/'code'/Path(__file__).relative_to(repo)),
        split_sha256=sha256(root/'split.json'),baseline_input_sha256=read_json(baseline/'FROZEN.json')['input_sha256'],
        baseline_root=str(baseline),windows=360,actual_model_calls=0)
    atomic_json(root/'FROZEN.json',frozen)
    return dict(total=360,development=len(dev),validation=len(validation),
                frames=frozen['frame_count'],baseline_calls_per_model=720)


def verify_runtime(root):
    root=Path(root);frozen=evidence_op.verify_frozen(root)
    if sha256(__file__)!=frozen['workflow_sha256'] or sha256(root/'split.json')!=frozen['split_sha256']:
        raise ValueError('wholeclip_runtime_or_split_changed')
    return frozen


def execute(root,lane,row,phase,observation=None):
    model=protocol.MODELS[lane];frames=row['frames'];window=row['windows'][0]
    user=json.loads(protocol.user_prompt(row,window,frames,phase).split('\n',1)[1])
    if phase=='prompt':
        if observation is None:raise ValueError('blind_observation_required')
        user['prior_observation']=observation
    schema=protocol.output_schema([f['source_frame'] for f in frames])
    signature=digest(dict(version=VERSION,model=model,system=system(phase),user=user,schema=schema,
                          image_sha256=[f['sha256'] for f in frames],effort='medium',neutral_context=True))
    parent=Path(root)/'models'/lane/'calls'/row['sample_id']/'whole_video'/phase
    cached=base.cached(parent,signature)
    if cached is not None:return cached
    attempts=list(parent.glob('attempt_*'))
    if len(attempts)>=3:return read_json(parent/'latest.json')['result']
    folder=parent/f'attempt_{len(attempts)+1:03d}';parent.mkdir(parents=True,exist_ok=True)
    active=Path(root)/'models'/lane/'active'/f'{threading.get_native_id()}.json'
    atomic_json(active,dict(sample_id=row['sample_id'],window_id='whole_video',phase=phase,
        started_at=time.time(),scheduler_pid=os.getpid(),expected_model=model,image_count=len(frames)))
    result=dict(execution='failed',sample_id=row['sample_id'],window_id='whole_video',phase=phase,
                judgment=None,training_eligible=False,workflow=VERSION)
    started=time.monotonic()
    try:
        for f in frames:
            if sha256(f['path'])!=f['sha256']:raise ValueError('wholeclip_evidence_changed')
        value,receipt=vision_call(folder,model,system(phase)+'\n以下为待分析数据：\n'+json.dumps(user,ensure_ascii=False),
                                 [f['path'] for f in frames],schema,timeout=600,neutral_context=True)
        parsed=protocol.parse(value,frames,phase,row)
        result.update(execution='succeeded',judgment=parsed,identity=receipt['identity'],usage=receipt.get('usage'))
    except Exception as exc:
        text=str(exc);result['error']=text if text.replace('_','').isalnum() and len(text)<100 else type(exc).__name__
    finally:active.unlink(missing_ok=True)
    folder.mkdir(exist_ok=True)
    atomic_json(folder/'request.json',dict(signature=signature,version=VERSION,model=model,phase=phase,
        system=system(phase),user=user,schema=schema,evidence=frames,
        labels_in_input=False,peer_model_answers_in_input=False,prior_same_sample_only=phase=='prompt'))
    result['seconds']=time.monotonic()-started;atomic_json(folder/'result.json',result)
    artifacts=[dict(path=str(p.relative_to(parent)),sha256=sha256(p)) for p in folder.glob('*.json')]
    atomic_json(parent/'latest.json',dict(signature=signature,result=result,artifacts=artifacts))
    return result


def run(root,lane,cohort='development',workers=4):
    root=Path(root).resolve();frozen=verify_runtime(root)
    if lane not in {'luna','terra'} or not 1<=workers<=4:raise ValueError('wholeclip_cli_concurrency_invalid')
    split=read_json(root/'split.json');ids=set(split['development'])
    if cohort=='full':
        gate=read_json(root/'selection.json')
        if gate.get('approved_for_full_experiment') is not True or gate.get('protocol_sha256')!=frozen['protocol_sha256']:
            raise ValueError('development_regression_review_required')
        ids={r['sample_id'] for r in base.rows(root)}
    selected=[r for r in base.rows(root) if r['sample_id'] in ids]
    # Put fixed diagnostics first, including an eight-second case: this tests
    # 65-image support immediately instead of silently thinning the evidence.
    selected.sort(key=lambda r:(FOCUS.index(r['sample_id']) if r['sample_id'] in FOCUS else 999,r['sample_id']))
    directory=root/'models'/lane;stopping=threading.Event()
    for sig in [signal.SIGUSR1,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda s,f:stopping.set())
    with locked(directory/'worker.lock'):
        state=dict(status='running',pid=os.getpid(),lane=lane,workers=workers,cohort=cohort,
            selected_samples=len(selected),dataset_total=360,started_at=time.time(),workflow=VERSION,
            protocol_sha256=frozen['protocol_sha256'],blind_first=True)
        atomic_json(directory/'execution.json',state)
        def process(row):
            if stopping.is_set():return
            observation=execute(root,lane,row,'physical')
            if observation['execution']=='succeeded' and not stopping.is_set():
                execute(root,lane,row,'prompt',observation['judgment'])
        try:
            for pass_number in range(1,4):
                pending=[r for r in selected if base.sample_results(root,lane,r)['execution']!='succeeded']
                if not pending or stopping.is_set():break
                state['pass_number']=pass_number;atomic_json(directory/'execution.json',state)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fs=[pool.submit(process,r) for r in pending]
                    for future in as_completed(fs):
                        future.result();summary=base.report(root,lane)
                        done=sum(base.sample_results(root,lane,r)['execution']=='succeeded' for r in selected)
                        state.update(completed=done,updated_at=time.time(),status='draining' if stopping.is_set() else 'running')
                        atomic_json(directory/'execution.json',state)
                        print(f'{lane} two-pass {cohort} {done}/{len(selected)} workers={workers}',flush=True)
            done=sum(base.sample_results(root,lane,r)['execution']=='succeeded' for r in selected)
            state.update(completed=done,finished_at=time.time(),status='paused' if stopping.is_set() else
                ('waiting_regression_review' if cohort=='development' and done==len(selected) else
                 'completed' if cohort=='full' and done==360 else 'partial'))
            atomic_json(directory/'execution.json',state);base.report(root,lane)
            return state
        except BaseException as exc:
            state.update(status='interrupted',error=type(exc).__name__);atomic_json(directory/'execution.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--lane',choices=['luna','terra']);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cohort',choices=['development','full'],default='development');a=p.parse_args()
    if a.command=='prepare':result=prepare(a.root,a.baseline,base.repo_root())
    else:result=run(a.root,a.lane,a.cohort,a.workers)
    print(json.dumps(result,ensure_ascii=False))

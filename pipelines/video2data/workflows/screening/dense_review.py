"""Resumable second pass for all previously unresolved sample/version pairs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from video2data.common.inference.codex_cli import vision_call
from video2data.common.storage.local import atomic_json, atomic_bytes, digest, locked, read_json, sha256
from video2data.tasks.annotation.vlm_caption import dense_review as policy
from video2data.tasks.annotation.vlm_caption import dense_review_windows
from video2data.tasks.annotation.vlm_caption import dense_review_normalize
from video2data.tasks.processing.filter import dense_review_evidence as evidence
from . import prompt_video_screening as baseline

ENDPOINTS=dict(deepseek1017='http://119.45.181.200:8006/v1/chat/completions',
               qwen38='https://175.178.162.198:8070/v1/chat/completions')
REPO=Path(__file__).resolve().parents[3]


@contextmanager
def index_lock(path):
    """Serialize brief index writes while leaving duplicate lane starts rejected."""
    with path.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def sources(path):
    return {r['sample_id']:r for r in (json.loads(s) for s in Path(path).read_text().splitlines())}


def code_digest(directory):
    return digest([(str(p.relative_to(directory)),sha256(p)) for p in sorted(directory.rglob('*'))
                   if p.suffix in {'.py','.json','.yaml','.yml'} and p.is_file() and '__pycache__' not in p.parts])


def prepare(root, config):
    if root.exists() and any(root.iterdir()):raise ValueError('new_dense_run_directory_required')
    runs=[r for r in read_json(config)['runs'] if r['lane'] in baseline.protocol.MODELS and r['lane']!='qwen35_4b']
    inputs={}
    for path in {r['root'] for r in runs}:
        p=Path(path);i=p/'input.jsonl'
        if sha256(i)!=read_json(p/'FROZEN.json')['input_sha256']:raise ValueError('baseline_input_changed')
        for sid,row in sources(i).items():
            if sid in inputs and any(inputs[sid][k]!=row[k] for k in ('source_sha256','prompt_sha256')):
                raise ValueError('baseline_source_identity_mismatch')
            inputs[sid]=row
    root.mkdir(parents=True,exist_ok=True)
    atomic_bytes(root/'input.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in inputs.values()).encode())
    for name in ['common','video2data','core','deploy']:
        for p in (REPO/name).rglob('*'):
            if p.is_file() and p.suffix in {'.py','.json','.yaml','.yml'} and '__pycache__' not in p.parts:
                target=root/'code'/p.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    atomic_json(root/'FROZEN.json',dict(protocol=policy.VERSION,system=policy.SYSTEM,runs=runs,
        input_sha256=sha256(root/'input.jsonl'),code_sha256=code_digest(root/'code'),
        native_concurrency=2,remote_concurrency_per_model=2,attempt_limit=2,training_eligible=False))
    return sync(root)


def sync(root):
    """Freeze newly completed pending entries without replacing existing jobs."""
    plan=read_json(root/'FROZEN.json');jobs=[]
    for run in plan['runs']:
        lane=Path(run['root'])/'models'/run['lane']
        index=read_json(lane/'index.json')
        for row in index['rows']:
            if row['execution']!='succeeded' or row['status']!='review':continue
            sid=row['sample_id'];folder=root/'jobs'/run['id']/sid;p=folder/'input.json'
            if not p.exists():
                old=[]
                for f in sorted((lane/'calls'/sid).glob('**/latest.json')):
                    saved=read_json(f);result=saved['result']
                    if result['execution']!='succeeded':raise ValueError('incomplete_baseline_review')
                    old.append(dict(phase=result['phase'],window_id=result['window_id'],
                                    judgment=result['judgment'],artifact_sha256=sha256(f)))
                if len(old)!=row['expected_calls']:raise ValueError('baseline_call_coverage_mismatch')
                atomic_json(p,dict(version=run['id'],title=run['title'],lane=run['lane'],model=run['model'],
                    sample_id=sid,source_sha256=row['source_sha256'],questions=policy.questions(old),
                    original_findings=row['findings'],original_calls=old,original_status='review'))
            jobs.append(p)
    return sorted(jobs,key=lambda p:(not p.parent.parent.name.startswith('whole_'),
                                     p.parent.parent.name!='whole_terra',str(p)))


def artifact_set(folder):
    return {p.name:sha256(p) for p in sorted(folder.glob('*.json'))}


def window_calls(folder, job, req, frames, crops):
    """Resume successful windows and keep the raw response for every window."""
    reports=[]; manifests=[]; actual=None
    requirements=[r['id'] for r in req['requirements']]
    for name,images in dense_review_windows.batches(frames,crops):
        system=policy.SYSTEM.replace('全部连续原帧','本次指定的原帧') + (
            '\n这是全片概览，结合首尾检查整体动作。无法看清局部变化时不要猜。'
            if name=='overview' else
            '\n这只是全片中的连续原帧窗口，主要查局部变化。发生在窗口外的动作、'
            '首尾要求标 not_applicable；窗口内看不清的具体疑点才标 insufficient。'
            '不要因当前窗口没覆盖完整动作而判不符。')
        user=dict(req,window=name,attachment_order=[
            {k:f[k] for k in ('source_frame','pts_s','view')} for f in images])
        ids=sorted({f['source_frame'] for f in images})
        schema=policy.schema(ids,list(job['questions']),requirements)
        key=digest(dict(system=system,user=user,model=job['model'],schema=schema,
                        images=[f['sha256'] for f in images]))
        directory=folder/'calls'/name
        saved=directory/'validated.json'
        if saved.exists():
            record=read_json(saved)
            if record['signature']!=key:raise ValueError('dense_window_input_changed')
            run=directory/record['attempt']
            if artifact_set(run)!=record['artifacts']:raise ValueError('dense_window_artifact_changed')
            parsed=record['judgment'];actual=record['actual_model']
        else:
            attempts=sorted(directory.glob('attempt_*'),reverse=True)
            for run in attempts:
                if not (run/'response.json').is_file() or read_json(run/'request.json')['signature']!=key:continue
                receipt=read_json(run/'receipt.json')
                response=read_json(run/'response.json')
                if not receipt['identity_verified'] or response['model']!=job['model']:continue
                choice=response['choices'][0]
                if choice.get('finish_reason')=='length':continue
                try:
                    raw=choice['message']['content']
                    parsed=dense_review_normalize.parse(raw,ids,list(job['questions']),requirements)['judgment']
                except (ValueError,TypeError):continue
                break
            else:
                n=len(attempts)+1
                if n>2:raise ValueError('dense_window_retry_budget_exhausted')
                run=directory/f'attempt_{n:03d}'
                run.mkdir(parents=True)
                atomic_json(run/'request.json',dict(system=system,user=user,schema=schema,model=job['model'],
                    evidence=images,signature=key,human_labels_in_request=False,peer_answers_in_request=False))
                try:
                    raw,receipt=baseline.maas_call(run,job['model'],system,json.dumps(user,ensure_ascii=False),
                                                      images,schema,endpoint=ENDPOINTS[job['lane']])
                    parsed=dense_review_normalize.parse(raw,ids,list(job['questions']),requirements)['judgment']
                except Exception as exc:
                    atomic_json(run/'error.json',dict(code=type(exc).__name__))
                    raise
            actual=receipt['actual_model']
            record=dict(signature=key,attempt=run.name,artifacts=artifact_set(run),judgment=parsed,actual_model=actual,
                        normalization='conservative_structural_v1')
            atomic_json(saved,record)
        reports.append((name,parsed))
        manifests.append(dict(window=name,result=str(saved),sha256=sha256(saved),frame_ids=ids))
    return dense_review_windows.merge(reports,list(job['questions'])),actual,manifests


def run_one(root, job_path, row):
    job=read_json(job_path);folder=job_path.parent;latest=folder/'result.json'
    if latest.exists():
        prior=read_json(latest)
        if prior['execution']=='succeeded':
            if prior['job_sha256']!=sha256(job_path) or artifact_set(folder/prior['attempt'])!=prior['artifacts']:
                raise ValueError('dense_completed_artifact_changed')
            return prior
    frames=evidence.prepare(row,root/'evidence'/row['sample_id'])
    # Frame folders are shared by versions; crop selection is version-specific.
    crop_path=folder/'crops.json'
    if crop_path.exists():
        crops=read_json(crop_path)
        if any(sha256(f['path'])!=f['sha256'] for f in crops):raise ValueError('dense_crop_changed')
    else:
        crops=evidence.fixed_crops(frames,job['original_findings'],folder/'crops')
        atomic_json(crop_path,crops)
    images=frames+crops
    clauses=policy.requirements(row);ids=[f['source_frame'] for f in frames]
    req=dict(instruction=row['instruction'],generation_prompt=row['video_prompt'],requirements=clauses,
             source_reference_image='missing; frame 0 is from generated video',questions=job['questions'],
             old_findings=[{k:v for k,v in f.items() if k not in {'quote'}} for f in job['original_findings'][:20]],
             attachment_order=[{k:f[k] for k in ('source_frame','pts_s','view')} for f in images])
    schema=policy.schema(ids,list(job['questions']),[r['id'] for r in clauses])
    user=json.dumps(req,ensure_ascii=False);attempts=len(list(folder.glob('attempt_*')))
    # An extra aggregate attempt can re-read old replies, but a service window
    # still permits no more than two requests in total.
    limit=3 if job['lane'] in ENDPOINTS and (folder/'previous_failures').exists() else 2
    for n in range(attempts+1,limit+1):
        attempt=folder/f'attempt_{n:03d}';started=time.monotonic()
        result=dict(execution='failed',sample_id=row['sample_id'],version=job['version'],model=job['model'],
                    training_eligible=False,job_sha256=sha256(job_path),attempt=attempt.name,
                    dense_frame_count=len(frames),crop_count=len(crops),native_fps=row['source_fps'])
        try:
            if job['lane'] in ENDPOINTS:
                attempt.mkdir()
                value,actual,manifests=window_calls(folder,job,req,frames,crops)
                atomic_json(attempt/'windows.json',manifests)
                result['window_count']=len(manifests)-1
            else:
                value,receipt=vision_call(attempt,job['model'],policy.SYSTEM+'\n'+user,
                    [f['path'] for f in images],schema,timeout=900,neutral_context=True)
                actual=receipt['identity']['actual']
            result.update(policy.parse(value,ids,list(job['questions']),[r['id'] for r in clauses]),
                          execution='succeeded',actual_model=actual)
        except Exception as exc:
            msg=str(exc)
            result['error']=msg if msg.replace('_','').isalnum() and len(msg)<100 else type(exc).__name__
        attempt.mkdir(exist_ok=True)
        atomic_json(attempt/'request.json',dict(system=policy.SYSTEM,user=req,schema=schema,
            model=job['model'],evidence=images,human_labels_in_request=False,peer_answers_in_request=False,
            source_sha256=row['source_sha256'],prompt_sha256=row['prompt_sha256']))
        result['seconds']=time.monotonic()-started;result['artifacts']=artifact_set(attempt)
        atomic_json(latest,result)
        if result['execution']=='succeeded':return result
        if result.get('error') in {'maas_http_400','maas_http_401','maas_http_403','maas_http_413',
                                   'maas_credential_environment_missing','maas_actual_model_mismatch'}:break
    return read_json(latest)


def publish(root,jobs):
    rows=[];status=Counter()
    for p in jobs:
        job=read_json(p);file=p.parent/'result.json'
        result=read_json(file) if file.exists() else {}
        status[result.get('decision') if result.get('execution')=='succeeded' else
               'failed' if result else 'queued']+=1
        rows.append(dict(sample_id=job['sample_id'],version=job['version'],title=job['title'],
            lane=job['lane'],model=job['model'],checks=list(job['questions']),**{k:result[k] for k in
            ('execution','decision','basis','error','dense_frame_count','crop_count','native_fps','window_count','seconds') if k in result}))
    out=dict(updated_at=datetime.now(timezone.utc).isoformat(),total=len(rows),counts=dict(status),rows=rows)
    atomic_json(root/'index.json',out)
    return {k:v for k,v in out.items() if k!='rows'}


def run(root,pilot=False,lanes=None):
    frozen=read_json(root/'FROZEN.json')
    if root/'code'!=REPO or code_digest(REPO)!=frozen['code_sha256'] or sha256(root/'input.jsonl')!=frozen['input_sha256']:
        raise ValueError('use_frozen_dense_review_code')
    rows=sources(root/'input.jsonl')
    with locked(root/'worker.lock'):
        while True:
            jobs=sync(root);publish(root,jobs);pending=[];verified=set()
            selected=[(p,read_json(p)) for p in jobs]
            for p,j in selected:
                if lanes and j['lane'] not in lanes:continue
                result=p.parent/'result.json'
                if result.exists():
                    r=read_json(result)
                    if r['execution']=='succeeded':
                        if (r['job_sha256']!=sha256(p) or
                            artifact_set(p.parent/r['attempt'])!=r['artifacts']):
                            raise ValueError('dense_completed_artifact_changed')
                        verified.add(j['lane'])
                    continue
                pending.append((p,j))
            if pilot:
                # Test the longest available clip for each model before scaling.
                groups={}
                for p,j in pending:
                    k=j['lane']
                    if k in verified:continue
                    if k not in groups or rows[j['sample_id']]['source_frame_count']>rows[groups[k][1]['sample_id']]['source_frame_count']:
                        groups[k]=(p,j)
                pending=list(groups.values())
            else:
                pending=[(p,j) for p,j in pending if j['lane'] in verified]
            atomic_json(root/'execution.json',dict(pid=os.getpid(),status='running',pilot=pilot,
                                                 queued=len(pending),started_at=time.time()))
            if pending:
                with ThreadPoolExecutor(max_workers=2) as native,ThreadPoolExecutor(max_workers=2) as deep,ThreadPoolExecutor(max_workers=2) as qwen:
                    pools={'terra':native,'luna':native,'deepseek1017':deep,'qwen38':qwen}
                    futures={}
                    for p,j in pending:
                        futures[pools[j['lane']].submit(run_one,root,p,rows[j['sample_id']])]=p
                    for f in as_completed(futures):
                        p=futures[f]
                        try:
                            r=f.result();print(json.dumps({k:r.get(k) for k in ('sample_id','version','execution','decision','error','seconds','dense_frame_count')},ensure_ascii=False),flush=True)
                        except Exception as exc:
                            if not (p.parent/'result.json').exists():
                                atomic_json(p.parent/'result.json',dict(execution='failed',error=type(exc).__name__))
                        publish(root,jobs)
            if pilot or not verified:break
            if not any(read_json(Path(r['root'])/'models'/r['lane']/'execution.json').get('status') in {'running','draining'} for r in frozen['runs']):break
            time.sleep(20)
        index=publish(root,sync(root))
        atomic_json(root/'execution.json',dict(pid=os.getpid(),status='pilot_returned' if pilot else
            'partial' if index['counts'].get('failed') or index['counts'].get('queued') else 'completed',
            pilot=pilot,finished_at=time.time(),**index))
        return index


def recoverable_failures(root,lane):
    """Archive format failures before a single resumed run; retain all raw replies."""
    recoverable={'review_checks_missing_or_duplicate','unclear_basis_mismatch',
                 'reject_without_ground','review_evidence_missing','review_requirement_missing',
                 'problem_without_supported_basis','ValidationError'}
    count=0
    for p in root.glob('jobs/*/*/result.json'):
        job=read_json(p.parent/'input.json')
        if job['lane']!=lane:continue
        result=read_json(p)
        if result['execution']!='failed' or result.get('error') not in recoverable:continue
        if not any(p.parent.glob('calls/*/*/response.json')):continue
        archive=p.parent/'previous_failures';target=archive/'result_before_normalization.json'
        if target.exists():continue
        archive.mkdir(exist_ok=True);p.replace(target);count+=1
    return count


def advance(root,lane,recover=False):
    """Pilot and drain one lane without blocking the other models."""
    frozen=read_json(root/'FROZEN.json')
    if root/'code'!=REPO or code_digest(REPO)!=frozen['code_sha256'] or sha256(root/'input.jsonl')!=frozen['input_sha256']:
        raise ValueError('use_frozen_dense_review_code')
    rows=sources(root/'input.jsonl')
    state=root/f'execution_{lane}.json'

    def refresh():
        with index_lock(root/'index.lock'):
            jobs=sync(root);publish(root,jobs)
        return [p for p in jobs if read_json(p)['lane']==lane]

    def execute(p):
        try:
            r=run_one(root,p,rows[p.parent.name])
        except Exception as exc:
            r=dict(execution='failed',error=type(exc).__name__,sample_id=p.parent.name)
            if not (p.parent/'result.json').exists():atomic_json(p.parent/'result.json',r)
        print(json.dumps({k:r.get(k) for k in ('sample_id','version','execution','decision','basis',
            'error','seconds','dense_frame_count','window_count')},ensure_ascii=False),flush=True)
        refresh()
        return r

    with locked(root/f'worker_{lane}.lock'):
        if recover:
            print(json.dumps(dict(archived_format_failures=recoverable_failures(root,lane))),flush=True)
        jobs=refresh()
        results=[(p,read_json(p.parent/'result.json')) for p in jobs if (p.parent/'result.json').exists()]
        completed=[(p,r) for p,r in results if r['execution']=='succeeded']
        for p,r in completed:
            if r['job_sha256']!=sha256(p) or r['artifacts']!=artifact_set(p.parent/r['attempt']):
                raise ValueError('dense_completed_artifact_changed')
        pending=[p for p in jobs if not (p.parent/'result.json').exists()]
        atomic_json(state,dict(pid=os.getpid(),status='running',pilot=not completed,updated_at=time.time()))
        if not completed and pending:
            pilot=max(pending,key=lambda p:rows[p.parent.name]['source_frame_count'])
            if execute(pilot)['execution']!='succeeded':
                atomic_json(state,dict(pid=os.getpid(),status='pilot_failed',updated_at=time.time()))
                return
        while True:
            atomic_json(state,dict(pid=os.getpid(),status='running',pilot=False,updated_at=time.time()))
            pending=[p for p in refresh() if not (p.parent/'result.json').exists()]
            slots=2 if lane in ENDPOINTS else 1
            fatal={'maas_http_400','maas_http_401','maas_http_403','maas_http_413',
                   'maas_credential_environment_missing','maas_actual_model_mismatch'}
            with ThreadPoolExecutor(max_workers=slots) as pool:
                for i in range(0,len(pending),slots):
                    tasks=[pool.submit(execute,p) for p in pending[i:i+slots]]
                    if any(r.get('error') in fatal for r in [t.result() for t in tasks]):
                        atomic_json(state,dict(pid=os.getpid(),status='provider_blocked',updated_at=time.time()))
                        return
            if not any(read_json(Path(r['root'])/'models'/lane/'execution.json').get('status') in {'running','draining'}
                       for r in frozen['runs'] if r['lane']==lane):
                atomic_json(state,dict(pid=os.getpid(),status='drained',updated_at=time.time()))
                refresh()
                return
            time.sleep(20)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','pilot','advance'])
    p.add_argument('--root',required=True,type=Path);p.add_argument('--config')
    p.add_argument('--lane',action='append',choices=['terra','luna',*ENDPOINTS])
    p.add_argument('--recover-format-failures',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.command=='prepare':
        jobs=prepare(root,a.config);result=publish(root,jobs)
    elif a.command=='advance':
        if len(a.lane or [])!=1:p.error('advance requires exactly one --lane')
        advance(root,a.lane[0],a.recover_format_failures);return
    else:result=run(root,a.command=='pilot',a.lane)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()

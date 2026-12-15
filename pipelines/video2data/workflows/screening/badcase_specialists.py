"""五路专项检查：准备、单路运行、汇总、验收、发布均可单独启动。

源视频及旧发布包只读；这是 annotation 的补充实验，不改变原七类职责和
先对齐/标注、后切片的顺序。失败有独立记录；断线只补血缘，不重跑模型。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import statistics
import json,os,time,uuid,subprocess,sys
from pathlib import Path
import cv2
from video2data.common.storage.local import atomic_json,read_json,sha256,digest,locked
from video2data.common.io.video import sample_indices
from video2data.common.lineage.client import Outbox,make_event,query_run,validate_event
from video2data.configs.sections import load_task_settings
from video2data.tasks.annotation.vlm_caption import badcase_specialists as op
from video2data.tasks.annotation.vlm_caption import badcase_evidence as ev

DEFAULT=Path(__file__).resolve().parents[4]/'pipelines/video2data/configs/base.yaml'

def code_hash():return digest([sha256(Path(__file__)),sha256(Path(op.__file__)),sha256(Path(ev.__file__))])

def config(root):return read_json(Path(root)/'input.json')

def stage(root,key,title,inputs):
    """同一阶段保持原 Run；完成后重放事件，不能再次执行并覆盖结果。"""
    root=Path(root);cfg=config(root);folder=root/'lineage'/key;folder.mkdir(parents=True,exist_ok=True)
    statefile=folder/'state.json';box=Outbox(folder/'outbox',cfg['lineage_endpoint'])
    if statefile.exists():state=read_json(statefile)
    else:
        state=dict(run_id=str(uuid.uuid4()),namespace=cfg['namespace'],job_name=title,batch_id=root.name,code_sha256=cfg['code_sha256'],
            parameters=dict(settings=cfg['settings'],stage=key,model_revision=cfg['model']['revision']),stage=key,processing_status='running',input_dataset=inputs[0]['name'])
        atomic_json(statefile,state)
    # 先保存 Run，再检查 outbox，涵盖写状态后、入队前崩溃的情况。
    if not list((folder/'outbox').glob('sent/*.json')) and not list((folder/'outbox').glob('pending/*.json')):
        event=make_event(state,'START');event['inputs']=inputs;validate_event(event);box.enqueue(event)
    box.drain();return folder,state,box

def complete(root,key,title,inputs,manifest):
    folder,state,box=stage(root,key,title,inputs);checksum=sha256(manifest)
    old=folder/'complete.json';output=dict(namespace=state['namespace'],name=title+'__'+checksum[:12])
    if old.exists():
        done=read_json(old)
        if done['sha256']!=checksum:raise ValueError('completed_stage_content_changed')
    else:
        state.update(processing_status='succeeded',manifest_uri=Path(manifest).resolve().as_uri(),manifest_sha256=checksum)
        event=make_event(state,'COMPLETE',output['name']);event['inputs']=inputs;validate_event(event)
        # 恢复时同一 COMPLETE 原事件可重放，不造新事件时间。
        pending=folder/'completion_event.json'
        if pending.exists():event=read_json(pending)
        else:atomic_json(pending,event)
        box.enqueue(event);atomic_json(old,dict(sha256=checksum,output=output,run_id=state['run_id']))
    box.drain();return output

def output_ref(root,key):return read_json(Path(root)/'lineage'/key/'complete.json')['output']

def require_current(root):
    cfg=config(root)
    if cfg['code_sha256']!=code_hash():raise ValueError('code_changed_use_frozen_snapshot_or_new_output')
    return cfg

def prepare(root,plan,settings_path=DEFAULT,ids=None,limit=None,preset=None):
    settings=load_task_settings(settings_path,'badcase_specialists',preset)
    if settings.get('evidence_protocol') not in {None,ev.PROTOCOL}:raise ValueError('unsupported_evidence_protocol_use_frozen_snapshot')
    if not 1<=settings['max_frames']<=48 or not 1<=settings['sample_fps']<=10:raise ValueError('invalid_sampling_config')
    if settings.get('evidence_protocol') == ev.PROTOCOL:
        if not 2<=settings['verification_max_frames']<=64 or not 1<=settings['verification_fps']<=12:
            raise ValueError('invalid_verification_sampling')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    jobs=read_json(Path(read_json(plan)['root'])/'jobs.json')['jobs'];rows=[];refs=[];models=[];endpoints=set()
    for job in jobs:
        run=Path(job['root'])/'runs'/job['run_id'];pub=read_json(run/'publication.json');folder=Path(job['root'])/'published'/pub['dataset_version'];cfg=read_json(job['config']);models.append(cfg['qwen']);endpoints.add(cfg['lineage_endpoint'])
        events=[read_json(p) for p in (run/'outbox').glob('*/*.json') if p.parent.name in {'sent','pending'}]
        events=[e for e in events if e['eventType']=='COMPLETE' and e['run'].get('facets',{}).get('drone_execution',{}).get('stage')=='publish']
        if len(events)!=1:raise ValueError('source_publish_event_ambiguous')
        refs.append({k:events[0]['outputs'][0][k] for k in ('namespace','name')})
        for line in (folder/'samples.jsonl').read_text().splitlines():
            r=json.loads(line)
            if ids and r['sample_id'] not in ids:continue
            rows.append(dict(sample_id=r['sample_id'],dataset=job['name'],task=job.get('display_name',job['name']),source=r['source'],pts=r['quality']['pts'],
                source_dataset={k:events[0]['outputs'][0][k] for k in ('namespace','name')},source_publication=pub['dataset_version'],source_run=job['run_id'],caption=' '.join(a.get('observation',{}).get('caption','') for a in (r.get('caption') or r.get('qwen') or {}).get('results',[]))))
    rows=sorted(rows,key=lambda r:(r['dataset'],r['sample_id']))
    if limit:rows=rows[:limit]
    if not rows or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('invalid_sample_selection')
    if ids and set(ids)!={r['sample_id'] for r in rows}:raise ValueError('requested_sample_missing')
    refs=list({digest(r['source_dataset']):r['source_dataset'] for r in rows}.values())
    if len(endpoints)!=1 or len({digest(m) for m in models})!=1:raise ValueError('mixed_model_or_lineage_config')
    cfg=dict(schema='badcase-specialists-v1',namespace=root.name.replace('-','_'),settings=settings,model=models[0],lineage_endpoint=endpoints.pop(),
        rows=rows,source_datasets=refs,code_sha256=code_hash())
    if (root/'input.json').exists():
        if digest(config(root))!=digest(cfg):raise ValueError('input_config_changed_new_output_required')
    else:atomic_json(root/'input.json',cfg)
    stage(root,'prepare','01-准备专项检查原帧',refs)
    started=time.monotonic();prepared=[];cv2.setNumThreads(1)
    for r in rows:
        sid=r['sample_id'];dest=root/'samples'/sid;dest.mkdir(parents=True,exist_ok=True);path=dest/'prepared.json'
        if sha256(r['source']['path'])!=r['source']['sha256']:raise ValueError('source_video_hash_changed')
        if path.exists():
            v=read_json(path)
            if not all(Path(e['path']).is_file() and sha256(e['path'])==e['sha256'] for e in v['evidence']+v.get('verification_evidence',[])):raise ValueError('prepared_evidence_changed')
        else:
            indices=sample_indices(r['pts'],rate=settings['sample_fps'],limit=settings['max_frames'])
            verification_indices=sample_indices(r['pts'],rate=settings['verification_fps'],limit=settings['verification_max_frames']) if settings.get('evidence_protocol') == ev.PROTOCOL else []
            want=set(indices+verification_indices);cap=cv2.VideoCapture(r['source']['path']);all_evidence=[];t=time.monotonic();frame=0
            try:
                while frame<=max(want):
                    ok,img=cap.read()
                    if not ok:raise ValueError('source_frame_decode_failed')
                    if frame in want:
                        p=dest/f'frame_{frame:06d}.jpg'
                        if not cv2.imwrite(str(p),img):raise ValueError('evidence_write_failed')
                        all_evidence.append(dict(frame=frame,pts=r['pts'][frame],path=str(p.resolve()),sha256=sha256(p)))
                    frame+=1
            finally:cap.release()
            v=dict(sample_id=sid,source_sha256=r['source']['sha256'],evidence=[e for e in all_evidence if e['frame'] in indices],seconds=time.monotonic()-t)
            if verification_indices:v['verification_evidence']=[e for e in all_evidence if e['frame'] in verification_indices]
            atomic_json(path,v)
        prepared.append(v)
    manifest=root/'prepared.json';atomic_json(manifest,dict(samples=prepared,settings=settings))
    complete(root,'prepare','01-准备专项检查原帧',refs,manifest)
    atomic_json(root/'prepare_timing.json',dict(seconds=time.monotonic()-started,samples=len(rows)))
    summarize(root);return len(rows)

def run_lane_sample(root,row,lane,cfg,retry_failed=False):
    dest=Path(root)/'samples'/row['sample_id'];prepared=read_json(dest/'prepared.json');folder=dest/lane;folder.mkdir(exist_ok=True)
    signature=digest(dict(code=cfg['code_sha256'],settings=cfg['settings'],model=cfg['model'],lane=lane,evidence=prepared,source=row['source']['sha256']))
    with locked(folder/'run.lock'):
        if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('source_video_hash_changed')
        if not all(sha256(e['path'])==e['sha256'] for e in prepared['evidence']+prepared.get('verification_evidence',[])):raise ValueError('evidence_hash_changed')
        path=folder/'result.json'
        if path.exists():
            old=read_json(path)
            if old['signature']!=signature:raise ValueError('lane_signature_changed')
            if old['execution']=='succeeded':
                if not all(sha256(folder/p)==h for p,h in old['artifacts'].items()):raise ValueError('completed_lane_artifact_changed')
                return old
            if not retry_failed:return old
        attempt=folder/f'attempt_{len(list(folder.glob("attempt_*")))+1:03d}'
        if cfg['settings'].get('evidence_protocol') == ev.PROTOCOL:
            value=op.inspect(prepared['evidence'],lane,attempt,cfg['model'],cfg['settings'],prepared['verification_evidence'])
        else:value=op.inspect(prepared['evidence'],lane,attempt,cfg['model'],cfg['settings'])
        value.update(signature=signature,attempt=attempt.name,artifacts={str(p.relative_to(folder)):sha256(p) for p in attempt.rglob('*') if p.is_file()})
        atomic_json(path,value);return value

def check(root,lanes,workers=12,retry_failed=False):
    root=Path(root);cfg=require_current(root)
    cv2.setNumThreads(1)
    if not 1<=workers<=128 or not set(lanes)<=set(op.LANES):raise ValueError('invalid_worker_or_lane')
    if not (root/'prepared.json').exists():raise ValueError('prepare_first')
    inputs=[output_ref(root,'prepare')]
    for lane in lanes:stage(root,lane,'02-'+op.LANES[lane][0],inputs)
    started=time.monotonic();last_flush=started;last_adjust=started
    # 结果缓存只用于实时展示；落盘原回答、发布和独立验收仍逐项重新读取。
    cache={}
    for row in cfg['rows']:
        for lane in cfg['settings']['lanes']:
            p=root/'samples'/row['sample_id']/lane/'result.json'
            cache[(row['sample_id'],lane)]=read_json(p) if p.exists() else dict(execution='not_started')
    pending=iter((row,lane) for row in cfg['rows'] for lane in lanes)
    target=min(workers,cfg['settings'].get('initial_workers',workers));completed=0;total=len(cfg['rows'])*len(lanes);recent=[];exhausted=False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={}
        while futures or not exhausted:
            control=root/'concurrency.json'
            if control.exists():
                requested=read_json(control).get('target_workers',target)
                if type(requested) is int and 1<=requested<=workers:target=requested
            while len(futures)<target and not exhausted:
                try:row,lane=next(pending)
                except StopIteration:exhausted=True;break
                futures[pool.submit(run_lane_sample,root,row,lane,cfg,retry_failed)]=(row['sample_id'],lane)
            if not futures:break
            done,_=wait(futures,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                sid,lane=futures.pop(f);r=f.result();cache[(sid,lane)]=r;completed+=1
                recent.append((r['execution']=='succeeded',max(r.get('seconds',0)-r.get('recheck_seconds',0),r.get('recheck_seconds',0)),r.get('error','')));recent=recent[-40:]
                print(json.dumps(dict(sample=sid,lane=lane,status=r['execution'],completed=completed,total=total),ensure_ascii=False),flush=True)
            now=time.monotonic()
            if not control.exists() and len(recent)>=16 and now-last_adjust>=45:
                failure_rate=sum(x[2] in {'shared_transport_error','shared_http_429','shared_http_503'} for x in recent)/len(recent)
                p95=sorted(x[1] for x in recent)[int(.95*(len(recent)-1))]
                if failure_rate>.05:target=max(4,target//2)
                elif p95>cfg['model'].get('timeout_seconds',180)*.85:target=max(4,int(target*.75))
                elif failure_rate==0 and p95<cfg['model'].get('timeout_seconds',180)*.75:target=min(workers,target+16)
                last_adjust=now
            if now-last_flush>=5 or not futures and exhausted:
                summarize(root,cache)
                atomic_json(root/'scheduler.json',dict(max_workers=workers,target_workers=target,in_flight=len(futures),completed=completed,total=total,
                    elapsed_seconds=now-started,completed_per_minute=completed*60/max(1,now-started),recent_errors=sum(not x[0] for x in recent),
                    recent_median_seconds=statistics.median(x[1] for x in recent) if recent else None,updated_at=time.time(),scope='本批在途任务，不是服务端 GPU 利用率'))
                last_flush=now
    for lane in lanes:
        values=[dict(sample_id=r['sample_id'],**read_json(root/'samples'/r['sample_id']/lane/'result.json')) for r in cfg['rows']]
        if all(v['execution']=='succeeded' for v in values):
            manifest=root/(lane+'.json');atomic_json(manifest,dict(lane=lane,rows=values));complete(root,lane,'02-'+op.LANES[lane][0],inputs,manifest)
    atomic_json(root/('timing_'+('_'.join(lanes))+'.json'),dict(seconds=time.monotonic()-started,workers=workers,lanes=lanes))
    return summarize(root)

def summarize(root, cache=None):
    """无论任务是否完成都可以看中间态；未知/未执行不能统计成正常。"""
    root=Path(root);cfg=config(root);rows=[];counts=Counter();lane_counts={k:Counter() for k in cfg['settings']['lanes']}
    for r in cfg['rows']:
        results={};
        for lane in cfg['settings']['lanes']:
            p=root/'samples'/r['sample_id']/lane/'result.json'
            v=cache[(r['sample_id'],lane)] if cache is not None else read_json(p) if p.exists() else dict(execution='not_started')
            results[lane]=v;lane_counts[lane][v.get('judgment',{}).get('status',v['execution'])]+=1
        values=list(results.values());bad=[k for k,v in results.items() if v.get('judgment',{}).get('status')=='clear_anomaly']
        done=all(v['execution']=='succeeded' for v in values)
        status='abnormal' if bad else 'pending' if not done else 'review' if any(v.get('judgment',{}).get('status')=='uncertain' for v in values) else 'no_visible_anomaly'
        counts[status]+=1;rows.append(dict(sample_id=r['sample_id'],dataset=r['dataset'],task=r['task'],source_path=r['source']['path'],source_sha256=r['source']['sha256'],
            source_publication=r['source_publication'],caption=r['caption'],status=status,abnormal_lanes=bad,all_checks_complete=done,lanes=results,training_eligible=False,human_review='unreviewed'))
    d=dict(rows=rows,counts=dict(counts),lane_counts={k:dict(v) for k,v in lane_counts.items()},expected=len(rows),finished=all(r['all_checks_complete'] for r in rows),
        completed_calls=sum(v['execution']=='succeeded' for r in rows for v in r['lanes'].values()),expected_calls=len(rows)*len(cfg['settings']['lanes']),method='five_independent_prompts_same_model',model=cfg['model']['model'],evidence_protocol=cfg['settings'].get('evidence_protocol'),
        sampling={k:cfg['settings'].get(k) for k in ['sample_fps','max_frames','max_image_side','verification_fps','verification_max_frames']})
    atomic_json(root/'index.json',d);return d

def publish(root):
    root=Path(root);cfg=require_current(root);index=summarize(root)
    if not index['finished']:raise ValueError('incomplete_lanes_cannot_publish')
    inputs=[output_ref(root,k) for k in cfg['settings']['lanes']];stage(root,'publish','03-合并五路检查结果',inputs)
    payload=dict(schema='badcase-review-v1',purpose='review',rows=index['rows'],counts=index['counts'],settings=cfg['settings'],code_sha256=cfg['code_sha256'],training_eligible=False)
    version='review_'+digest(payload)[:32];folder=root/'published'/version;folder.mkdir(parents=True,exist_ok=True);manifest=folder/'manifest.json'
    if manifest.exists():
        if read_json(manifest)!=payload:raise ValueError('immutable_publication_mismatch')
    else:
        atomic_json(manifest,payload)
        for status in ('abnormal','review','no_visible_anomaly'):
            atomic_json(folder/(status+'.json'),[dict(sample_id=r['sample_id'],source_sha256=r['source_sha256'],abnormal_lanes=r['abnormal_lanes']) for r in index['rows'] if r['status']==status])
    complete(root,'publish','03-合并五路检查结果',inputs,manifest)
    atomic_json(root/'publication.json',dict(version=version,manifest=str(manifest),sha256=sha256(manifest)));return version

def replay(root):
    cfg=config(root)
    return {p.parent.name:Outbox(p,cfg['lineage_endpoint']).drain() for p in (Path(root)/'lineage').glob('*/outbox')}

def run_all(root,workers=12):
    """先运行全部路；有限地再试一次失败项，然后验收和发布，不无限重试。"""
    root=Path(root);started=time.time();atomic_json(root/'execution.json',dict(status='running',pid=os.getpid(),started=started))
    try:
        cfg=require_current(root);r=check(root,cfg['settings']['lanes'],workers)
        if not r['finished']:r=check(root,cfg['settings']['lanes'],workers,retry_failed=True)
        if not r['finished']:raise ValueError('model_failures_need_attention')
        publish(root)
        from video2data.tasks.evaluation.multimodal_consistency.badcase_specialists import verify
        report=verify(root)
        if not report['passed']:raise ValueError('independent_verification_failed')
        atomic_json(root/'execution.json',dict(status='complete',pid=os.getpid(),started=started,ended=time.time(),verification=report))
    except Exception as e:
        atomic_json(root/'execution.json',dict(status='failed',pid=os.getpid(),started=started,ended=time.time(),error=type(e).__name__))
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','check','merge','publish','verify','replay-lineage','run','status']);p.add_argument('--root',required=True)
    p.add_argument('--plan');p.add_argument('--settings',default=str(DEFAULT));p.add_argument('--samples',default='');p.add_argument('--limit',type=int);p.add_argument('--lane',choices=['all',*op.LANES],default='all')
    p.add_argument('--workers',type=int,default=12);p.add_argument('--retry-failed',action='store_true');p.add_argument('--background',action='store_true');p.add_argument('--preset',choices=['v1','v2','v4']);a=p.parse_args();root=Path(a.root).resolve()
    if a.command=='prepare':
        if not a.plan:p.error('prepare requires --plan')
        print(prepare(root,a.plan,a.settings,a.samples.split(',') if a.samples else None,a.limit,a.preset))
    elif a.command=='check':check(root,list(op.LANES) if a.lane=='all' else [a.lane],a.workers,a.retry_failed)
    elif a.command=='merge':print(json.dumps({k:v for k,v in summarize(root).items() if k!='rows'}))
    elif a.command=='publish':print(publish(root))
    elif a.command=='verify':
        from video2data.tasks.evaluation.multimodal_consistency.badcase_specialists import verify
        print(json.dumps(verify(root),ensure_ascii=False))
    elif a.command=='replay-lineage':print(json.dumps(replay(root)))
    elif a.command=='status':
        print(json.dumps({k:v for k,v in summarize(root).items() if k!='rows'},ensure_ascii=False));print(json.dumps(read_json(root/'execution.json') if (root/'execution.json').exists() else {'status':'not_started'}))
    elif a.background:
        with locked(root/'launch.lock'):
            e=root/'execution.json'
            if e.exists():
                old=read_json(e)
                if old['status']=='running' and Path('/proc') .joinpath(str(old['pid'])).exists():raise ValueError('batch_already_running')
                if old['status']=='complete':print('already_complete');return
            with (root/'run.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-m',__spec__.name,'run','--root',str(root),'--workers',str(a.workers)],stdout=log,stderr=log,start_new_session=True)
            atomic_json(e,dict(status='running',pid=proc.pid,started=time.time()));print(json.dumps({'pid':proc.pid,'root':str(root),'log':str(root/'run.log')}))
    else:run_all(root,a.workers)

if __name__=='__main__':main()

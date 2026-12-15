"""在已有发布包上补做画面异常筛选；复用视频/Caption/ViPE，产出新清单。

工作流只负责并发、恢复、血缘和发布。模型算法位于 annotation；原发布包
始终只读。独立的输入摘要和代码摘要不匹配时禁止复用旧结果。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,os,time,uuid,threading
from pathlib import Path
from video2data.common.storage.local import atomic_json,read_json,sha256,digest
from video2data.common.lineage.client import Outbox,make_event,query_run,query_graph
from video2data.tasks.annotation.vlm_caption import physical_screening as operator


def run(plan,output,workers=12):
    if not 1<=workers<=32:raise ValueError('physical_workers_out_of_range')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    jobs=read_json(Path(read_json(plan)['root'])/'jobs.json')['jobs'];entries=[];groups={}
    code_sha=digest([sha256(Path(operator.__file__)),sha256(Path(__file__))])
    began=time.time();stop=threading.Event()
    def monitor():
        import psutil
        me=psutil.Process();me.cpu_percent(None)
        with (output/'resources.jsonl').open('a') as f:
            while not stop.wait(1):
                f.write(json.dumps(dict(time=time.time(),cpu_cores=me.cpu_percent(None)/100,rss_bytes=me.memory_info().rss,threads=me.num_threads(),remote_gpu_measured=False))+'\n');f.flush()
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    for job in jobs:
        root=Path(job['root']);run=root/'runs'/job['run_id'];publication=read_json(run/'publication.json')
        folder=root/'published'/publication['dataset_version'];config=read_json(job['config'])
        rows=[json.loads(l) for l in (folder/'samples.jsonl').read_text().splitlines() if l.strip()]
        events=[read_json(p) for p in (run/'outbox').glob('*/*.json') if p.parent.name in {'sent','pending'}]
        events=[e for e in events if e.get('eventType')=='COMPLETE' and e.get('run',{}).get('facets',{}).get('drone_execution',{}).get('stage')=='publish']
        if len(events)!=1:raise ValueError('physical_source_lineage_ambiguous')
        input_dataset=events[0]['outputs'][0]
        target=output/'groups'/job['name'];target.mkdir(parents=True,exist_ok=True)
        parameters=dict(operator=operator.VERSION,model=config['qwen']['model'],model_revision=config['qwen']['revision'],model_config_sha256=digest(config['qwen']),
            max_frames=24,image_max_side=512,source_manifest_sha256=sha256(folder/'samples.jsonl'))
        path=target/'state.json'
        state=read_json(path) if path.exists() else dict(run_id=str(uuid.uuid4()),namespace=input_dataset['namespace'],job_name='11-生成画面异常筛选',
            input_dataset=input_dataset['name'],batch_id=job['name'],code_sha256=code_sha,parameters=parameters,stage='physical_screening',processing_status='running')
        if state['code_sha256']!=code_sha or state['parameters']!=parameters:raise ValueError('physical_new_version_required')
        outbox=Outbox(target/'outbox',config['lineage_endpoint'])
        if not path.exists():atomic_json(path,state);outbox.enqueue(make_event(state,'START'));outbox.drain()
        groups[job['name']]=dict(job=job,folder=folder,target=target,state=state,outbox=outbox,config=config)
        for row in rows:entries.append((job,row,config,publication['dataset_version']))
    results=[]
    def one(entry):
        job,row,config,version=entry;sid=row['sample_id'];dest=output/'samples'/sid;dest.mkdir(parents=True,exist_ok=True)
        signature=digest(dict(code_sha256=code_sha,source=row['source']['sha256'],parent_version=version,parameters=groups[job['name']]['state']['parameters']))
        cached=dest/'sample.json'
        if cached.exists():
            v=read_json(cached)
            if v['signature']!=signature:raise ValueError('physical_checkpoint_signature_mismatch')
            if v['execution']=='succeeded' and all((dest/p).is_file() and sha256(dest/p)==h for p,h in v['artifact_hashes'].items()):return v
        if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('physical_source_hash_mismatch')
        start=time.time();windows=[]
        for w in row['analysis']['windows']:
            wid=w.get('window_id') or w.get('analysis_window_id') or w.get('segment_id')
            if not wid:raise ValueError('physical_window_identifier_missing')
            value=operator.screen({**row['source'],'sample_id':sid},row['quality']['pts'],w['start_frame'],w['end_frame_exclusive'],dest/wid,config['qwen'])
            windows.append(dict(window_id=wid,**value))
        statuses=[w['disposition'] for w in windows]
        disposition='exclude' if 'exclude' in statuses else 'review' if 'review' in statuses else 'retain'
        captions=[a.get('observation',{}).get('caption','') for a in (row.get('caption') or row.get('qwen') or {}).get('results',[])]
        value=dict(sample_id=sid,dataset=job['name'],task=job.get('display_name',job['name']),source_sha256=row['source']['sha256'],source_path=row['source']['path'],
            source_publication=version,parent_run_id=job['run_id'],signature=signature,execution='succeeded' if windows and all(w['execution']=='succeeded' for w in windows) else 'failed',
            disposition=disposition,windows=windows,caption=' '.join(captions),seconds=time.time()-start,model=config['qwen']['model'],human_review='unreviewed',training_eligible=False,
            artifact_hashes={str(p.relative_to(dest)):sha256(p) for p in dest.rglob('*') if p.is_file() and p.name!='sample.json'})
        atomic_json(cached,value);return value
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(one,e):e[1]['sample_id'] for e in entries}
            for future in as_completed(futures):
                value=future.result();results.append(value)
                atomic_json(output/'progress.json',dict(started=began,updated=time.time(),completed=len(results),expected=len(entries),workers=workers,counts=dict(Counter(r['disposition'] for r in results)),failed=sum(r['execution']!='succeeded' for r in results)))
                atomic_json(output/'index.json',dict(rows=sorted(results,key=lambda r:(r['dataset'],r['sample_id'])),finished=False,operator=operator.VERSION))
                print(json.dumps(dict(sample=value['sample_id'],decision=value['disposition'],completed=len(results),seconds=round(value['seconds'],2))),flush=True)
        if any(r['execution']!='succeeded' for r in results):
            atomic_json(output/'index.json',dict(rows=results,finished=False,needs_attention=True,operator=operator.VERSION))
            raise RuntimeError('physical_model_calls_incomplete')
        # 清单属于新版本，不覆盖源发布包；明确保留未能判断的样本。
        for name,g in groups.items():
            rows=sorted((r for r in results if r['dataset']==name),key=lambda r:r['sample_id'])
            manifest=g['target']/'manifest.json';atomic_json(manifest,dict(version=operator.VERSION,rows=rows,source_read_only=True))
            state=g['state'];state.update(processing_status='succeeded',manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest))
            if not (g['target']/'complete.json').exists():
                g['outbox'].enqueue(make_event(state,'COMPLETE','12-画面筛选清单__'+sha256(manifest)[:16]));atomic_json(g['target']/'complete.json',state)
            g['outbox'].drain()
            live=query_run(g['config']['lineage_endpoint'],state['run_id'])
            graph=query_graph(g['config']['lineage_endpoint'],state['namespace'],state['job_name'])
            atomic_json(g['target']/'verification.json',dict(pending=g['outbox'].pending,run=live,graph=graph))
            if g['outbox'].pending or live.get('state')!='COMPLETED':raise ValueError('physical_lineage_not_complete')
        for decision in ('retain','exclude','review'):
            atomic_json(output/(decision+'.json'),dict(purpose='physical_screening_candidates_not_training',samples=[dict(sample_id=r['sample_id'],dataset=r['dataset'],source_sha256=r['source_sha256'],source_publication=r['source_publication']) for r in sorted(results,key=lambda r:r['sample_id']) if r['disposition']==decision]))
        summary=dict(rows=sorted(results,key=lambda r:(r['dataset'],r['sample_id'])),finished=True,operator=operator.VERSION,started=began,ended=time.time(),workers=workers,counts=dict(Counter(r['disposition'] for r in results)),failed=sum(r['execution']!='succeeded' for r in results),human_labels=0)
        atomic_json(output/'index.json',summary)
        atomic_json(output/'progress.json',{k:v for k,v in summary.items() if k!='rows'})
    finally:stop.set();thread.join(3)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args();run(a.plan,a.output,a.workers)

if __name__=='__main__':main()

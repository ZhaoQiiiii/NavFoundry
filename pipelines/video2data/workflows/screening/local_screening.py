"""自动局部证据A/B/C/D实验。CLI每个阶段可独立运行；人工门槛控制留出和全量。

首次prepare冻结360条源身份和20/40划分。开发集可以反复查看；留出集在
选定配置后只运行一次，不能拿留出反馈重新挑模型并继续沿用原验收声明。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import getpass
import json
import os
from pathlib import Path
import random
import shutil
import time
import uuid

from video2data.common.storage.local import atomic_json,digest,locked,read_json,sha256
from video2data.tasks.annotation.vlm_caption import local_screening as modelop
from video2data.tasks.processing.filter import local_evidence as media
from video2data.tasks.processing.filter.temporal_evidence import windows
from video2data.tasks.evaluation.dataset_statistics import local_screening as evaluation
from video2data.tasks.evaluation.dataset_statistics.feedback_review import read_human
from video2data.tasks.evaluation.dataset_statistics.feedback_scope import select

REPO=Path(__file__).resolve().parents[3]
FOCUS=['landing_in_objects_d4a0786cefe7','surrounding_objects_86c84ccedd6d']
ARMS=['A','B','C','D']


def code_hash():
    from video2data.tasks.annotation.vlm_caption import feedback_temporal,feedback_criteria,visual_criteria
    import video2data.common.inference.gateway as gateway
    import video2data.common.storage.local as storage
    from video2data.tasks.processing.filter import temporal_evidence
    return digest([sha256(p) for p in [__file__,modelop.__file__,media.__file__,evaluation.__file__,feedback_temporal.__file__,feedback_criteria.__file__,visual_criteria.__file__,gateway.__file__,storage.__file__,temporal_evidence.__file__]])


def stratified(ids,metadata,n,rng):
    groups={}
    for sid in sorted(ids):groups.setdefault(metadata[sid]['task'],[]).append(sid)
    for g in groups.values():rng.shuffle(g)
    keys=sorted(groups);rng.shuffle(keys);out=[]
    while len(out)<n:
        before=len(out)
        for key in keys:
            if groups[key] and len(out)<n:out.append(groups[key].pop())
        if len(out)==before:raise ValueError('cohort_has_insufficient_samples')
    return out


def prepare(root,baseline,viewer,human_html,previous,reuse_root=None):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    with locked(root/'.lock'):
        if (root/'input.json').exists():raise ValueError('frozen_batch_exists_use_resume')
        old=read_json(Path(baseline)/'input.json');prepared=read_json(Path(baseline)/'prepared.json')['rows']
        by_id={r['sample_id']:r for r in prepared};humans={r['sample_id']:r for r in read_human(human_html)['videos']}
        if set(by_id)!=set(humans) or len(by_id)!=360:raise ValueError('expected_same_360_sources')
        selected,_,_=select(list(humans.values()));dev=[r['sample_id'] for r,_ in selected]+FOCUS
        if len(set(dev))!=10:raise ValueError('expected_eight_plus_two_focus')
        control='rotating_9593418d21bf'
        controls=[control] if control in by_id and control not in dev else []
        rng=random.Random(42)
        controls+=stratified({s for s,h in humans.items() if h['status']=='ok'}-set(dev+controls),humans,10-len(controls),rng)
        dev+=controls;union=set();history={}
        for name in ['comprehensive','specialists','v3','v6','qwen','feedback','regression']:
            p=Path(viewer)/(name+'.json');d=read_json(p);history[name]=sha256(p)
            for r in d['videos']:
                if r['source_sha256']!=by_id[r['sample_id']]['source']['sha256']:raise ValueError('historical_source_mismatch')
                if r['status'] in {'problem','uncertain'}:union.add(r['sample_id'])
        suspect=stratified(union-set(dev),humans,20,rng)
        others=stratified(set(by_id)-union-set(dev),humans,20,rng)
        rows=[]
        for sid,source in sorted(by_id.items()):
            if sha256(source['source']['path'])!=source['source']['sha256']:raise ValueError('source_changed')
            rows.append(dict(sample_id=sid,source=source['source'],pts=source['pts'],overview=source['overview'],task=humans[sid]['task'],
                task_name=humans[sid]['task_name'],cohort='development' if sid in dev else 'holdout' if sid in suspect+others else 'remaining',
                stratum='historical_suspect' if sid in union else 'other'))
        cfg=dict(version='local-evidence-abcd-v1',code_sha256=code_hash(),settings=old['settings'],rows=rows,
            namespace=root.name,baseline=str(Path(baseline).resolve()),previous=str(Path(previous).resolve()),
            human_source_sha256=sha256(human_html),history_sha256=history,development_ids=dev,
            holdout_ids=suspect+others,seed=42,training_eligible=False,
            comparison='A沿用最近两路/同帧结构，B仅加裁剪，C仅在B上加跟踪数值，D仅在B上改提示；五类现象分别记录')
        if reuse_root:
            reuse_root=Path(reuse_root).resolve();previous_cfg=read_json(reuse_root/'input.json')
            if previous_cfg['development_ids']!=dev or previous_cfg['holdout_ids']!=suspect+others:raise ValueError('reuse_cohorts_changed')
            if [(r['sample_id'],r['source']['sha256']) for r in previous_cfg['rows']]!=[(r['sample_id'],r['source']['sha256']) for r in rows]:raise ValueError('reuse_sources_changed')
            cfg['reuse_root']=str(reuse_root);cfg['reuse_input_sha256']=sha256(reuse_root/'input.json')
        atomic_json(root/'input.json',cfg)
        atomic_json(root/'split.json',dict(development=dev,holdout_suspect=suspect,holdout_other=others,labels_filled=False,seed=42))
        atomic_json(root/'human_labels_template.json',{'rows':[dict(sample_id=r['sample_id'],source_sha256=r['source']['sha256'],label=None,reviewer=None) for r in rows if r['cohort']!='remaining']})
    return report(root)


def config(root):
    cfg=read_json(root/'input.json')
    if code_hash()!=cfg['code_sha256']:raise ValueError('code_changed_create_new_version_or_run_snapshot')
    return cfg


def chosen_rows(cfg,cohort):
    return [r for r in cfg['rows'] if cohort=='full' or r['cohort']==cohort]


def require_gate(root,cohort,arms):
    if cohort=='development':return
    if not (root/'selection.json').exists():raise ValueError('development_human_review_and_selection_required')
    s=read_json(root/'selection.json')
    if arms!=[s['arm']]:raise ValueError('use_frozen_selected_arm')
    if cohort=='full':
        d=report(root)
        if not d['evaluation'][s['arm']]['full_batch_allowed']:raise ValueError('holdout_acceptance_not_passed')


def cached(folder,signature):
    p=folder/'latest.json'
    if not p.exists():return None
    data=read_json(p)
    if data['signature']!=signature:raise ValueError('checkpoint_inputs_changed')
    for a in data['artifacts']:
        if sha256(folder/a['path'])!=a['sha256']:raise ValueError('checkpoint_artifact_damaged')
    return data['result']


def attempt(folder,signature,fn):
    folder.mkdir(parents=True,exist_ok=True)
    prior=cached(folder,signature)
    if prior and prior['execution']=='succeeded':return prior
    p=folder/f'attempt_{len(list(folder.glob("attempt_*")))+1:03d}'
    result=fn(p)
    artifacts=[dict(path=str(f.relative_to(folder)),sha256=sha256(f)) for f in sorted(p.glob('*.json'))]
    atomic_json(folder/'latest.json',dict(signature=signature,artifacts=artifacts,result=result))
    return result


def objects(root,cfg,row):
    evidence=row['overview'];indices=sorted({round(i*(len(evidence)-1)/7) for i in range(8)})
    evidence=[evidence[i] for i in indices]
    sig=digest(dict(code=cfg['code_sha256'],source=row['source'],evidence=evidence,model=cfg['settings']['model'],prompt=modelop.LOCALIZE_PROMPT))
    def execute(p):
        if cfg.get('reuse_root'):
            value=modelop.reuse(Path(cfg['reuse_root'])/'samples'/row['sample_id']/'localize',p,evidence=evidence,prompt=modelop.LOCALIZE_PROMPT,
                model=cfg['settings']['model'],settings={**cfg['settings'],'max_tokens':8192},parser=lambda text:modelop.validate_localization(json.loads(text),evidence))
            if value:return value
        return modelop.localize(p,evidence,cfg['settings']['model'],cfg['settings'])
    return attempt(root/'samples'/row['sample_id']/'localize',sig,execute)


def build_evidence(root,cfg,row):
    folder=root/'samples'/row['sample_id'];loc=read_json(folder/'localize/latest.json')['result']
    localization=loc.get('judgment') or dict(objects=[])
    sig=digest(dict(code=cfg['code_sha256'],source=row['source'],objects=localization))
    p=folder/'evidence.json'
    if p.exists():
        data=read_json(p)
        if data['signature']!=sig:raise ValueError('evidence_input_changed')
        for a in data['artifacts']:
            if sha256(a['path'])!=a['sha256']:raise ValueError('evidence_artifact_damaged')
        return data
    started=time.monotonic();decoded=media.decode(row['source']['path'],row['pts'],folder/'frames')
    crop=media.crops(decoded,localization,folder/'crops');tracking=media.track(decoded,localization,folder/'tracking')
    artifacts=[*decoded['frames'],*crop['frames'],tracking['video']]
    data=dict(signature=sig,execution='succeeded',decoded=decoded,crops=crop,tracking=tracking,seconds=time.monotonic()-started,
        artifacts=[dict(path=a['path'],sha256=a['sha256']) for a in artifacts])
    atomic_json(p,data);return data


def tasks(row,evidence):
    # 统一入口的实例上下文容量不一致。四组共用同一16原帧预算，
    # 最多3对象局部图后总计64图；不只偷偷缩小B/C/D的时间覆盖。
    overview=row['overview']
    if len(overview)>16:overview=[overview[i] for i in sorted({round(j*(len(overview)-1)/15) for j in range(16)})]
    out=[dict(name='same_frames_'+lane,lane=lane,evidence=overview) for lane in ['presence','motion']]
    for i,ids in enumerate(windows(row['pts'],max_frames=16)):
        out.append(dict(name=f'continuous_{i:03d}',lane='motion',evidence=[dict(evidence['decoded']['frames'][n],burst=i) for n in ids]))
    return out


def inspect_one(root,cfg,row,task,arm):
    ev=read_json(root/'samples'/row['sample_id']/'evidence.json');ids={e['frame'] for e in task['evidence']}
    if arm!='A' and not ev['crops']['regions']:return dict(execution='blocked',reason='automatic_localization_has_no_objects')
    if arm!='A':
        localization=read_json(root/'samples'/row['sample_id']/'localize/latest.json')['result']['judgment']
        crops=media.window_crops(ev['decoded'],localization,task['evidence'],root/'samples'/row['sample_id']/'window_crops'/task['name'])['frames']
    else:crops=None
    tracking=media.track_summary(ev['tracking'],task['evidence']) if arm=='C' else None
    sig=digest(dict(code=cfg['code_sha256'],source=row['source'],task=task,arm=arm,crops=crops,tracking=tracking,settings=cfg['settings']))
    folder=root/'samples'/row['sample_id']/arm/task['name']
    def run(p):
        if cfg.get('reuse_root'):
            value=modelop.reuse(Path(cfg['reuse_root'])/'samples'/row['sample_id']/arm/task['name'],p,evidence=task['evidence'],
                prompt=modelop.fact_prompt(task['lane']) if arm=='D' else modelop.baseline.prompt(task['lane']),model=cfg['settings']['model'],settings=cfg['settings'],
                parser=lambda text:modelop.baseline.parse(text,task['lane'],task['evidence']),crops=crops,track=tracking)
            if value:return value
        old=Path(cfg['previous'])/'calls'/(row['sample_id']+'__'+task['name'])/'attempt_001'
        if arm=='A' and (old/'request.json').exists() and (old/'response.json').exists():
            q=read_json(old/'request.json');r=read_json(old/'response.json')
            fields=lambda es:[(e['frame'],e['pts'],e['sha256']) for e in es]
            if q['prompt']==modelop.baseline.prompt(task['lane']) and fields(q['evidence'])==fields(task['evidence']) and q['model']==cfg['settings']['model'] and q['settings']==cfg['settings']:
                value=modelop.baseline.parse(r['choices'][0]['message']['content'],task['lane'],task['evidence'])
                p.mkdir();shutil.copyfile(old/'request.json',p/'request.json');shutil.copyfile(old/'response.json',p/'response.json')
                result=dict(execution='succeeded',judgment=value,seconds=0.,reused=True,origin=str(old),parser=modelop.baseline.PARSER_VERSION)
                atomic_json(p/'result.json',result);return result
        return modelop.inspect(p,task['evidence'],task['lane'],arm,cfg['settings']['model'],cfg['settings'],crops,tracking)
    return attempt(folder,sig,run)


def lineage(root,cfg,stage,run_id,event,manifest=None):
    from video2data.common.lineage.client import Outbox,make_event
    name={'localize':'自动定位物体与参照','evidence':'固定局部画面与运动证据','screen':'ABCD独立画面筛查'}[stage]
    state=dict(run_id=run_id,namespace=cfg['namespace'],job_name=name,batch_id=root.name,code_sha256=cfg['code_sha256'],
        parameters=dict(stage=stage,model=cfg['settings']['model']['model']),stage=stage,
        input_dataset='原视频与固定样本划分__'+sha256(root/'input.json')[:12],processing_status='succeeded' if event=='COMPLETE' else 'failed' if event=='FAIL' else 'running')
    prior={'evidence':'localize','screen':'evidence'}.get(stage)
    previous=root/'stage_outputs'/((prior or '')+'.json')
    if prior and previous.exists():state['input_dataset']=read_json(previous)['dataset']
    output=None
    if manifest:
        state.update(manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest));output=name+'__'+sha256(manifest)[:12]
        atomic_json(root/'stage_outputs'/(stage+'.json'),dict(dataset=output,manifest=str(manifest),sha256=sha256(manifest)))
    Outbox(root/'outbox',cfg['settings']['lineage_endpoint']).enqueue(make_event(state,event,output))


def run(root,stage,workers=8,cohort='development',arms=None):
    root=Path(root).resolve();arms=arms or ARMS
    if not 1<=workers<=16:raise ValueError('workers_out_of_range')
    with locked(root/'.lock'):
        cfg=config(root);require_gate(root,cohort,arms);rows=chosen_rows(cfg,cohort)
        jobs=[]
        for row in rows:
            if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('source_changed')
            if stage=='localize':jobs.append((row,))
            elif stage=='evidence':
                if not (root/'samples'/row['sample_id']/'localize/latest.json').exists():raise ValueError('run_localize_first')
                jobs.append((row,))
            else:
                p=root/'samples'/row['sample_id']/'evidence.json'
                if not p.exists():continue
                for task in tasks(row,read_json(p)):
                    for arm in arms:jobs.append((row,task,arm))
        run_id=str(uuid.uuid4());lineage(root,cfg,stage,run_id,'START');started=time.monotonic()
        state=dict(status='running',stage=stage,cohort=cohort,pid=os.getpid(),workers=workers,jobs=len(jobs),completed=0,run_id=run_id,arms=arms)
        atomic_json(root/'execution.json',state)
        def one(args):
            try:
                return objects(root,cfg,*args) if stage=='localize' else build_evidence(root,cfg,*args) if stage=='evidence' else inspect_one(root,cfg,*args)
            except Exception as exc:
                message=str(exc)
                return dict(execution='failed',error=message if message.replace('_','').isalnum() and len(message)<90 else type(exc).__name__)
        results=[]
        with ThreadPoolExecutor(max_workers=min(workers,2) if stage=='evidence' else workers) as pool:
            future={pool.submit(one,args):args for args in jobs}
            for f in as_completed(future):
                result=f.result();args=future[f]
                results.append(dict(sample_id=args[0]['sample_id'],task=args[1]['name'] if len(args)>1 else stage,arm=args[2] if len(args)>2 else None,
                                    execution=result['execution'],error=result.get('error',result.get('reason'))))
                state.update(completed=len(results),seconds=time.monotonic()-started);atomic_json(root/'execution.json',state)
                if len(results)%8==0:report(root)
        expected=len(rows) if stage!='screen' else sum(len(tasks(r,read_json(root/'samples'/r['sample_id']/'evidence.json')))*len(arms) for r in rows if (root/'samples'/r['sample_id']/'evidence.json').exists())
        success=bool(results) and all(r['execution']=='succeeded' for r in results) and len(results)==expected
        if stage=='screen' and any(not (root/'samples'/r['sample_id']/'evidence.json').exists() for r in rows):success=False
        receipt=root/'runs'/(run_id+'.json');atomic_json(receipt,dict(stage=stage,cohort=cohort,results=results,seconds=time.monotonic()-started))
        lineage(root,cfg,stage,run_id,'COMPLETE' if success else 'FAIL',receipt if success else None)
        state.update(status='complete' if success else 'partial',seconds=time.monotonic()-started);atomic_json(root/'execution.json',state)
        report(root);return state


def report(root):
    root=Path(root);cfg=read_json(root/'input.json');rows=[]
    for r in cfg['rows']:
        if r['cohort']=='remaining' and not (root/'samples'/r['sample_id']).exists():continue
        base=root/'samples'/r['sample_id'];lp=base/'localize/latest.json';ep=base/'evidence.json'
        localization=read_json(lp)['result'] if lp.exists() else {'execution':'not_executed'}
        ev=read_json(ep) if ep.exists() else None;arms={}
        for arm in ARMS:
            results=[];checks=[]
            if ev:
                for t in tasks(r,ev):
                    p=base/arm/t['name']/'latest.json';saved=read_json(p) if p.exists() else None
                    result=saved['result'] if saved else dict(execution='not_executed',judgment=None)
                    original=None
                    if saved:
                        response=next((base/arm/t['name']/a['path'] for a in saved['artifacts'] if a['path'].endswith('/response.json')),None)
                        if response and response.exists():original=read_json(response).get('choices',[{}])[0].get('message',{}).get('content')
                    crop_manifest=base/'window_crops'/t['name']/'manifest.json'
                    crop_regions=read_json(crop_manifest)['regions'] if crop_manifest.exists() and arm!='A' else []
                    results.append(result);checks.append(dict(name=t['name'],lane=t['lane'],frames=[e['frame'] for e in t['evidence']],result=result,original_answer=original,crop_regions=crop_regions))
            arms[arm]=dict(evaluation.summarize(results),checks=checks)
        rows.append(dict(sample_id=r['sample_id'],source_sha256=r['source']['sha256'],source=r['source'],pts=r['pts'],task_name=r['task_name'],
            cohort=r['cohort'],stratum=r['stratum'],localization=localization,regions=ev['crops']['regions'] if ev else [],
            tracking=ev['tracking'] if ev else None,preprocess_seconds=ev['seconds'] if ev else None,arms=arms))
    reviews=evaluation.labels(root);ev={a:evaluation.evaluate(rows,reviews,a) for a in ARMS}
    value=dict(version=cfg['version'],rows=rows,review_count=len(reviews),evaluation=ev,
        counts={a:dict(Counter(r['arms'][a]['status'] for r in rows if r['cohort']=='development')) for a in ARMS},
        human_labels_are_separate=True,semantic_accuracy_verified=False)
    atomic_json(root/'index.json',value);return dict(samples=len(rows),development=20,holdout=40,counts=value['counts'],review_count=len(reviews))


def verify(root):
    root=Path(root);cfg=config(root);errors=[];checked=0
    for r in chosen_rows(cfg,'development'):
        if sha256(r['source']['path'])!=r['source']['sha256']:errors.append(r['sample_id']+':source_changed')
        ep=root/'samples'/r['sample_id']/'evidence.json'
        if not ep.exists():errors.append(r['sample_id']+':evidence_missing');continue
        ev=read_json(ep)
        for artifact in ev['artifacts']:
            if sha256(artifact['path'])!=artifact['sha256']:errors.append(r['sample_id']+':artifact_changed')
        for arm in ARMS:
            for t in tasks(r,ev):
                folder=root/'samples'/r['sample_id']/arm/t['name'];p=folder/'latest.json'
                try:
                    s=read_json(p)
                    for a in s['artifacts']:
                        if sha256(folder/a['path'])!=a['sha256']:raise ValueError('call_file_changed')
                    q=read_json(next(folder/a['path'] for a in s['artifacts'] if a['path'].endswith('/request.json')))
                    raw=read_json(next(folder/a['path'] for a in s['artifacts'] if a['path'].endswith('/response.json')))
                    if q.get('human_labels_in_request') is not False:raise ValueError('labels_leaked')
                    if q['model']!=cfg['settings']['model']:raise ValueError('wrong_requested_model')
                    expected_prompt=modelop.fact_prompt(t['lane']) if arm=='D' else modelop.baseline.prompt(t['lane'])
                    if q['prompt']!=expected_prompt:raise ValueError('wrong_arm_prompt')
                    if [(e['frame'],e['pts'],e['sha256']) for e in q['evidence']]!=[(e['frame'],e['pts'],e['sha256']) for e in t['evidence']]:raise ValueError('input_frames_changed')
                    if arm=='A' and (q.get('crops') or q.get('tracking')):raise ValueError('baseline_evidence_contaminated')
                    if arm!='A':
                        if {e['frame'] for e in q.get('crops',[])}!={e['frame'] for e in t['evidence']}:raise ValueError('missing_crop_evidence')
                        if any(sha256(e['path'])!=e['sha256'] for e in q['crops']):raise ValueError('crop_damaged')
                    if (q.get('tracking') is not None)!=(arm=='C'):raise ValueError('tracking_wrong_arm')
                    parsed=modelop.baseline.parse(raw['choices'][0]['message']['content'],t['lane'],t['evidence'])
                    if parsed!=s['result']['judgment'] or s['result']['execution']!='succeeded':raise ValueError('response_mismatch')
                    checked+=1
                except Exception as exc:errors.append(r['sample_id']+':'+arm+':'+t['name']+':'+type(exc).__name__)
    result=dict(passed=not errors,checked_calls=checked,errors=errors,semantic_accuracy_verified=False,human_review_required=True)
    atomic_json(root/'verification.json',result);return result


def promote(root,arm):
    root=Path(root);report(root);data=read_json(root/'index.json');m=data['evaluation'][arm]['development']
    if any(m['counts'].get(k,0) for k in ['unreviewed','execution_incomplete']) or not m['eligible_positive'] or not m['eligible_negative']:
        raise ValueError('development_labels_and_complete_calls_required')
    if m['recall']<.8 or m['false_positive_rate']>.25:raise ValueError('development_target_not_met')
    if (root/'selection.json').exists():raise ValueError('selection_frozen_use_new_experiment')
    value=dict(arm=arm,development_metrics=m,review_ids={k:v['review_id'] for k,v in evaluation.labels(root).items()},
        input_sha256=sha256(root/'input.json'),created_at=time.time())
    atomic_json(root/'selection.json',value);return value


def replay(root):
    from video2data.common.lineage.client import Outbox,query_run
    root=Path(root);cfg=read_json(root/'input.json');out=Outbox(root/'outbox',cfg['settings']['lineage_endpoint'])
    delivery=out.drain(attempts=1);queries=[]
    for p in (root/'outbox/sent').glob('*.json'):
        e=read_json(p)
        if e['eventType']=='COMPLETE':
            try:
                q=query_run(cfg['settings']['lineage_endpoint'],e['run']['runId'])
                actual_in={x.get('datasetVersionId',x)['name'] for x in q.get('inputDatasetVersions',q.get('inputs',[]))}
                actual_out={x.get('datasetVersionId',x)['name'] for x in q.get('outputDatasetVersions',q.get('outputs',[]))}
                relation={x['name'] for x in e['inputs']}<=actual_in and {x['name'] for x in e['outputs']}<=actual_out
                queries.append(dict(run_id=e['run']['runId'],queried=bool(relation),state=q.get('state')))
            except Exception as exc:queries.append(dict(run_id=e['run']['runId'],queried=False,error=type(exc).__name__))
    data=dict(delivery=delivery,queries=queries,passed=delivery['pending']==0 and bool(queries) and all(q['queried'] for q in queries))
    atomic_json(root/'lineage_delivery.json',data);return data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','localize','evidence','screen','run','report','verify','promote','replay-lineage'])
    for k in ['root','baseline','viewer','human-html','previous']:p.add_argument('--'+k,required=k=='root')
    p.add_argument('--reuse-root',help='工程修复后复用输入完全相同且原回复校验通过的已有调用')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--cohort',choices=['development','holdout','full'],default='development')
    p.add_argument('--arms',default='A,B,C,D');p.add_argument('--ask-key',action='store_true');a=p.parse_args();root=Path(a.root).resolve()
    if a.ask_key:os.environ['PIPELINE_MODEL_API_KEY']=getpass.getpass('Model key (hidden): ')
    if a.command=='prepare':result=prepare(root,a.baseline,a.viewer,a.human_html,a.previous,a.reuse_root)
    elif a.command in ['localize','evidence','screen']:result=run(root,a.command,a.workers,a.cohort,a.arms.split(','))
    elif a.command=='run':
        result={}
        for stage in ['localize','evidence','screen']:result[stage]=run(root,stage,a.workers,a.cohort,a.arms.split(','))
    elif a.command=='report':result=report(root)
    elif a.command=='verify':result=verify(root)
    elif a.command=='promote':result=promote(root,a.arms)
    else:result=replay(root)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()

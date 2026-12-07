"""人标18条回归 + 两条指定诊断。复用模型传输、原始回复和反馈页面。

标签只用于选择与统计，不发给模型。两条诊断分开保存同帧改提示、
同提示换连续帧的对照；不以测试集反馈反复改结果，不扩大到360条。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import getpass
import json
import os
from pathlib import Path
import time
from video2data.common.storage.local import atomic_json, atomic_bytes, sha256, digest, locked, read_json
from video2data.tasks.annotation.vlm_caption import feedback_criteria as old
from video2data.tasks.annotation.vlm_caption import feedback_temporal as new
from video2data.tasks.processing.filter.temporal_evidence import windows
from video2data.tasks.evaluation.dataset_statistics import feedback_review as view
from video2data.web.backend.resources import asset_path, page_path

FOCUS=('landing_in_objects_d4a0786cefe7','surrounding_objects_86c84ccedd6d')


def code_digest():
    return digest([sha256(p) for p in [__file__,old.__file__,new.__file__,
        __import__('inspect').getfile(windows),new.transport.__file__]])


def prepare(root, baseline, human_html):
    import cv2
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'input.json').exists():raise ValueError('use_new_experiment_directory')
    baseline=Path(baseline).resolve()
    humans={r['sample_id']:view.human_row(r) for r in view.read_human(human_html)['videos']}
    selected=[s for s,h in humans.items() if h['status']=='problem']
    if len(selected)!=18:raise ValueError('expected_eighteen_human_examples')
    samples=list(dict.fromkeys(selected+list(FOCUS)))
    cfg=read_json(baseline/'input.json');prepared={r['sample_id']:r for r in read_json(baseline/'prepared.json')['rows']}
    settings=cfg['settings'];rows=[];tasks=[]
    for sid in samples:
        source=prepared[sid];folder=root/'frames'/sid;folder.mkdir(parents=True,exist_ok=True)
        if sha256(source['source']['path'])!=source['source']['sha256']:raise ValueError('source_hash_mismatch')
        cap=cv2.VideoCapture(source['source']['path']);evidence=[]
        for i,pts in enumerate(source['pts']):
            ok,img=cap.read()
            if not ok:raise ValueError('source_decode_incomplete')
            path=folder/f'{i:04d}.jpg';cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,95])
            evidence.append(dict(frame=i,pts=pts,path=str(path),sha256=sha256(path)))
        extra,_=cap.read();cap.release()
        if extra:raise ValueError('source_frame_count_mismatch')
        rows.append(dict(sample_id=sid,human=humans[sid],cohort='human18' if sid in selected else 'focus_only',
                         source=source['source'],pts=source['pts'],frames=evidence))
        def add(name,lane,protocol,frames,primary):
            tasks.append(dict(id=sid+'__'+name,sample_id=sid,name=name,lane=lane,protocol=protocol,evidence=frames,primary=primary))
        for lane in ('presence','motion'):
            # 使用原始保存帧，避免JPEG重编码成为提示对照的额外变量。
            add('same_frames_'+lane,lane,'new',source['overview'],True)
        if sid in FOCUS:add('old_prompt_repeat','motion','old',source['overview'],False)
        for n,ids in enumerate(windows(source['pts'])):
            frames=[dict(evidence[i],burst=n) for i in ids]
            add(f'continuous_{n:03d}','motion','new',frames,True)
            if sid in FOCUS:add(f'old_prompt_continuous_{n:03d}','motion','old',frames,False)
    manifest=dict(version='feedback-regression-v1',code_sha256=code_digest(),baseline=str(baseline),
        human_file=str(Path(human_html).resolve()),human_sha256=sha256(human_html),settings=settings,rows=rows,tasks=tasks,
        scope='18条人标非排除问题+2条诊断；没有正常负例，不报告总体准确率',model_answers_are_human_labels=False)
    atomic_json(root/'input.json',manifest)
    atomic_json(root/'preparation.json',dict(samples=len(rows),human18=len(selected),calls=len(tasks),
        coverage='每条原帧均被连续窗口覆盖；最多48帧/窗口，重叠，不导出切片',model_executed=False))
    return dict(samples=len(rows),calls=len(tasks))


def saved_result(root,task):
    p=root/'calls'/task['id']/'latest.json'
    if not p.exists():return None
    saved=read_json(p)
    if saved['signature']!=digest(task):raise ValueError('task_changed')
    for a in saved['artifacts']:
        if sha256(root/a['path'])!=a['sha256']:raise ValueError('artifact_changed')
    return saved['result']


def call(root,cfg,task):
    prior=saved_result(root,task)
    if prior and prior['execution']=='succeeded':return prior
    folder=root/'calls'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    attempt=folder/f'attempt_{len(list(folder.glob("attempt_*")))+1:03d}'
    protocol=new if task['protocol']=='new' else old
    result=protocol.inspect(task['evidence'],task['lane'],attempt,cfg['settings']['model'],cfg['settings'])
    artifacts=[dict(path=str(p.relative_to(root)),sha256=sha256(p)) for p in sorted(attempt.glob('*.json'))]
    atomic_json(folder/'latest.json',dict(signature=digest(task),artifacts=artifacts,result=result))
    return result


def status(results):
    findings=[f for r in results for f in (r.get('judgment') or {}).get('findings',[])]
    states={f['physical_status'] for f in findings}
    return 'problem' if 'anomaly' in states else 'incomplete' if any(r['execution']!='succeeded' for r in results) else 'uncertain' if 'uncertain' in states else 'ok'


def report(root,viewer=None,overrides=None,output_root=None):
    root=Path(root).resolve();cfg=read_json(root/'input.json');rows=[];counts=Counter()
    for r in cfg['rows']:
        checks=[]
        for task in (t for t in cfg['tasks'] if t['sample_id']==r['sample_id']):
            result=(overrides.get(task['id']) if overrides is not None else saved_result(root,task)) or dict(execution='not_executed',judgment=None)
            counts[result['execution']]+=1
            checks.append(dict(task=task,result=result))
        primary=[x['result'] for x in checks if x['task']['primary']]
        rows.append(dict(r,checks=checks,status=status(primary)))
    data=dict(rows=rows,execution_counts=dict(counts),summary=dict(Counter(r['status'] for r in rows)),
        human18_summary=dict(Counter(r['status'] for r in rows if r['cohort']=='human18')),
        expected_calls=len(cfg['tasks']),scope=cfg['scope'],accuracy=None,semantic_accuracy_verified=False)
    if overrides is not None:data.update(parser_version=new.PARSER_VERSION,source_batch=str(root))
    atomic_json(Path(output_root or root)/'index.json',data)
    if viewer:render(root,Path(viewer),cfg,data)
    return {k:v for k,v in data.items() if k!='rows'}


def reparse(root,output,viewer=None):
    """只重读原回复修正窗口首帧语义；原实验、原判断和原文件保持冻结。"""
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if output==root:raise ValueError('derived_output_must_be_separate')
    cfg=read_json(root/'input.json');results={};audit=[];errors=[]
    for t in cfg['tasks']:
        prior=saved_result(root,t)
        result=dict(prior or dict(execution='not_executed',judgment=None))
        try:
            if not prior:raise ValueError('call_missing')
            saved=read_json(root/'calls'/t['id']/'latest.json')
            rp=next(root/a['path'] for a in saved['artifacts'] if a['path'].endswith('/response.json'))
            qp=next(root/a['path'] for a in saved['artifacts'] if a['path'].endswith('/request.json'))
            request=read_json(qp);response=read_json(rp)
            if request['evidence']!=t['evidence'] or request['human_labels_in_request'] is not False:raise ValueError('request_mismatch')
            for e in t['evidence']:
                if sha256(e['path'])!=e['sha256']:raise ValueError('frame_changed')
            if response['choices'][0].get('finish_reason')=='length':raise ValueError('truncated')
            if response['model']!=cfg['settings']['model']['model']:raise ValueError('model_changed')
            protocol=new if t['protocol']=='new' else old
            result.update(execution='succeeded',judgment=protocol.parse(response['choices'][0]['message']['content'],t['lane'],t['evidence']))
            audit.append(dict(task=t['id'],request_sha256=sha256(qp),response_sha256=sha256(rp)))
        except Exception as exc:
            result.update(execution='failed',judgment=None,error=type(exc).__name__)
            errors.append(dict(task=t['id'],error=type(exc).__name__))
        results[t['id']]=result
    for r in cfg['rows']:
        if sha256(r['source']['path'])!=r['source']['sha256']:errors.append(dict(sample_id=r['sample_id'],error='source_changed'))
        covered={e['frame'] for t in cfg['tasks'] if t['sample_id']==r['sample_id'] and t['name'].startswith('continuous_') for e in t['evidence']}
        if covered!=set(range(len(r['pts']))):errors.append(dict(sample_id=r['sample_id'],error='coverage_gap'))
    atomic_json(output/'response_audit.json',dict(records=audit,errors=errors,parser_version=new.PARSER_VERSION,parser_sha256=sha256(new.__file__)))
    atomic_json(output/'verification.json',dict(passed=not errors,checked_calls=len(audit),expected_calls=len(cfg['tasks']),errors=errors,semantic_accuracy_verified=False))
    return report(root,viewer,results,output)


def render(root,viewer,cfg,data):
    viewer.mkdir(parents=True,exist_ok=True);media=viewer/'media';media.mkdir(exist_ok=True)
    inputs=viewer/'regression_frames';inputs.mkdir(exist_ok=True)
    rows=[];labels={'problem':'异常候选','uncertain':'待确认','ok':'未检出明显异常','incomplete':'未完成'}
    previous=read_json(viewer/'feedback.json') if (viewer/'feedback.json').exists() else None
    baseline={r['sample_id']:r for r in (previous or {}).get('videos',[])}
    for r in data['rows']:
        h=r['human'];sid=r['sample_id'];v=view.model_base(h,dict(source_sha256=r['source']['sha256']))
        v.update(status=r['status'],original_status=labels[r['status']],physical_decision=labels[r['status']],
            video_path='media/'+Path(r['source']['path']).name,poster='',comparison=[],
            notes=('人标18条回归' if r['cohort']=='human18' else '额外诊断样本，不计入18条')+'。旧版：'+baseline.get(sid,{}).get('physical_decision','未载入')+'；点击时间跳转，展开可看实际输入帧与原回复。')
        link=media/Path(r['source']['path']).name
        if not link.exists():link.symlink_to(r['source']['path'])
        for c in r['checks']:
            t=c['task'];res=c['result'];j=res.get('judgment') or {}
            imgs=[]
            for e in t['evidence']:
                name=sid+'_'+e['sha256'][:16]+'.jpg';p=inputs/name
                if not p.exists():p.symlink_to(e['path'])
                imgs.append(dict(url='regression_frames/'+name,frame=e['frame'],pts=e['pts']))
            title={'same_frames_presence':'原抽帧 · 新提示 · 出现消失','same_frames_motion':'原抽帧 · 新提示 · 结构运动','old_prompt_repeat':'原抽帧 · 原提示重测'}.get(t['name'],('连续原帧 · 原提示对照' if t['protocol']=='old' else '连续原帧 · 新提示')+' '+str(round(t['evidence'][0]['pts'],2))+'–'+str(round(t['evidence'][-1]['pts'],2))+'秒')
            v['findings'].append(dict(label=title,observation=j.get('summary',''),execution=res['execution'],error=res.get('error'),
                raw=j,input_frames=imgs,evidence_times=sorted({r['pts'][i] for f in j.get('findings',[]) for i in f.get('referenced_frames',f['evidence_frames'])})))
            if t['primary']:
                for f in j.get('findings',[]):
                    v['observation_types'].append(f['category'])
                    if f['physical_status'] in {'anomaly','uncertain'}:
                        v['issue_types'].append(f['category'])
                        v['custom_reason']+=('；' if v['custom_reason'] else '')+f['observation']
        v['issue_types']=sorted(set(v['issue_types']));v['observation_types']=sorted(set(v['observation_types']))
        v['issue_labels']=[view.CATEGORIES[c] for c in v['issue_types']]
        v['human_reasons']=h['issue_labels'];v['human_custom']=h.get('custom_reason','');v['human_status']=h['status']
        v['comparison']=[dict(version='feedback',title='修改前',status=baseline.get(sid,{}).get('status','unreviewed')),
                         dict(version='human',title='历史人标',status=h['status'])]
        rows.append(v)
    catalog=(previous or {}).get('catalog',[])+[dict(id='regression',title='18条回归 + 2条诊断')]
    page=dict(id='regression',title='连续帧复查 · 18条回归与两条诊断',note=cfg['scope'],catalog=catalog,
        taxonomy_mode='direct',excluded=sorted(view.EXCLUDED),videos=rows,**view.statistics(rows))
    template=page_path('feedback_review.html').read_text().replace('同一批 360 条','18 条回归 + 2 条诊断')
    atomic_json(viewer/'regression.json',page)
    atomic_bytes(viewer/'regression.html',template.replace('__DATA__',json.dumps(page,ensure_ascii=False).replace('<','\\u003c')).encode())
    atomic_bytes(viewer/'feedback_review.js',asset_path('feedback_review.js').read_bytes())


def run(root,viewer,workers=8,cohort='all'):
    root=Path(root).resolve();cfg=read_json(root/'input.json')
    if cfg['code_sha256']!=code_digest():raise ValueError('code_changed_use_snapshot')
    if not 1<=workers<=16:raise ValueError('invalid_workers')
    with locked(root/'.lock'):
        ids={r['sample_id'] for r in cfg['rows'] if cohort=='all' or (cohort=='focus' and r['sample_id'] in FOCUS) or (cohort=='human18' and r['cohort']=='human18')}
        pending=[t for t in cfg['tasks'] if t['sample_id'] in ids and (saved_result(root,t) or {}).get('execution')!='succeeded']
        atomic_json(root/'execution.json',dict(status='running',pid=os.getpid(),pending=len(pending),workers=workers,cohort=cohort))
        started=time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(call,root,cfg,t) for t in pending]
            for f in as_completed(futures):
                f.result();report(root,viewer)
        result=report(root,viewer)
        atomic_json(root/'execution.json',dict(status='complete' if result['execution_counts'].get('succeeded')==len(cfg['tasks']) else 'partial',seconds=time.monotonic()-started,cohort=cohort))
        return result


def verify(root):
    root=Path(root);cfg=read_json(root/'input.json');errors=[];checked=0
    for r in cfg['rows']:
        if sha256(r['source']['path'])!=r['source']['sha256']:errors.append(dict(sample_id=r['sample_id'],error='source_changed'))
        coverage={e['frame'] for t in cfg['tasks'] if t['sample_id']==r['sample_id'] and t['name'].startswith('continuous_') for e in t['evidence']}
        if coverage!=set(range(len(r['pts']))):errors.append(dict(sample_id=r['sample_id'],error='coverage_gap'))
    for t in cfg['tasks']:
        try:
            res=saved_result(root,t)
            if not res or res['execution']!='succeeded':raise ValueError('model_not_succeeded')
            saved=read_json(root/'calls'/t['id']/'latest.json')
            response=next(root/a['path'] for a in saved['artifacts'] if a['path'].endswith('/response.json'))
            request=next(root/a['path'] for a in saved['artifacts'] if a['path'].endswith('/request.json'))
            req=read_json(request)
            if req['evidence']!=t['evidence'] or req['human_labels_in_request'] is not False:raise ValueError('input_boundary_failed')
            for e in t['evidence']:
                if sha256(e['path'])!=e['sha256']:raise ValueError('frame_changed')
            op=new if t['protocol']=='new' else old
            raw=read_json(response)
            if raw['model']!=cfg['settings']['model']['model']:raise ValueError('model_changed')
            if op.parse(raw['choices'][0]['message']['content'],t['lane'],t['evidence'])!=res['judgment']:raise ValueError('raw_parse_mismatch')
            checked+=1
        except Exception as exc:errors.append(dict(task=t['id'],error=type(exc).__name__))
    out=dict(passed=not errors,checked_calls=checked,expected_calls=len(cfg['tasks']),errors=errors,semantic_accuracy_verified=False)
    atomic_json(root/'verification.json',out);return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','report','verify','reparse'])
    p.add_argument('--root',required=True);p.add_argument('--baseline');p.add_argument('--human-html');p.add_argument('--viewer');p.add_argument('--output');p.add_argument('--workers',type=int,default=8);p.add_argument('--cohort',choices=['all','focus','human18'],default='all');p.add_argument('--prompt-key',action='store_true');a=p.parse_args()
    if a.action=='prepare':out=prepare(a.root,a.baseline,a.human_html)
    elif a.action=='run':
        if a.prompt_key:os.environ['PIPELINE_MODEL_API_KEY']=getpass.getpass('MaaS key (hidden): ')
        out=run(a.root,a.viewer,a.workers,a.cohort)
    elif a.action=='report':out=report(a.root,a.viewer)
    elif a.action=='reparse':out=reparse(a.root,a.output,a.viewer)
    else:out=verify(a.root)
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()

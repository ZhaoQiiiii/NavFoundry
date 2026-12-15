"""同一批 360 视频的 Caption 对照；旧版/新版筛查只读，已有成功项不再调用。

prepare / run / summarize / verify / replay 分开执行。等待已启动筛查结束后
再批量请求同一共享模型，避免两个客户端把服务队列压到超时。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import time
from video2data.common.storage.local import atomic_json, read_json, sha256, digest, locked
from video2data.common.lineage.client import Outbox, query_run, query_graph
from video2data.tasks.annotation.vlm_caption import lingbot_caption as op
from . import badcase_specialists as lineage


def code_hash():
    from video2data.common.inference import gateway
    return digest([sha256(Path(__file__)),sha256(Path(op.__file__)),sha256(op.REFERENCE),sha256(Path(gateway.__file__))])


def prepare(root, source, old):
    root=Path(root);source=Path(source);old=Path(old);root.mkdir(parents=True,exist_ok=True)
    cfg=read_json(source/'input.json');previous=read_json(old/'input.json')
    a={r['sample_id']:r['source']['sha256'] for r in cfg['rows']}
    b={r['sample_id']:r['source']['sha256'] for r in previous['rows']}
    if a!=b:raise ValueError('comparison_sources_do_not_match')
    frozen=dict(schema='caption-comparison-v1',namespace=root.name.replace('-','_'),
        old_screening_root=str(old.resolve()),new_screening_root=str(source.resolve()),
        model=cfg['model'],lineage_endpoint=cfg['lineage_endpoint'],source_datasets=cfg['source_datasets'],rows=cfg['rows'],
        settings=dict(max_image_side=cfg['settings']['max_image_side'],max_tokens=1400,prompt_version=op.VERSION,
                      sampling='reuse_new_screening_full_range_source_pts',same_model=True,pure_prompt_ab=False),
        code_sha256=code_hash(),source_input_sha256=sha256(source/'input.json'))
    path=root/'input.json'
    if path.exists() and read_json(path)!=frozen:raise ValueError('frozen_comparison_input_changed')
    if not path.exists():atomic_json(path,frozen)
    for row in frozen['rows']:
        sid=row['sample_id'];original=read_json(source/'samples'/sid/'prepared.json')
        if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('source_changed')
        dest=root/'samples'/sid;dest.mkdir(parents=True,exist_ok=True);evidence=[]
        for frame in original['evidence']:
            src=Path(frame['path']);target=dest/src.name
            if sha256(src)!=frame['sha256']:raise ValueError('prepared_frame_changed')
            if not target.exists():shutil.copyfile(src,target)
            if sha256(target)!=frame['sha256']:raise ValueError('comparison_frame_changed')
            evidence.append({**frame,'path':str(target.resolve())})
        if evidence[0]['frame']!=0 or evidence[-1]['frame']!=len(row['pts'])-1:
            raise ValueError('caption_must_cover_first_last_source_frame')
        value=dict(sample_id=sid,source_sha256=row['source']['sha256'],evidence=evidence)
        prepared=dest/'prepared.json'
        if prepared.exists() and read_json(prepared)!=value:raise ValueError('prepared_manifest_changed')
        if not prepared.exists():atomic_json(prepared,value)
    lineage.complete(root,'prepare','01-准备同视频Caption对照',frozen['source_datasets'],path)
    return summarize(root)


def run_one(root,row,cfg,retry=False):
    root=Path(root);dest=root/'samples'/row['sample_id'];prepared=read_json(dest/'prepared.json')
    signature=digest(dict(code=cfg['code_sha256'],source=row['source']['sha256'],prepared=prepared,settings=cfg['settings'],model=cfg['model']))
    with locked(dest/'caption.lock'):
        if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('source_changed')
        if any(sha256(e['path'])!=e['sha256'] for e in prepared['evidence']):raise ValueError('frame_changed')
        p=dest/'caption.json'
        if p.exists():
            old=read_json(p)
            if old['signature']!=signature:raise ValueError('caption_signature_changed')
            if old['execution']=='succeeded':
                if any(sha256(dest/f)!=h for f,h in old['artifacts'].items()):raise ValueError('caption_artifact_changed')
                return old
            if not retry:return old
        attempt=dest/f'attempt_{len(list(dest.glob("attempt_*")))+1:03d}'
        result=op.annotate(row,prepared['evidence'],cfg['model'],attempt,cfg['settings'])
        result.update(signature=signature,attempt=attempt.name,artifacts={str(p.relative_to(dest)):sha256(p) for p in attempt.iterdir() if p.is_file()})
        atomic_json(p,result);return result


def screening_summary(record):
    """同一份原回答分别观察两个判定层，避免把改规则误称为模型变好。"""
    if not record:return dict(status='pending',complete=False,raw_positive_lanes=[],gated_positive_lanes=[],disagreement_lanes=[])
    raw=[];gated=[];different=[]
    from video2data.tasks.annotation.vlm_caption.badcase_evidence import evidence_gate
    for lane,v in record.get('lanes',{}).items():
        rounds=[v[k] for k in ('primary_judgment','recheck_judgment') if k in v]
        if not rounds and 'judgment' in v:rounds=[v['judgment']]
        if any(x.get('status')=='clear_anomaly' for x in rounds):raw.append(lane)
        if len({x.get('status') for x in rounds})>1:different.append(lane)
        for x in rounds:
            if x.get('status')=='clear_anomaly':
                if 'visibility_before' not in x or evidence_gate(x)['status']=='clear_anomaly':gated.append(lane);break
    return dict(status=record['status'],complete=record['all_checks_complete'],raw_positive_lanes=raw,
                gated_positive_lanes=gated,disagreement_lanes=different)


def summarize(root):
    root=Path(root);cfg=read_json(root/'input.json');indices=[]
    for key in ('old_screening_root','new_screening_root'):
        p=Path(cfg[key])/'index.json';indices.append({r['sample_id']:r for r in read_json(p)['rows']} if p.exists() else {})
    rows=[];counts=Counter()
    for r in cfg['rows']:
        sid=r['sample_id'];p=root/'samples'/sid/'caption.json';caption=read_json(p) if p.exists() else dict(execution='not_started')
        counts[caption['execution']]+=1
        old,new=(screening_summary(index.get(sid)) for index in indices)
        rows.append(dict(sample_id=sid,task=r['task'],dataset=r['dataset'],source_path=r['source']['path'],source_sha256=r['source']['sha256'],
            old_caption=r['caption'],caption=caption,old_screening=old,new_screening=new,
            candidate=old['status']=='abnormal' or bool(new['raw_positive_lanes']) or new['status']=='review',
            human_review='unreviewed',training_eligible=False))
    result=dict(expected=len(rows),counts=dict(counts),caption_finished=all(x['caption']['execution']=='succeeded' for x in rows),
        screening_finished=all(x['new_screening']['complete'] for x in rows),rows=rows,model=cfg['model']['model'],
        note='描述风格对照；历史中文Caption与本次英文Caption的抽帧和指令输入不同，不是纯Prompt消融；模型筛查结果不是人工真值。',updated_at=time.time())
    atomic_json(root/'index.json',result);return result


def run(root,workers=8,limit=None,wait_screening=False):
    root=Path(root);cfg=read_json(root/'input.json')
    if cfg['code_sha256']!=code_hash():raise ValueError('use_frozen_code_or_new_comparison')
    if not 1<=workers<=16:raise ValueError('invalid_comparison_workers')
    started=time.time()
    with locked(root/'run.lock'):
        state=dict(pid=os.getpid(),started=started,status='waiting_for_screening' if wait_screening else 'running',workers=workers)
        atomic_json(root/'execution.json',state)
        if wait_screening:
            path=Path(cfg['new_screening_root'])/'execution.json'
            while True:
                upstream=read_json(path)
                if upstream.get('status') in {'complete','failed'}:
                    state['upstream_terminal_status']=upstream['status'];break
                if upstream.get('status')=='blocked' or not Path('/proc/'+str(upstream.get('pid'))).exists():
                    state.update(status='blocked',reason='upstream_not_finished',updated_at=time.time());atomic_json(root/'execution.json',state);return
                summarize(root);state['updated_at']=time.time();atomic_json(root/'execution.json',state);time.sleep(30)
        state.update(status='running',inference_started=time.time());atomic_json(root/'execution.json',state)
        inputs=[lineage.output_ref(root,'prepare')];lineage.stage(root,'caption','02-Lingbot风格完整时间Caption',inputs)
        selected=cfg['rows'][:limit] if limit else cfg['rows']
        try:
            # 完成项查哈希后复用；只有失败项有限重试一次。
            for retry in (False,True):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures=[pool.submit(run_one,root,row,cfg,retry) for row in selected]
                    for future in as_completed(futures):
                        result=future.result();summary=summarize(root)
                        print(json.dumps(dict(status=result['execution'],counts=summary['counts']),ensure_ascii=False),flush=True)
            summary=summarize(root)
            if not summary['caption_finished']:
                state.update(status='partial' if limit else 'failed',ended=time.time(),counts=summary['counts']);atomic_json(root/'execution.json',state);return
            manifest=root/'caption_manifest.json';atomic_json(manifest,dict(rows=[dict(sample_id=r['sample_id'],source_sha256=r['source_sha256'],caption=r['caption']) for r in summary['rows']],code_sha256=cfg['code_sha256']))
            lineage.complete(root,'caption','02-Lingbot风格完整时间Caption',inputs,manifest)
            verification=verify(root)
            state.update(status='complete' if verification['passed'] else 'failed',ended=time.time(),verification=verification)
            atomic_json(root/'execution.json',state)
        except Exception as exc:
            state.update(status='failed',error=type(exc).__name__,ended=time.time());atomic_json(root/'execution.json',state);raise


def verify(root):
    """从原视频、原回复和帧清单取证；格式合格不能算筛查准确率。"""
    root=Path(root);cfg=read_json(root/'input.json');errors=[];checked=0
    for row in cfg['rows']:
        try:
            dest=root/'samples'/row['sample_id'];v=read_json(dest/'caption.json');prepared=read_json(dest/'prepared.json')
            if v['execution']!='succeeded':raise ValueError('caption_failed')
            if sha256(row['source']['path'])!=row['source']['sha256']:raise ValueError('source_changed')
            if any(sha256(dest/p)!=h for p,h in v['artifacts'].items()):raise ValueError('artifact_changed')
            if any(sha256(e['path'])!=e['sha256'] or row['pts'][e['frame']]!=e['pts'] for e in prepared['evidence']):raise ValueError('source_frame_mapping_changed')
            raw=read_json(dest/v['attempt']/'response.json')
            request=read_json(dest/v['attempt']/'request.json')
            if raw['model']!=cfg['model']['model'] or request['evidence']!=prepared['evidence']:raise ValueError('model_or_evidence_mismatch')
            if request['prompt']!=op.prompt():raise ValueError('prompt_changed')
            parsed=op.parse_caption(raw['choices'][0]['message']['content'],row['pts'][-1])
            if parsed['caption']!=v['caption']:raise ValueError('caption_response_mismatch')
            checked+=1
        except Exception as exc:errors.append(dict(sample_id=row['sample_id'],error=type(exc).__name__))
    lineage_checks=[]
    for folder in sorted((root/'lineage').iterdir()):
        Outbox(folder/'outbox',cfg['lineage_endpoint']).drain()
        state=read_json(folder/'state.json')
        try:
            query=query_run(cfg['lineage_endpoint'],state['run_id'])
            graph=json.dumps(query_graph(cfg['lineage_endpoint'],state['namespace'],state['job_name']),ensure_ascii=False)
            done=read_json(folder/'complete.json')
            events=[read_json(p) for p in (folder/'outbox/sent').glob('*.json')]
            completed=[e for e in events if e['eventType']=='COMPLETE']
            ok=(query.get('state')=='COMPLETED' and done['output']['name'] in graph and len(completed)==1
                and all(item['name'] in graph for item in completed[0]['inputs'])
                and not list((folder/'outbox/pending').glob('*.json')))
        except Exception:ok=False
        lineage_checks.append(dict(stage=folder.name,verified=ok))
    value=dict(passed=checked==len(cfg['rows']) and len(lineage_checks)==2 and all(x['verified'] for x in lineage_checks),
               checked=checked,expected=len(cfg['rows']),errors=errors,lineage=lineage_checks,human_accuracy_measured=False,verified_at=time.time())
    atomic_json(root/'verification.json',value);return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','summarize','verify','replay'])
    parser.add_argument('--root',required=True);parser.add_argument('--source');parser.add_argument('--old');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--limit',type=int);parser.add_argument('--wait-screening',action='store_true');args=parser.parse_args()
    if args.command=='prepare':value=prepare(args.root,args.source,args.old)
    elif args.command=='run':value=run(args.root,args.workers,args.limit,args.wait_screening)
    elif args.command=='verify':value=verify(args.root)
    elif args.command=='replay':value=lineage.replay(args.root)
    else:value=summarize(args.root)
    if isinstance(value,dict):print(json.dumps({k:v for k,v in value.items() if k!='rows'},ensure_ascii=False))

if __name__=='__main__':main()

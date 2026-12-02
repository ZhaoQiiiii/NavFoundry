"""Publish observed dense-review decisions, without sending labels to inference."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import os
import time

from web.backend.prompt_screening_results import read,write_changed
from web.backend.resources import page_path


def media_link(output,relative,source):
    p=output/relative;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists() and not p.is_symlink():p.symlink_to(Path(source).resolve())
    return relative


def publish(root,output,once=False):
    root,output=Path(root),Path(output)
    (output/'dense_review.html').write_text(page_path('dense_review.html').read_text())
    cached={}
    while True:
        index=read(root/'index.json');state=read(root/'execution.json')
        lanes={}
        for path in root.glob('execution_*.json'):
            lane=path.stem.removeprefix('execution_')
            entry=read(path)
            if entry.get('status')=='running':
                try:os.kill(entry['pid'],0)
                except ProcessLookupError:entry['status']='stopped'
            lanes[lane]={k:entry[k] for k in ('status','pilot') if k in entry}
        if lanes:
            states={v['status'] for v in lanes.values()}
            counts=index.get('counts',{})
            state=dict(status='running' if 'running' in states else
                       'partial' if counts.get('failed') or counts.get('queued') else 'completed')
        human={r['sample_id']:r for r in read(output/'live_human_compare.json').get('rows',[])}
        rows=[]
        for row in index.get('rows',[]):
            sid=row['sample_id'];version=row['version'];ref=human.get(sid,{})
            h=ref.get('human',{});data=dict(row,task=ref.get('task_name') or h.get('task_name') or sid,human_status=h.get('status'),
                human_reasons=h.get('issue_labels',[]),human_note=h.get('custom_reason') or h.get('notes'),
                video_url=ref.get('video_url'))
            file=root/'jobs'/version/sid/'result.json'
            if file.exists():
                stamp=file.stat().st_mtime_ns;key=(version,sid)
                if cached.get(key,(None,))[0]!=stamp:
                    r=read(file);detail=dict(row,summary='',original_findings=[],evidence=[],crops=[],checks=[])
                    job=read(file.parent/'input.json')
                    detail['original_findings']=job.get('original_findings',[])
                    req=read(file.parent/r.get('attempt','unknown')/'request.json')
                    u=req.get('user',{});detail.update(instruction=u.get('instruction'),generation_prompt=u.get('generation_prompt'),
                        actual_model=r.get('actual_model'),requirements=u.get('requirements',[]))
                    if r.get('execution')=='succeeded':
                        detail['summary']=r['judgment']['summary'];detail['checks']=r['judgment']['checks']
                        attempt=file.parent/r['attempt']
                        detail['raw_answer']=read(attempt/'answer.json') or r['judgment']
                        manifests=read(attempt/'windows.json')
                        if isinstance(manifests,list):
                            detail['window_answers']=[]
                            for entry in manifests:
                                record=Path(entry['result']);saved=read(record)
                                response=read(record.parent/saved['attempt']/'response.json')
                                detail['window_answers'].append(dict(window=entry['window'],
                                    frames=entry['frame_ids'],
                                    answer=response['choices'][0]['message']['content'],
                                    normalized=bool(saved.get('normalization'))))
                        cited={n for c in detail['checks'] for n in c['evidence_frames']}
                        for f in req['evidence']:
                            n=f['source_frame'];kind=f['view']
                            if kind=='full' and n not in cited:continue
                            url=media_link(output,f'dense_review_media/{version}/{sid}/{kind}_{n}.jpg',f['path'])
                            detail['evidence' if kind=='full' else 'crops'].append(dict(
                                frame=n,pts=f['pts_s'],url=url,kind=kind))
                    url=f'dense_review_details/{version}/{sid}.json';write_changed(output/url,detail)
                    cached[key]=(stamp,url,r.get('basis'),r.get('execution'))
                data['detail_url']=cached[key][1]
            rows.append(data)
        now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        write_changed(output/'dense_review.json',dict(updated_at=now,total=index.get('total',0),
            counts=index.get('counts',{}),status=state.get('status','prepared'),
            pilot=state.get('pilot',False),lanes=lanes,rows=rows,training_eligible=False))
        if once:return
        time.sleep(12)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--once',action='store_true');a=p.parse_args();publish(a.root,a.output,a.once)

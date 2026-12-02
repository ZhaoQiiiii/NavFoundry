"""Publish a read-only live view of existing CLI workers; never starts models."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

from web.backend.resources import page_path


def read(path, default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default or {}


def status(root):
    root=Path(root)
    sources={r['sample_id']:r for r in (json.loads(l) for l in (root/'input.jsonl').read_text().splitlines())}
    result={'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
            'target_concurrency':8,'lanes':[],'human_confirmation_complete':False,
            'workflow':read(root/'FROZEN.json').get('schema_version')}
    for lane in ['luna','terra']:
        folder=root/'models'/lane;state=read(folder/'execution.json');index=read(folder/'index.json')
        try:os.kill(state['pid'],0);alive=True
        except (ProcessLookupError,KeyError):alive=False
        alive=alive and state.get('status') in {'running','draining'}
        active=[]
        for p in (folder/'active').glob('*.json'):
            call=read(p)
            if not call or not alive or call.get('scheduler_pid')!=state.get('pid'):continue
            source=sources.get(call['sample_id'],{})
            call.update(elapsed_seconds=round(time.time()-call['started_at']),
                        video_url='media/'+Path(source.get('source_video','')).name)
            active.append(call)
        paths=sorted((folder/'calls').glob('**/latest.json'),key=lambda p:p.stat().st_mtime)
        errors=Counter()
        for p in paths:
            r=read(p).get('result',{})
            if r.get('execution')!='succeeded':errors[r.get('error','unknown')]+=1
        last=read(paths[-1]).get('result',{}) if paths else {}
        latest={'sample_id':last.get('sample_id'),'phase':last.get('phase'),
                'seconds':last.get('seconds'),'execution':last.get('execution'),
                'summary':(last.get('judgment') or {}).get('summary'),
                'model_identity':last.get('identity',{}).get('actual')}
        display_model=latest['model_identity'] or index.get('model') or next((a.get('expected_model') for a in active),None)
        result['lanes'].append(dict(lane=lane,model=display_model,pid=state.get('pid'),
            execution_status=state.get('status','unknown'),
            running=alive,workers=state.get('workers',1),completed=index.get('completed',0),
            total=state.get('selected_samples',360) if state.get('cohort')=='development' else 360,
            dataset_total=360,cohort=state.get('cohort','full'),
            counts=index.get('counts',{}),failed_calls=sum(errors.values()),
            errors=dict(errors),active=active,last=latest))
    # Completed/paused lanes have no running capacity. A recovery can use fewer
    # workers than the original eight-slot launch without changing the judge.
    result['target_concurrency']=sum(lane['workers'] for lane in result['lanes'] if lane['running'])
    result['active_calls']=sum(len(lane['active']) for lane in result['lanes'])
    return result


def publish(root,output,once=False,page_name='live_execution.html'):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if page_name not in {'live_execution.html','live_execution_two_pass.html'}:
        raise ValueError('unsupported_monitor_page_name')
    json_name=Path(page_name).with_suffix('.json').name
    html=page_path('prompt_screening_live.html').read_text()
    html=html.replace('live_execution.json',json_name)
    if page_name=='live_execution_two_pass.html':
        html=html.replace('Luna / Terra · 实时执行','新版两次检查 · 实时执行')
        html=html.replace('Luna / Terra 正在处理什么','新版：整段视频，两次检查')
        html=html.replace('同一批视频、同一份 Prompt 和帧图；各组独立调用，实际并发见右侧运行记录。',
            '先全片盲审，再核对 Prompt；固定开发集验证。实际并发见右侧，已完成组不重复启动。')
    result_page='live_results_two_pass.html' if 'two_pass' in page_name else 'live_results.html'
    html=html.replace('RESULT_PAGE',result_page)
    (output/page_name).write_text(html)
    for line in (root/'input.jsonl').read_text().splitlines():
        row=json.loads(line);source=Path(row['source_video']);target=output/'media'/source.name
        target.parent.mkdir(exist_ok=True)
        if not target.exists() and not target.is_symlink():target.symlink_to(source)
    # 展示进程独立于推理进程；刷新或重启页面不会重复调用模型。
    from web.backend.prompt_screening_results import ResultsPublisher
    results=ResultsPublisher(root,output,page_name)
    while True:
        data=status(root);tmp=output/(json_name+'.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.replace(output/json_name)
        results.update(data)
        if once:return data
        time.sleep(5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--once',action='store_true')
    p.add_argument('--page-name',default='live_execution.html');a=p.parse_args()
    publish(a.root,a.output,a.once,a.page_name)

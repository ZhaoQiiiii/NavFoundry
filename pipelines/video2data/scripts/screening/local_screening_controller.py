"""有限重试的开发集控制器；不代填人标，不自动启动留出/360全量。"""
import argparse
import getpass
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[4] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from video2data.common.storage.local import atomic_json
from video2data.workflows.web_video_to_dataset import local_screening as workflow

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--ask-key',action='store_true');a=p.parse_args();root=Path(a.root).resolve()
    if a.ask_key:os.environ['PIPELINE_MODEL_API_KEY']=getpass.getpass('Model key (hidden): ')
    state=dict(status='running',pid=os.getpid(),started_at=time.time(),stages=[])
    atomic_json(root/'controller.json',state)
    try:
        for stage in ['localize','evidence','screen']:
            if stage=='screen':
                # 先测输入图片最多的一次调用，确认接口能接收逐对象局部图。
                # 已成功的探测记录会被批次复用，不多做一次模型判断。
                cfg=workflow.config(root);choices=[]
                from video2data.common.storage.local import read_json
                for row in workflow.chosen_rows(cfg,'development'):
                    ep=root/'samples'/row['sample_id']/'evidence.json'
                    if not ep.exists():continue
                    ev=read_json(ep)
                    for task in workflow.tasks(row,ev):choices.append((len(task['evidence'])*(1+len(ev['crops']['regions'])),row,task))
                if not choices:raise ValueError('no_preflight_evidence')
                _,row,task=max(choices,key=lambda x:x[0])
                probe=workflow.inspect_one(root,cfg,row,task,'B')
                state['preflight']=dict(sample_id=row['sample_id'],task=task['name'],execution=probe['execution'],error=probe.get('error'))
                atomic_json(root/'controller.json',state)
                if probe['execution']!='succeeded':raise ValueError('largest_request_preflight_failed')
            for attempt in range(2 if stage!='evidence' else 1):
                result=workflow.run(root,stage,a.workers)
                state['stages'].append(result);atomic_json(root/'controller.json',state)
                if result['status']=='complete':break
        state['verification']=workflow.verify(root)
        state['lineage']=workflow.replay(root)
        state['status']='development_complete_waiting_human' if state['verification']['passed'] and state['lineage']['passed'] else 'partial_requires_attention'
    except Exception as exc:
        state.update(status='blocked',error=type(exc).__name__)
    state['finished_at']=time.time();atomic_json(root/'controller.json',state)
    print(state['status'],flush=True)

if __name__=='__main__':main()

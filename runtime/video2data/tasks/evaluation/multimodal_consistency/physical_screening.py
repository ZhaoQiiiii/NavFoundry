"""独立验收专项筛选：重新解析原回答、核对帧图、清单与指定血缘 Run。

验证的是执行及来源证据，不把工程验收当成异常检测准确率。
"""
import argparse,json,hashlib,time
from pathlib import Path
from collections import Counter
import cv2
from video2data.common.storage.local import read_json,sha256,atomic_json
from video2data.common.lineage.client import query_run,query_graph
from video2data.tasks.annotation.vlm_caption.physical_screening import parse,decision


def verify(output, endpoint, expected=360):
    output=Path(output);index=read_json(output/'index.json');assert index['finished']
    rows=index['rows'];assert len(rows)==expected and len({r['sample_id'] for r in rows})==expected
    frame_checks=0;calls={};groups={}
    for row in rows:
        assert row['execution']=='succeeded' and not row['training_eligible']
        assert sha256(row['source_path'])==row['source_sha256']
        folder=output/'samples'/row['sample_id']
        for relative,h in row['artifact_hashes'].items():assert sha256(folder/relative)==h
        dispositions=[]
        cap=cv2.VideoCapture(row['source_path'])
        try:
            for w in row['windows']:
                checked=[]
                for p in w['passes']:
                    d=folder/w['window_id'];response=read_json(d/(p['phase']+'_response.json'));request=read_json(d/(p['phase']+'_request.json'))
                    assert response['model']==row['model']
                    assert request['evidence']==p['evidence']
                    result=parse(response['choices'][0]['message']['content'],[e['frame'] for e in p['evidence']])
                    assert result==p['result'];checked.append(dict(result=result))
                    for e in (p['evidence'][0],p['evidence'][-1]):
                        cap.set(cv2.CAP_PROP_POS_FRAMES,e['frame']);ok,image=cap.read();assert ok
                        ok,encoded=cv2.imencode('.jpg',image);assert ok
                        assert hashlib.sha256(encoded.tobytes()).hexdigest()==sha256(d/e['image']);frame_checks+=1
                assert decision(checked)['disposition']==w['disposition'];dispositions.append(w['disposition'])
                for receipt in read_json(folder/w['window_id']/'service_receipts.json'):calls[receipt['client_request_id']]=receipt
        finally:cap.release()
        expected_decision='exclude' if 'exclude' in dispositions else 'review' if 'review' in dispositions else 'retain'
        assert row['disposition']==expected_decision;groups.setdefault(row['dataset'],[]).append(row)
    for name,group in groups.items():
        root=output/'groups'/name;state=read_json(root/'complete.json')
        assert sha256(root/'manifest.json')==state['manifest_sha256']
        assert not list((root/'outbox/pending').glob('*.json'))
        run=query_run(endpoint,state['run_id']);assert run['state']=='COMPLETED'
        graph=query_graph(endpoint,state['namespace'],state['job_name'])
        source=state['input_dataset'];assert source in json.dumps(graph,ensure_ascii=False)
        events=[read_json(p) for p in (root/'outbox/sent').glob('*.json')]
        completed=[e for e in events if e['eventType']=='COMPLETE' and e['run']['runId']==state['run_id']]
        assert len(completed)==1
        assert completed[0]['outputs'][0]['name'] in json.dumps(graph,ensure_ascii=False)
        assert len(read_json(root/'manifest.json')['rows'])==len(group)
    for name in ('retain','exclude','review'):
        ids={x['sample_id'] for x in read_json(output/(name+'.json'))['samples']}
        assert ids=={r['sample_id'] for r in rows if r['disposition']==name}
    report=dict(passed=True,samples=len(rows),counts=dict(Counter(r['disposition'] for r in rows)),
        independently_decoded_frame_checks=frame_checks,live_lineage_groups=len(groups),current_model_requests=len(calls),
        frozen_model_http_seconds=sum(r.get('http_seconds',0) for r in calls.values()),
        human_labels_merged=0,scope='来源、执行、清单与血缘验收；不证明模型准确率',verified_at=time.time())
    atomic_json(output/'verification.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--endpoint',required=True);p.add_argument('--expected',type=int,default=360);a=p.parse_args();print(json.dumps(verify(a.output,a.endpoint,a.expected),ensure_ascii=False))

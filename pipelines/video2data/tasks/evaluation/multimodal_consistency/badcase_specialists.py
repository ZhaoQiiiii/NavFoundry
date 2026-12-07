"""独立读取原回答、原视频和 Marquez，不能照抄主流程的成功标记。"""
from collections import Counter
import hashlib,json,time
from pathlib import Path
import cv2
from video2data.common.storage.local import read_json,sha256,atomic_json
from video2data.common.lineage.client import query_run,query_graph
from video2data.tasks.annotation.vlm_caption.badcase_specialists import parse, combine
from video2data.tasks.annotation.vlm_caption import badcase_evidence as ev

def verify(root):
    root=Path(root);cfg=read_json(root/'input.json');protocol=cfg['settings'].get('evidence_protocol');index=read_json(root/'index.json');assert index['finished']
    assert len(index['rows'])==len(cfg['rows']);calls=0;frames=0;statuses=Counter()
    for row in index['rows']:
        assert sha256(row['source_path'])==row['source_sha256'] and not row['training_eligible']
        folder=root/'samples'/row['sample_id'];p=read_json(folder/'prepared.json');bad=[];doubt=False
        cap=cv2.VideoCapture(row['source_path'])
        try:
            for e in (p['evidence'][0],p['evidence'][len(p['evidence'])//2],p['evidence'][-1]):
                cap.set(cv2.CAP_PROP_POS_FRAMES,e['frame']);ok,img=cap.read();assert ok
                ok,encoded=cv2.imencode('.jpg',img);assert ok
                assert hashlib.sha256(encoded.tobytes()).hexdigest()==e['sha256'];frames+=1
        finally:cap.release()
        for e in p['evidence']+p.get('verification_evidence',[]):assert sha256(e['path'])==e['sha256']
        for lane in cfg['settings']['lanes']:
            r=read_json(folder/lane/'result.json');assert r==row['lanes'][lane] and r['execution']=='succeeded'
            for name,h in r['artifacts'].items():assert sha256(folder/lane/name)==h
            d=folder/lane/r['attempt'];response=read_json(d/'response.json');request=read_json(d/'request.json')
            assert response['model']==cfg['model']['model'] and request['evidence']==p['evidence']
            j=parse(response['choices'][0]['message']['content'],lane,[e['frame'] for e in p['evidence']],protocol);calls+=1
            if protocol == ev.PROTOCOL:
                assert j==r['primary_judgment'];gated=ev.evidence_gate(j)
                if gated['status']=='no_visible_anomaly' and lane not in cfg['settings'].get('always_verify_lanes',[]):
                    assert r['verification_execution']=='not_needed';j=gated
                else:
                    assert r['verification_execution']=='succeeded'
                    other=read_json(d/'recheck/response.json');other_request=read_json(d/'recheck/request.json')
                    assert other['model']==cfg['model']['model'] and other_request['evidence']==p['verification_evidence']
                    assert other_request['focus']==j['subject']
                    check=parse(other['choices'][0]['message']['content'],lane,[e['frame'] for e in p['verification_evidence']],protocol);calls+=1
                    assert check==r['recheck_judgment'];j=ev.combine_verified(j,check)
            elif lane in cfg['settings'].get('independent_recheck_lanes', []):
                assert j==r['primary_judgment']
                other=read_json(d/'recheck/response.json');other_request=read_json(d/'recheck/request.json')
                assert other['model']==cfg['model']['model'] and other_request['evidence']==p['evidence']
                check=parse(other['choices'][0]['message']['content'],lane,[e['frame'] for e in p['evidence']]);calls+=1
                assert check==r['recheck_judgment'];j=combine(j,check)
            assert j==r['judgment']
            if j['status']=='clear_anomaly':bad.append(lane)
            if j['status']=='uncertain':doubt=True
        expected='abnormal' if bad else 'review' if doubt else 'no_visible_anomaly';assert row['status']==expected;statuses[expected]+=1
    publication=read_json(root/'publication.json');assert sha256(publication['manifest'])==publication['sha256']
    pub=read_json(publication['manifest']);assert pub['rows']==index['rows']
    for status in ('abnormal','review','no_visible_anomaly'):
        values=read_json(Path(publication['manifest']).parent/(status+'.json'))
        assert {x['sample_id'] for x in values}=={x['sample_id'] for x in index['rows'] if x['status']==status}
    runs=0
    for key in ['prepare',*cfg['settings']['lanes'],'publish']:
        d=root/'lineage'/key;s=read_json(d/'state.json');done=read_json(d/'complete.json')
        assert not list((d/'outbox/pending').glob('*.json'))
        assert query_run(cfg['lineage_endpoint'],s['run_id'])['state']=='COMPLETED'
        graph=json.dumps(query_graph(cfg['lineage_endpoint'],s['namespace'],s['job_name']),ensure_ascii=False)
        assert done['output']['name'] in graph
        events=[read_json(p) for p in (d/'outbox/sent').glob('*.json')];finished=[e for e in events if e['eventType']=='COMPLETE'];assert len(finished)==1
        for item in finished[0]['inputs']:assert item['name'] in graph
        runs+=1
    report=dict(passed=True,samples=len(index['rows']),model_results=calls,decoded_frames=frames,lineage_runs=runs,counts=dict(statuses),verified_at=time.time(),human_accuracy_measured=False)
    atomic_json(root/'verification.json',report);return report

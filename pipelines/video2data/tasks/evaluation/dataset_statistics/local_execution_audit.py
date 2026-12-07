"""重新读源视频和模型原回复，独立核对帧对应、服务实例及四组执行量。"""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import cv2
from video2data.common.storage.local import atomic_json,read_json,sha256


def audit(root,cohort='development',selected_arms=None):
    root=Path(root);cfg=read_json(root/'input.json');failures=[];frames_checked=0;samples=[]
    rows=[r for r in cfg['rows'] if cohort=='full' or r['cohort']==cohort]
    selected_arms=selected_arms or ['A','B','C','D']
    for row in rows:
        sid=row['sample_id'];source=row['source'];ep=root/'samples'/sid/'evidence.json'
        if not ep.exists():failures.append(sid+':evidence_missing');continue
        ev=read_json(ep)
        if not Path(source['path']).is_file() or sha256(source['path'])!=source['sha256']:failures.append(sid+':source_hash_changed');continue
        try:
            probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',source['path']],capture_output=True,check=True,text=True)
            pts=[float(f['best_effort_timestamp_time']) for f in json.loads(probe.stdout)['frames']]
            if len(pts)!=len(row['pts']) or any(abs(a-b)>1e-5 for a,b in zip(pts,row['pts'])):raise ValueError('source_pts_mismatch')
            cap=cv2.VideoCapture(source['path']);selected={0,len(pts)//2,len(pts)-1};count=0
            for i in range(len(pts)):
                ok,im=cap.read()
                if not ok:raise ValueError('source_decode_failed')
                if i in selected:
                    ok,encoded=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95])
                    if not ok or hashlib.sha256(encoded.tobytes()).hexdigest()!=ev['decoded']['frames'][i]['sha256']:raise ValueError('decoded_frame_mismatch')
                    count+=1
            cap.release();frames_checked+=count
            samples.append(dict(sample_id=sid,source_sha256=source['sha256'],pts_verified=True,redecoded_frames=sorted(selected)))
        except Exception as exc:failures.append(sid+':'+type(exc).__name__)
    arms={};fingerprints=defaultdict(Counter)
    for arm in selected_arms:
        counts=Counter();times=[];sizes=[];usage=Counter();attempt_counts=Counter();attempt_seconds=0.
        for row in rows:
            for attempt in (root/'samples'/row['sample_id']/arm).glob('*/attempt_*/result.json'):
                value=read_json(attempt);attempt_counts[value.get('execution','unknown')]+=1
                attempt_seconds+=value.get('seconds',0)
            for p in (root/'samples'/row['sample_id']/arm).glob('*/latest.json'):
                saved=read_json(p);r=saved['result'];counts[r['execution']]+=1
                if r['execution']!='succeeded':continue
                for f in saved['artifacts']:
                    artifact=p.parent/f['path']
                    if not artifact.is_file() or sha256(artifact)!=f['sha256']:
                        failures.append(str(p.relative_to(root))+':artifact_mismatch')
                raw_path=next((p.parent/f['path'] for f in saved['artifacts'] if f['path'].endswith('/response.json')),None)
                q_path=next((p.parent/f['path'] for f in saved['artifacts'] if f['path'].endswith('/request.json')),None)
                if not raw_path or not q_path or not raw_path.is_file() or not q_path.is_file():failures.append(str(p.relative_to(root))+':missing_raw');continue
                raw=read_json(raw_path);q=read_json(q_path)
                if raw.get('model')!=cfg['settings']['model']['model']:failures.append(str(p.relative_to(root))+':served_model_mismatch')
                fingerprints[arm][raw.get('system_fingerprint') or 'not_reported']+=1
                counts['reused']+=bool(r.get('reused'));times.append(r.get('seconds',0));sizes.append(q.get('request_bytes',0))
                for k,v in (raw.get('usage') or {}).items():
                    if isinstance(v,int):usage[k]+=v
                if q.get('human_labels_in_request') is not False:failures.append(str(p.relative_to(root))+':label_isolation_not_recorded')
                if len(q['evidence'])>16 or {e['frame'] for e in q.get('crops',[])}- {e['frame'] for e in q['evidence']}:failures.append(str(p.relative_to(root))+':frame_contract_mismatch')
        arms[arm]=dict(counts=dict(counts),call_seconds_total=sum(times),all_attempt_seconds_total=attempt_seconds,
            attempt_counts=dict(attempt_counts),maximum_request_bytes=max(sizes,default=0),tokens_including_reused=dict(usage),runtime_fingerprints=dict(fingerprints[arm]))
    different=set(k for c in fingerprints.values() for k in c)
    result=dict(passed=False,cohort=cohort,selected_arms=selected_arms,audited_at=datetime.now(timezone.utc).isoformat(),
        failures=failures,redecoded_frames=frames_checked,samples=samples,arms=arms,
        warning='同名服务池有多个运行指纹；这是同接口配置的对照，未确认各实例权重及数值实现完全一致。' if len(different)>1 else None,
        model_weights_revision_attested=False,semantic_accuracy_verified=False)
    # 从冻结的实际帧数重新计算应有检查数，不采信主流程写出的完成总数。
    from video2data.tasks.processing.filter.temporal_evidence import windows
    expected=sum(2+len(windows(r['pts'],max_frames=16)) for r in rows)
    # 不能只看数量相同；每条视频的概览和连续窗口必须一一对应。
    for row in rows:
        expected_names={'same_frames_presence','same_frames_motion'}|{f'continuous_{i:03d}' for i,_ in enumerate(windows(row['pts'],max_frames=16))}
        for arm in arms:
            actual={p.parent.name for p in (root/'samples'/row['sample_id']/arm).glob('*/latest.json')}
            if actual!=expected_names:failures.append(row['sample_id']+':'+arm+':task_set_incomplete_or_changed')
    result['expected_calls_per_arm']=expected
    result['passed']=bool(rows) and not failures and len(samples)==len(rows) and all(v['counts'].get('succeeded',0)==expected and not v['counts'].get('failed',0) for v in arms.values())
    filename='independent_audit.json' if cohort=='development' else f'independent_audit_{cohort}.json'
    atomic_json(root/filename,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--cohort',choices=['development','holdout','full'],default='development')
    p.add_argument('--arms',default='A,B,C,D');a=p.parse_args()
    arms=a.arms.split(',')
    if not arms or any(x not in {'A','B','C','D'} for x in arms):p.error('invalid arms')
    r=audit(a.root,a.cohort,arms)
    print(json.dumps({k:r[k] for k in ['passed','redecoded_frames','expected_calls_per_arm','failures','warning']},ensure_ascii=False))

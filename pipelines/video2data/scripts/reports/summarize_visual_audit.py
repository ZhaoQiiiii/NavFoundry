"""只读汇总已冻结的生成画面检查，不调用模型、不修改任何判断。

用法：python pipelines/video2data/scripts/reports/summarize_visual_audit.py --plan /.../plan.json --output /.../audit_summary.json
统计按样本去重；同一个问题在总览和局部重复出现，不计成两条坏视频。
模型说有疑点、任务不符、人工确认、训练准入是四回事，分别统计。
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))

from video2data.common.storage.local import read_json,atomic_json,sha256
import json


def summarize(plan_path):
    base=Path(read_json(plan_path)['root']);jobs=read_json(base/'jobs.json')['jobs']
    samples=[];groups=[];phases=defaultdict(list);tokens=Counter();errors=[];missing=[];requests={}
    for j in jobs:
        root=Path(j['root']);run=root/'runs'/j['run_id'];publication=run/'publication.json'
        # 恢复时成功文件会被复制到新的尝试目录；按请求 ID 去重，避免把复制计成调用。
        for path in (run/'artifacts').glob('*/caption/*/*/service_receipts.json'):
            for receipt in read_json(path):
                requests[receipt['client_request_id']]=receipt
        if not publication.exists():missing.append(j['name']);continue
        receipt=read_json(publication);folder=root/'published'/receipt['dataset_version']
        manifest=read_json(folder/'dataset_manifest.json');rows=[json.loads(l) for l in (folder/'samples.jsonl').read_text().splitlines() if l.strip()]
        groups.append(dict(name=j['name'],display_name=j.get('display_name'),samples=len(rows),run_id=j['run_id'],dataset_version=receipt['dataset_version'],manifest_sha256=sha256(folder/'dataset_manifest.json')))
        for row in rows:
            annotations=(row.get('caption') or row.get('qwen') or {}).get('results',[]);gates=row.get('semantic_gate',{}).get('results',[])
            issue_ids=set();unknown_ids=set();passed=True;calls=0;observed=set();latency=0
            for a in annotations:
                audit=a.get('visual_audit') or {};passed &= a.get('execution')=='succeeded' and audit.get('execution')=='succeeded'
                issue_ids.update(c['id'] for c in audit.get('issues',[]));unknown_ids.update(c['id'] for c in audit.get('unknown_checks',[]))
                unit=a.get('analysis_window_id') or a.get('segment_id')
                directory=folder/(row.get('caption') or row.get('qwen'))['artifact_dir']/unit
                responses=read_json(directory/'responses.json') if (directory/'responses.json').exists() else []
                calls+=len(responses);latency+=a.get('seconds',0)
                for c in responses:
                    phases[c.get('phase','unknown')].append(c['seconds'])
                    for k,v in (c.get('response',{}).get('usage') or {}).items():
                        if k in {'prompt_tokens','completion_tokens','total_tokens'} and isinstance(v,int):tokens[k]+=v
                for p in audit.get('passes',[]):observed.update(e['source_frame_index'] for e in p['evidence'])
                if a.get('execution')!='succeeded':errors.append(dict(sample_id=row['sample_id'],reason=a.get('reason'),window=unit))
            decisions={g.get('effective_decision','uncertain') for g in gates}
            decision='inconsistent' if 'inconsistent' in decisions else 'consistent' if decisions=={'consistent'} else 'uncertain'
            raw_decisions={a.get('comparison',{}).get('decision','uncertain') for a in annotations}
            raw_decision='inconsistent' if 'inconsistent' in raw_decisions else 'consistent' if raw_decisions=={'consistent'} else 'uncertain'
            samples.append(dict(dataset=j['name'],sample_id=row['sample_id'],execution='succeeded' if passed and annotations else 'failed',
                task_decision=raw_decision,screening_decision=decision,visual_issues=sorted(issue_ids),visual_unknown=sorted(unknown_ids),calls=calls,
                annotation_seconds=latency,observed_unique_frames=len(observed),source_frames=len(row.get('quality',{}).get('pts',[])),
                source_sha256=row['source']['sha256'],human_review_status='recorded' if any(read_json(p).get('sample_id')==row['sample_id'] and read_json(p).get('reviewer_type')=='human' for p in (root/'reviews'/j['run_id']).glob('*.json')) else 'pending',training_eligible=False))
    issues=Counter(k for s in samples for k in s['visual_issues']);unknown=Counter(k for s in samples for k in s['visual_unknown'])
    return dict(expected=sum(j['input_count'] for j in jobs),published=len(samples),completed_visual_checks=sum(s['execution']=='succeeded' for s in samples),
        missing_groups=missing,groups=groups,task_decisions=dict(Counter(s['task_decision'] for s in samples)),
        screening_decisions=dict(Counter(s['screening_decision'] for s in samples)),
        samples_with_visual_suspicions=sum(bool(s['visual_issues']) for s in samples),samples_with_uncertainty=sum(bool(s['visual_unknown']) for s in samples),
        visual_suspicions_by_type=dict(issues),visual_uncertainty_by_type=dict(unknown),model_requests=sum(s['calls'] for s in samples),
        recorded_unique_requests=len(requests),recorded_http_attempts=sum(len(r.get('attempts',[])) for r in requests.values()),
        recorded_request_statuses=dict(Counter(r.get('status','unknown') for r in requests.values())),
        model_phase_timing={k:dict(calls=len(v),sum_seconds=sum(v),median_seconds=statistics.median(v),max_seconds=max(v)) for k,v in phases.items()},
        reported_api_usage=dict(tokens),errors=errors,samples=samples,scope='model_screening_not_physical_ground_truth_or_human_acceptance')


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    result=summarize(args.plan);atomic_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'groups','samples'}},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

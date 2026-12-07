"""Read runtime evidence to describe a case and its measured wall-clock costs."""
from datetime import datetime
from pathlib import Path
from video2data.common.storage.local import read_json
from video2data.common.utils.timing import report as timing_report

def benchmark_report(root, run_id, folder, manifest, rows):
    run=Path(root)/'runs'/run_id
    events=[read_json(p) for state in ('sent','pending') for p in (run/'outbox'/state).glob('*.json')]
    def duration(rid):
        starts=[datetime.fromisoformat(e['eventTime'].replace('Z','+00:00')) for e in events if e['run']['runId']==rid and e['eventType']=='START']
        ends=[datetime.fromisoformat(e['eventTime'].replace('Z','+00:00')) for e in events if e['run']['runId']==rid and e['eventType'] in {'COMPLETE','FAIL','ABORT'}]
        return round((max(ends)-min(starts)).total_seconds(),3) if starts and ends else None
    history=read_json(run/'stage_history.json')
    stages=[dict(stage=s['stage'],execution=s['execution'],wall_seconds=duration(s.get('run_id')),
        scope='includes_startup_io_and_operator_work' if s['stage'] in {'vipe','qwen'} else 'stage_wall_clock') for s in history]
    detailed = timing_report(run/'timing/spans.jsonl')
    measured = detailed.get('records', [])
    for stage in stages:
        spans = [s for s in measured if s['kind']=='stage' and (s['labels'].get('name') or s['labels'].get('name_key'))==stage['stage']]
        if spans:
            stage['event_wall_seconds'] = stage['wall_seconds']
            stage['wall_seconds'] = sum(s['seconds'] for s in spans)
            stage['scope'] = 'measured_monotonic_stage_including_framework_io'
    model_names = sorted({r['model']['model'] for row in rows for r in row.get('qwen',{}).get('results',[])})
    calls=[]
    for row in rows:
        for window in row.get('qwen',{}).get('results',[]):
            wid=window.get('analysis_window_id') or window.get('segment_id')
            path=Path(folder)/row['qwen']['artifact_dir']/wid/'responses.json'
            if not path.exists():continue
            for call in read_json(path):
                calls.append(dict(sample_id=row['sample_id'],window_id=wid,phase=call.get('phase'),
                    seconds=call['seconds'],model=call['response'].get('model'),usage=call['response'].get('usage'),
                    receipt=call.get('service_receipt'),finish_reason=call.get('finish_reason')))
    service = run/'runtime/qwen/service.json'
    startup = read_json(service).get('startup_seconds') if service.exists() else None
    samples=[]
    for row in rows:
        qc=row.get('quality',{});pts=qc.get('pts',[])
        fps=qc.get('stream',{}).get('fps')
        samples.append(dict(sample_id=row['sample_id'],source_frames=len(pts),
            source_duration_seconds=round(pts[-1]-pts[0]+1/fps,6) if pts and fps else None,
            clips=len(row.get('segments',{}).get('segments',[])),
            scene_candidates=len(row.get('analysis',{}).get('scene_candidates',[])),
            timestamp_boundaries=len(qc.get('hard_boundaries',[])),
            trajectory_backend='source_pose' if row['source']['kind']=='spatialvid' else row.get('vipe',{}).get('backend','vipe'),
            trajectory_poses=len(row.get('source_pose',{}).get('rows',[]))+sum(len(s.get('rows',[])) for s in row.get('vipe',{}).get('shots',[])),
            semantic_decisions=[s.get('screening',{}).get('effective_decision','uncertain') for s in row.get('qwen',{}).get('results',[])],
            human_review_status=row.get('human_review_status','pending')))
    return dict(run_id=run_id,dataset_version=manifest['dataset_version'],sample_count=len(rows),
        total_wall_seconds=detailed.get('total_wall_seconds',duration(run_id)),stages=stages,samples=samples,
        detailed_timing=detailed, annotation_models=model_names, model_requests=calls, local_startup_seconds=startup,
        timing_source=('monotonic persisted nested spans; includes startup, I/O and instrumentation overhead'
                       if detailed.get('available') else 'OpenLineage persisted START/terminal eventTime; no substep measurements'),
        benchmark_scope='this_case_only_not_a_hundreds_of_episodes_throughput_claim')

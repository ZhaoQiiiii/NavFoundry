"""Independently validate available dense-review results without inference."""
import argparse
from collections import Counter
from pathlib import Path
import json

from common.storage.local import atomic_json, read_json, sha256
from drone_pipeline.tasks.annotation.vlm_caption import dense_review as policy
from drone_pipeline.tasks.annotation.vlm_caption import dense_review_normalize
from drone_pipeline.tasks.annotation.vlm_caption.dense_review_windows import merge
from drone_pipeline.workflows.web_video_to_dataset.dense_review import artifact_set, sources


def verify(root):
    frozen=read_json(root/'FROZEN.json')
    if sha256(root/'input.jsonl')!=frozen['input_sha256']:
        raise ValueError('dense_frozen_input_changed')
    source=sources(root/'input.jsonl')
    counts=Counter(); errors=[]; seen={}
    for p in sorted(root.glob('jobs/*/*/result.json')):
        r=read_json(p)
        if r['execution']!='succeeded':continue
        try:
            job=read_json(p.parent/'input.json'); row=source[job['sample_id']]
            if r['job_sha256']!=sha256(p.parent/'input.json') or job['source_sha256']!=row['source_sha256']:
                raise ValueError('dense_job_changed')
            attempt=p.parent/r['attempt']
            if r['artifacts']!=artifact_set(attempt):raise ValueError('dense_artifact_changed')
            req=read_json(attempt/'request.json')
            if (req['source_sha256'],req['prompt_sha256'])!=(row['source_sha256'],row['prompt_sha256']):
                raise ValueError('dense_source_changed')
            if req['human_labels_in_request'] or req['peer_answers_in_request']:
                raise ValueError('dense_blinding_failed')
            ids=[f['source_frame'] for f in req['evidence'] if f['view']=='full']
            if ids!=list(range(row['source_frame_count'])) or r['dense_frame_count']!=len(ids):
                raise ValueError('dense_frame_coverage_failed')
            for f in req['evidence']:
                key=f['path']
                if key not in seen:seen[key]=sha256(Path(key))
                if seen[key]!=f['sha256']:raise ValueError('dense_image_changed')
            questions=list(job['questions']); requirements=[x['id'] for x in req['user']['requirements']]
            if (attempt/'windows.json').exists():
                windows=read_json(attempt/'windows.json');reports=[];coverage=set()
                for w in windows:
                    saved=Path(w['result'])
                    if sha256(saved)!=w['sha256']:raise ValueError('dense_window_changed')
                    record=read_json(saved); call=saved.parent/record['attempt']
                    if artifact_set(call)!=record['artifacts']:raise ValueError('dense_window_artifact_changed')
                    response=read_json(call/'response.json')
                    if response['model']!=job['model']:raise ValueError('dense_model_mismatch')
                    used=read_json(call/'request.json')['evidence']
                    frames=sorted({f['source_frame'] for f in used})
                    if frames!=w['frame_ids']:raise ValueError('dense_window_frame_mismatch')
                    if w['window']!='overview':
                        full=[f['source_frame'] for f in used if f['view']=='full']
                        if full!=list(range(full[0],full[-1]+1)):raise ValueError('dense_window_has_gaps')
                        coverage.update(full)
                    parser=dense_review_normalize.parse if record.get('normalization') else policy.parse
                    parsed=parser(response['choices'][0]['message']['content'],frames,questions,requirements)
                    if parsed['judgment']!=record['judgment']:raise ValueError('dense_window_parse_mismatch')
                    reports.append((w['window'],parsed['judgment']))
                if coverage!=set(ids):raise ValueError('dense_window_coverage_failed')
                raw=merge(reports,questions)
            else:
                receipt=read_json(attempt/'receipt.json')
                if not receipt['identity']['verified'] or receipt['identity']['actual']!=job['model']:
                    raise ValueError('dense_model_mismatch')
                raw=read_json(attempt/'answer.json')
            parser=policy.parse
            if r.get('normalization'):
                if (r['normalization']!='conservative_structural_v1' or
                    (attempt/'windows.json').exists()):
                    raise ValueError('unknown_dense_result_normalization')
                previous=p.parent/'previous_failures'/'result_before_native_normalization.json'
                archived=read_json(previous)
                if (r.get('previous_failure_sha256')!=sha256(previous) or
                    archived['execution']!='failed' or archived['artifacts']!=r['artifacts'] or
                    archived['attempt']!=r['attempt']):
                    raise ValueError('dense_native_replay_provenance_changed')
                parser=dense_review_normalize.parse
            expected=parser(raw,ids,questions,requirements)
            if any(r[k]!=expected[k] for k in ('decision','basis','judgment')):
                raise ValueError('dense_decision_mismatch')
            counts[r['basis']]+=1
        except (OSError,ValueError,KeyError,IndexError) as exc:
            errors.append(dict(version=p.parent.parent.name,sample=p.parent.name,error=str(exc)))
    index=read_json(root/'index.json')
    return dict(verified_results=sum(counts.values()),basis_counts=dict(counts),errors=errors,
                all_registered_complete=bool(index['total'] and not errors and index['total']==sum(counts.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path)
    args=p.parse_args();out=verify(args.root)
    atomic_json(args.root/'verification.json',out);print(json.dumps(out,ensure_ascii=False))
    raise SystemExit(bool(out['errors']))

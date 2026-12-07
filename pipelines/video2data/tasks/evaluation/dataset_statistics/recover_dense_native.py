"""Replay the final saved Terra/Luna answer for terminal format failures only."""
import argparse
import json
from pathlib import Path

from jsonschema import ValidationError

from video2data.common.storage.local import atomic_json, locked, read_json, sha256
from video2data.tasks.annotation.vlm_caption.dense_review_normalize import parse
from video2data.workflows.web_video_to_dataset.dense_review import artifact_set, sources


FORMAT_ERRORS={
    'review_checks_missing_or_duplicate','unclear_basis_mismatch','reject_without_ground',
    'review_evidence_missing','review_requirement_missing','problem_without_supported_basis',
    'ValidationError','empty_review_summary','review_reason_missing',
}


def recover(root):
    frozen=read_json(root/'FROZEN.json')
    if sha256(root/'input.jsonl')!=frozen['input_sha256']:
        raise ValueError('dense_frozen_input_changed')
    rows=sources(root/'input.jsonl')
    counts={};skipped=[]
    with locked(root/'recover_native.lock'):
        for path in sorted(root.glob('jobs/*/*/result.json')):
            old=read_json(path)
            if (old.get('execution')!='failed' or old.get('error') not in FORMAT_ERRORS or
                old.get('attempt')!='attempt_002'):
                continue
            folder=path.parent;job_path=folder/'input.json';job=read_json(job_path)
            if job['lane'] not in {'terra','luna'}:continue
            attempt=folder/old['attempt']
            try:
                row=rows[job['sample_id']]
                if old['job_sha256']!=sha256(job_path) or old['artifacts']!=artifact_set(attempt):
                    raise ValueError('dense_native_artifact_changed')
                receipt=read_json(attempt/'receipt.json')
                if (receipt['identity']['actual']!=job['model'] or not receipt['identity']['verified'] or
                    receipt['return_code']!=0 or receipt['tool_used']):
                    raise ValueError('dense_native_receipt_unverified')
                req=read_json(attempt/'request.json')
                if (req['source_sha256'],req['prompt_sha256'])!=(row['source_sha256'],row['prompt_sha256']):
                    raise ValueError('dense_native_source_changed')
                if req['human_labels_in_request'] or req['peer_answers_in_request']:
                    raise ValueError('dense_native_blinding_failed')
                ids=[f['source_frame'] for f in req['evidence'] if f['view']=='full']
                if ids!=list(range(row['source_frame_count'])):
                    raise ValueError('dense_native_coverage_failed')
                answer=read_json(attempt/'answer.json')
                # Do not write a new verdict from malformed evidence files.
                if any(sha256(Path(f['path']))!=f['sha256'] for f in req['evidence']):
                    raise ValueError('dense_native_evidence_changed')
                parsed=parse(answer,ids,list(job['questions']),[c['id'] for c in req['user']['requirements']])
                archived=folder/'previous_failures'/'result_before_native_normalization.json'
                if archived.exists():
                    if read_json(archived)!=old:raise ValueError('dense_native_archive_conflict')
                else:atomic_json(archived,old)
                if read_json(path)!=old:raise ValueError('dense_native_result_changed')
                new={k:v for k,v in old.items() if k!='error'}
                new.update(parsed,execution='succeeded',actual_model=job['model'],
                           normalization='conservative_structural_v1',
                           previous_failure_sha256=sha256(archived))
                atomic_json(path,new)
                counts[parsed['basis']]=counts.get(parsed['basis'],0)+1
            except (OSError,ValueError,KeyError,IndexError,ValidationError) as exc:
                skipped.append(dict(sample=job['sample_id'],version=job['version'],error=type(exc).__name__))
    return dict(recovered=sum(counts.values()),basis_counts=counts,skipped=skipped)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(recover(args.root),ensure_ascii=False))

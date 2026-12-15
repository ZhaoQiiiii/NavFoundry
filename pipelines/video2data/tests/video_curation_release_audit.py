"""Read released artifacts, not workflow success flags, and compare stored UI values to model files."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from video2data.common.storage.local import read_json,atomic_json,sha256
from video2data.video_curation.models import parse_annotation,validate_pose
from video2data.video_curation.workflow import load_publication,publish_revision


def audit(root,run_id):
    folder,manifest,rows=load_publication(root,run_id)
    pose_frames=qwen_records=0
    failures=[]
    decisions={}
    for row in rows:
        assert sha256(row['source']['path'])==row['source']['sha256']
        assert not row['training_eligible'] and row['human_review_status']=='pending'
        for shot in row.get('vipe',{}).get('shots',[]):
            base=folder/row['vipe']['artifact_dir']/shot['segment_id']
            seg=next(s for s in row['segments']['segments'] if s['segment_id']==shot['segment_id'])
            pose=np.load(base/'pose'/(Path(seg['media']).stem+'.npz'),allow_pickle=False)
            intr=np.load(base/'intrinsics'/(Path(seg['media']).stem+'.npz'),allow_pickle=False)
            if shot['execution']!='succeeded':
                try:validate_pose(pose['data'],intr['data'],pose['inds'],seg['end_frame_exclusive']-seg['start_frame'])
                except ValueError as error:
                    failures.append(dict(sample_id=row['sample_id'],segment_id=shot['segment_id'],reason=str(error),
                        nonpositive_focal_frames=int((intr['data'][:,:2]<=0).any(axis=1).sum())))
                    continue
                raise AssertionError('failed_trajectory_reason_not_reproducible')
            validate_pose(pose['data'],intr['data'],pose['inds'],seg['end_frame_exclusive']-seg['start_frame'])
            assert np.allclose([p['c2w'] for p in shot['rows']],pose['data'])
            assert np.allclose([p['intrinsics'] for p in shot['rows']],intr['data'])
            assert [p['source_frame_index'] for p in shot['rows']]==(pose['inds']+seg['start_frame']).tolist()
            pose_frames+=len(shot['rows'])
        for record in row.get('caption',{}).get('results',[]):
            base=folder/row['caption']['artifact_dir']/record['segment_id']
            ids=[e['source_frame_index'] for e in record['evidence']]
            assert parse_annotation(read_json(base/'observation_response.json')['raw'],ids)==record['observation']
            assert parse_annotation(read_json(base/'comparison_response.json')['raw'],ids,True)==record['comparison']
            qwen_records+=1
            decision=record['comparison']['decision'];decisions[decision]=decisions.get(decision,0)+1
    secret_pattern=re.compile(r'hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{20,}')
    findings=[]
    for path in folder.rglob('*'):
        if path.suffix in {'.json','.jsonl','.log','.py','.txt'} and path.is_file():
            if secret_pattern.search(path.read_text(errors='replace')):findings.append(str(path.relative_to(folder)))
    assert not findings,'credential_pattern_found'
    assert manifest['human_reviewed']==0
    # Re-request the same frozen export twice. The receipt and every listed file
    # must remain unchanged; this is not a request to rerun the models.
    before=sha256(folder/'dataset_manifest.json')
    export_a=publish_revision(root,run_id)
    export_b=publish_revision(root,run_id)
    assert export_a==export_b
    assert before==sha256(folder/'dataset_manifest.json')
    report=dict(run_id=run_id,dataset_version=manifest['dataset_version'],passed=True,
        matrix_and_intrinsics_values_matched_frames=pose_frames,qwen_raw_response_matches_page_records=qwen_records,
        model_decisions=decisions,isolated_trajectory_failures=failures,credential_pattern_findings=findings,
        repeated_export_receipt_identical=True,frozen_manifest_unchanged=True,
        human_review_count=0,training_eligible=False,scope='file_and_response_consistency_not_semantic_accuracy')
    atomic_json(Path(root)/'runs'/run_id/'reports/release-audit.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('run_id');a=p.parse_args()
    print(json.dumps(audit(a.root,a.run_id),ensure_ascii=False,indent=2))

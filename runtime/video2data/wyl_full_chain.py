"""One-shot dependency: validated full rendering -> source-time video export."""
import argparse
import json
from pathlib import Path
import time
import uuid

from video2data.common.storage.local import atomic_json, read_json
from video2data.wyl_timeline import export


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--source-run-id',required=True)
    parser.add_argument('--endpoint',default='http://127.0.0.1:15000')
    args=parser.parse_args()
    root=Path(args.root)
    source_id=str(uuid.UUID(args.source_run_id))
    work=root/'runs'/source_id
    deadline=time.monotonic()+6*3600
    print(json.dumps({'stage':'waiting_for_full_render_verification','source_run_id':source_id}),flush=True)
    while True:
        state=read_json(work/'state.json')
        if state['processing_status']=='failed' or state.get('verification_status')=='failed':
            raise ValueError('full_render_failed_export_not_started')
        report=work/'reports'/'verification.json'
        if report.is_file() and read_json(report).get('status')=='passed':
            manifest=read_json(root/'published'/source_id/'dataset_manifest.json')
            if manifest['frame_count']!=4752 or state['parameters']['stride']!=1:
                raise ValueError('full_render_count_or_stride_mismatch')
            break
        if time.monotonic()>deadline:
            raise TimeoutError('full_render_dependency_timeout')
        time.sleep(5)
    print(json.dumps({'stage':'exporting_original_ros_time','source_run_id':source_id}),flush=True)
    result=export(root,source_id,args.endpoint)
    receipt={'render_run_id':source_id,'timeline_run_id':result['run_id'],
             'status':result['status'],'duration_seconds':result['duration_seconds'],
             'unique_observation_frames':result['unique_observation_frames']}
    atomic_json(work/'reports'/'full_chain_result.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()

"""Isolated recovery/outbox acceptance. Never alters shared Marquez or real reviews."""
import json
import tempfile
from pathlib import Path
from video2data.common.storage.local import atomic_json,read_json,sha256
from video2data.common.lineage.client import Outbox,query_run
from .test_curation import config as fixture_config
from .workflow import Workflow,load_publication,verify,publish,review,publish_revision


def main():
    root=Path(tempfile.mkdtemp(prefix='video-curation-acceptance-',dir='/home/ubuntu/miles-video-curation-v1'))
    cfg=fixture_config.__wrapped__(root)
    worker=Workflow(cfg)
    worker.execute(stop_after='quality')
    cp=read_json(worker.run/'checkpoint/test_video/quality.json')
    file=worker.run/cp['result']['artifact_dir']/'pts.json'
    before=(sha256(file),file.stat().st_mtime_ns)
    first=Workflow(cfg,worker.id).execute()
    pending=list((worker.run/'outbox/pending').glob('*.json'))
    original_events={p.name:sha256(p) for p in pending}
    frozen=load_publication(worker.root,worker.id)[0]
    before_files={p.as_posix():sha256(p) for p in frozen.rglob('*') if p.is_file()}
    endpoint='http://127.0.0.1:15000'
    delivery=Outbox(worker.run/'outbox',endpoint).drain(attempts=1)
    history=read_json(worker.run/'stage_history.json')
    observed=[]
    for stage in history:
        if stage.get('run_id'):
            got=query_run(endpoint,stage['run_id'])
            inputs=[x['datasetVersionId']['name'] for x in got['inputDatasetVersions']]
            outputs=[x['datasetVersionId']['name'] for x in got['outputDatasetVersions']]
            observed.append(got['state']=='COMPLETED' and stage['input_dataset'] in inputs and stage['output_dataset'] in outputs)
    replay=Outbox(worker.run/'outbox',endpoint).drain(attempts=1)
    report=dict(test_root=str(root),run_id=worker.id,namespace=cfg['namespace'],synthetic_test_only=True,
        assertions=dict(interrupted_item_reused=(sha256(file),file.stat().st_mtime_ns)==before,
          published_while_lineage_offline=first['file_verification'] and first['pending_events']>0,
          pending_zero=delivery['pending']==0,
          same_event_bytes=all(sha256(worker.run/'outbox/sent'/k)==v for k,v in original_events.items()),
          frozen_files_unchanged=all(sha256(p)==v for p,v in before_files.items()),
          stage_relationships_read_back=all(observed) and len(observed)==sum(bool(s.get('run_id')) for s in history),
          replay_is_noop=replay['pending']==0,
          repeated_publication_same_receipt=publish(worker.root,worker.id)==publish(worker.root,worker.id)))
    report['passed']=all(report['assertions'].values())
    atomic_json('/home/ubuntu/miles-video-curation-v1/acceptance.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

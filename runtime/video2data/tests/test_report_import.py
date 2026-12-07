import json
import pytest
from video2data.tasks.acquisition.synthetic.model_video_ingest.report_import import prepare


def source(tmp_path, rows=None):
    report=tmp_path/'report';(report/'videos').mkdir(parents=True)
    (report/'videos/current.mp4').write_bytes(b'current')
    (report/'videos/old.mp4').write_bytes(b'old')
    row=dict(sample_id='forward_01',task_id='forward',video_path='/remote/current.mp4',
             instruction='向前飞',spec=dict(name_zh='前进',seed=42),
             visual_screening=dict(review=dict(assessment='consistent')))
    (report/'manifest.jsonl').write_text('\n'.join(json.dumps(r) for r in (rows or [row])))
    return report,row


def test_import_retains_history_without_treating_it_as_current_judgment(tmp_path):
    report,row=source(tmp_path)
    audit=prepare(report,tmp_path/'handoff',tmp_path/'run',tmp_path/'template.json','InternalH3_Test')
    assert audit['unlisted_videos']==['old.mp4']
    item=json.loads((tmp_path/'handoff/inputs/forward.json').read_text())['inputs'][0]
    assert item['instruction']=='向前飞' and item['motion_ground_truth'] is False
    assert 'visual_screening' not in item and 'qwen' not in item
    assert json.loads((tmp_path/'handoff/records/forward_01.json').read_text())==row
    with pytest.raises(FileExistsError):
        prepare(report,tmp_path/'handoff',tmp_path/'run',tmp_path/'template.json','Test')


def test_import_rejects_duplicate_ids_and_symlink_media(tmp_path):
    report,row=source(tmp_path)
    (report/'manifest.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row))
    with pytest.raises(ValueError,match='duplicate'):
        prepare(report,tmp_path/'duplicate',tmp_path/'run',tmp_path/'template.json','Test')
    (report/'manifest.jsonl').write_text(json.dumps(row))
    (report/'videos/current.mp4').unlink();(report/'videos/current.mp4').symlink_to(report/'videos/old.mp4')
    with pytest.raises(ValueError,match='unsafe'):
        prepare(report,tmp_path/'symlink',tmp_path/'run',tmp_path/'template.json','Test')


def test_batch_respects_handoff_namespace_and_keeps_old_display_fallback(tmp_path, monkeypatch):
    from video2data.common.storage.local import atomic_json, read_json
    from video2data.workflows.web_video_to_dataset import batch
    monkeypatch.setattr(batch,'initialize',lambda cfg:{'run_id':'isolated-test'})
    template=tmp_path/'template.json';atomic_json(template,dict(parameters={},qwen={}))
    inputs=tmp_path/'inputs.json';atomic_json(inputs,dict(inputs=[{'sample_id':'test'}]))
    plan=tmp_path/'plan.json';atomic_json(plan,dict(root=str(tmp_path/'process'),template=str(template),datasets=[
        dict(name='forward',display_name='前进',namespace='InternalH3_Test',inputs=str(inputs)),
        dict(name='spatialvid',inputs=str(inputs))]))
    jobs=batch.prepare(plan)
    assert read_json(jobs[0]['config'])['namespace']=='InternalH3_Test'
    assert jobs[0]['display_name']=='前进'
    assert jobs[1]['display_name'] is None  # collection continues using its existing Chinese labels.

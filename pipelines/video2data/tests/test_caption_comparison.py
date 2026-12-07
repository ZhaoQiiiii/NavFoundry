import json
import pytest
from video2data.common.storage.local import atomic_json, sha256
from video2data.tasks.annotation.vlm_caption import lingbot_caption as op
from video2data.workflows.web_video_to_dataset.caption_comparison import screening_summary, run_one


def test_prompt_uses_real_full_range_and_no_blanket_physics_approval():
    p=op.prompt()
    assert 'first 33 source frames' not in p and 'Eleven sampled frames' not in p
    assert 'actual SOURCE PTS' in p and 'anomaly-free' in p


def test_caption_timestamp_and_paragraph_validation():
    value='A white box stands on the floor. From 0.0s to 7.9s, the camera moves around it and reveals its side.'
    assert op.parse_caption(value,7.958)['caption']==value
    with pytest.raises(ValueError,match='outside'):op.parse_caption(value,1.5)
    with pytest.raises(ValueError,match='paragraph'):op.parse_caption(value+'\nSecond line.',8)
    with pytest.raises(ValueError,match='time_reference'):op.parse_caption('A white box stands on the floor and the camera moves around it.',8)


def test_disagreement_is_visible_without_rewriting_frozen_verdict():
    raw={'status':'clear_anomaly'}
    normal={'status':'no_visible_anomaly'}
    record={'status':'review','all_checks_complete':True,'lanes':{'deformation':{'primary_judgment':normal,'recheck_judgment':raw}}}
    s=screening_summary(record)
    assert s['raw_positive_lanes']==['deformation'] and s['disagreement_lanes']==['deformation']
    assert s['status']=='review' and record['status']=='review'
    assert screening_summary(None)['complete'] is False


def test_resume_reuses_only_matching_success_and_does_not_overwrite(tmp_path,monkeypatch):
    source=tmp_path/'source.mp4';source.write_bytes(b'source')
    row={'sample_id':'s','source':{'path':str(source),'sha256':sha256(source)}}
    cfg={'code_sha256':'version1','settings':{},'model':{}}
    dest=tmp_path/'samples/s';atomic_json(dest/'prepared.json',{'evidence':[]})
    calls=[]
    def fake(row,evidence,model,folder,settings):
        calls.append(1);folder.mkdir();atomic_json(folder/'response.json',{'text':'fixture'})
        return {'execution':'failed' if len(calls)==1 else 'succeeded','caption':'fixture'}
    monkeypatch.setattr(op,'annotate',fake)
    assert run_one(tmp_path,row,cfg)['execution']=='failed'
    assert run_one(tmp_path,row,cfg)['execution']=='failed' and len(calls)==1
    assert run_one(tmp_path,row,cfg,True)['execution']=='succeeded'
    assert run_one(tmp_path,row,cfg,True)['execution']=='succeeded' and len(calls)==2
    (dest/'attempt_002/response.json').write_text('changed')
    with pytest.raises(ValueError,match='artifact_changed'):run_one(tmp_path,row,cfg,True)

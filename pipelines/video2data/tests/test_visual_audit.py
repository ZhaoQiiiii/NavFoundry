"""生成异常检查的边界：证据不能越界，局部正常不能洗掉总览疑点。"""
import json
import pytest
from video2data.shared.tasks.annotation.vlm_caption.visual_audit import (
    CHECKS,parse,schema,dense_ranges,summarize,task_requirements)
from video2data.shared.tasks.annotation.task_annotate.semantic_gate import assess


def output():
    return dict(summary='画面中的门保持原位，镜头向前接近。',checks=[
        dict(id=k,status='no_visible_issue',reason='本次所见画面未发现该问题。',evidence_frames=[0,23]) for k in CHECKS])


def test_contract_preserves_viewpoint_and_stop_without_audio():
    rows=task_requirements(dict(instruction='靠近圆桌，平稳降落。',generation={'prompt':
        'integrated_multimodal_description: [Shot 1] First-person UAV view. The camera lands and stops on the table.\n\noverall_soundscape: music'}))
    assert [r['id'] for r in rows]==['R1','R2','G1','G2']
    assert 'First-person' in rows[2]['text'] and 'stops' in rows[3]['text']
    assert not any('music' in r['text'] for r in rows)


def test_schema_and_all_checks():
    import jsonschema
    obj=output();jsonschema.validate(obj,schema([0,23]));assert parse(json.dumps(obj),[0,23])==obj
    obj['checks'].pop()
    with pytest.raises(ValueError,match='incomplete'):parse(json.dumps(obj),[0,23])


@pytest.mark.parametrize('evidence',[[24],[True],[-1]])
def test_no_invented_evidence(evidence):
    obj=output();obj['checks'][0]['evidence_frames']=evidence
    with pytest.raises(ValueError,match='invalid_evidence'):parse(json.dumps(obj),[0,23])


def test_suspected_requires_before_and_after():
    obj=output();obj['checks'][0].update(status='suspected',evidence_frames=[0])
    with pytest.raises(ValueError,match='temporal'):parse(json.dumps(obj),[0,23])


def test_dense_sampling_keeps_end_and_shot_boundary():
    pts=[i/24 for i in range(192)]
    ranges=dense_ranges(pts,48,192,output())
    assert ranges[0]['indices'][-1]==191
    assert all(48<=i<192 for r in ranges for i in r['indices'])
    assert all(len(r['indices'])<=24 for r in ranges)
    short=dense_ranges(pts,48,60,output())
    assert short[0]['indices']==list(range(48,60)) and short[0]['full_frame_coverage']


def test_dense_normal_does_not_erase_overview_issue():
    coarse=output();coarse['checks'][0]['status']='suspected'
    a=summarize([dict(phase='overview',result=coarse),dict(phase='ending',result=output())])
    assert a['status']=='needs_review' and len(a['issues'])==1
    assert a['physical_validity']=='not_verified' and not a['auto_accept']


def test_gate_enforces_generation_conditions_and_visual_warning():
    ref='降落';r=dict(execution='succeeded',evidence=[{'source_frame_index':0},{'source_frame_index':23}],
        observation={'caption':'画面中另一架无人机正在桌面上。'},
        comparison=dict(decision='consistent',evidence_frames=[0,23],checks=dict(observation_consistency='supported',
            requirements=[dict(id='R1',status='supported',reason='降落',evidence_frames=[0,23])])),
        reference_requirements=[{'id':'R1','text':'降落'},{'id':'G1','text':'第一视角'}],
        visual_audit=dict(execution='succeeded',issues=[{'id':'viewpoint'}]))
    result=assess(r,ref)
    assert result['effective_decision']=='uncertain' and not result['candidate_pass']
    assert {f['code'] for f in result['findings']} >= {'requirement_coverage_missing','visual_anomaly_suspected'}


def test_legacy_without_visual_audit_does_not_claim_new_checks():
    result=assess(dict(execution='failed'),None)
    assert result['effective_decision']=='uncertain' and not result['training_eligible']


def test_unknown_cannot_be_relabelled_as_clean():
    obj=output();obj['checks'][0].update(status='not_judgeable',evidence_frames=[])
    a=summarize([dict(phase='overview',result=obj)])
    assert a['status']=='needs_review' and a['unknown_checks'] and not a['issues']
    r=dict(execution='succeeded',observation={},evidence=[{'source_frame_index':0}],
        comparison=dict(decision='consistent',evidence_frames=[0],checks=dict(observation_consistency='supported',
            requirements=[dict(id='R1',status='supported',reason='可见',evidence_frames=[0])])),visual_audit=a)
    assert assess(r,'向前')['effective_decision']=='uncertain'


def test_dense_frame_trace_includes_actual_audit_response(monkeypatch,tmp_path):
    from video2data.core import publication as service
    from video2data.shared.storage.local import atomic_json
    source={'kind':'generated','path':'source.mp4','sha256':'abc'}
    row=dict(sample_id='sample',asset_id='asset',source=source,quality={'pts':[0,.1]},segments={'segments':[]},
        caption={'artifact_dir':'artifacts/sample/qwen/id','results':[dict(analysis_window_id='win',execution='succeeded',
            evidence=[{'source_frame_index':0,'pts':0}],visual_audit={'passes':[dict(phase='visual_ending',
                evidence=[{'source_frame_index':1,'pts':.1}],result={'checks':[dict(id='shape_stability',evidence_frames=[1])]})]})]})
    manifest=dict(dataset_version='v',schema_version='schema',code_sha256='code')
    monkeypatch.setattr(service,'load_publication',lambda *args:(tmp_path,manifest,[row]))
    atomic_json(tmp_path/'parameters.json',{});atomic_json(tmp_path/'stage_history.json',[])
    r=service.trace(tmp_path,'unused','sample',1)
    assert not r['semantic_evidence'] and len(r['visual_evidence'])==1
    assert r['visual_evidence'][0]['response_path'].endswith('/win/visual_ending_response.json')
    assert r['visual_evidence'][0]['evidence']['source_frame_index']==1

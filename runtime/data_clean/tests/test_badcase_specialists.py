import json
import pytest
from drone_pipeline.tasks.annotation.vlm_caption.badcase_specialists import parse,prompt,LANES
from drone_pipeline.workflows.web_video_to_dataset.badcase_specialists import summarize
from common.storage.local import atomic_json
from common.storage.local import sha256
from drone_pipeline.workflows.web_video_to_dataset.badcase_specialists import run_lane_sample

def result(lane='appearance',status='clear_anomaly'):
    return dict(lane=lane,status=status,subject='木架上的物体',before='空着',after='出现实体',reason='连续前后变化',normal_explanation='没有遮挡或入画证据',evidence_frames=[0,24],timeline=[{'frame':0,'observation':'空着'},{'frame':24,'observation':'出现物体'}])

def test_wrong_lane_and_out_of_range_evidence_rejected():
    with pytest.raises(ValueError,match='wrong_lane'):parse(json.dumps(result()),'deformation',[0,24])
    with pytest.raises(ValueError,match='evidence'):parse(json.dumps(result()),'appearance',[0,23])

def test_normal_answer_still_needs_temporal_evidence():
    r=result(status='no_visible_anomaly');r['evidence_frames']=[]
    with pytest.raises(ValueError,match='evidence'):parse(json.dumps(r),'appearance',[0,24])

def test_unordered_timeline_rejected():
    r=result();r['timeline'].reverse()
    with pytest.raises(ValueError,match='unordered'):parse(json.dumps(r),'appearance',[0,24])

def test_no_task_success_category_and_prompts_single_focus():
    assert len(LANES)==5 and 'task_success' not in LANES
    assert '背景' in prompt('scene_change') and '固定参照物' in prompt('static_drift')

def test_unrun_lanes_are_pending_not_normal(tmp_path):
    atomic_json(tmp_path/'input.json',dict(settings={'lanes':list(LANES)},model={'model':'fixture'},rows=[dict(sample_id='s',dataset='d',task='test',source={'path':'/x','sha256':'abc'},source_publication='v',caption='text')]))
    d=summarize(tmp_path);assert d['counts']=={'pending':1} and not d['finished'] and d['completed_calls']==0
    for lane in LANES:
        atomic_json(tmp_path/'samples'/'s'/lane/'result.json',dict(execution='succeeded',judgment=result(lane,'no_visible_anomaly')))
    d=summarize(tmp_path);assert d['finished'] and d['counts']=={'no_visible_anomaly':1}
    atomic_json(tmp_path/'samples'/'s'/'appearance'/'result.json',dict(execution='succeeded',judgment=result()))
    d=summarize(tmp_path);assert d['counts']=={'abnormal':1} and d['rows'][0]['abnormal_lanes']==['appearance']


def test_lane_resume_checks_artifacts_and_retries_only_failures(tmp_path, monkeypatch):
    """用隔离文件验证恢复合同；不把这个测试产生的意见当作模型结果。"""
    source=tmp_path/'source.mp4';source.write_bytes(b'fixture')
    row=dict(sample_id='test',source={'path':str(source),'sha256':sha256(source)})
    atomic_json(tmp_path/'samples/test/prepared.json',dict(evidence=[]))
    cfg=dict(code_sha256='fixed',settings={},model={})
    calls=[]
    def inspect(evidence,lane,folder,model,settings):
        calls.append(str(folder));folder.mkdir()
        v=dict(execution='failed' if len(calls)==1 else 'succeeded',judgment=result(lane))
        atomic_json(folder/'response.json',v);return v
    monkeypatch.setattr('drone_pipeline.workflows.web_video_to_dataset.badcase_specialists.op.inspect',inspect)
    assert run_lane_sample(tmp_path,row,'appearance',cfg)['execution']=='failed'
    assert run_lane_sample(tmp_path,row,'appearance',cfg)['execution']=='failed' and len(calls)==1
    assert run_lane_sample(tmp_path,row,'appearance',cfg,True)['execution']=='succeeded' and len(calls)==2
    assert run_lane_sample(tmp_path,row,'appearance',cfg,True)['execution']=='succeeded' and len(calls)==2
    (tmp_path/'samples/test/appearance/attempt_002/response.json').write_text('{}')
    with pytest.raises(ValueError,match='artifact_changed'):run_lane_sample(tmp_path,row,'appearance',cfg)
    assert len(calls)==2


def test_independent_recheck_never_turns_doubt_or_anomaly_into_normal():
    from drone_pipeline.tasks.annotation.vlm_caption.badcase_specialists import combine
    a=result(status='no_visible_anomaly');b=result(status='clear_anomaly');c=result(status='uncertain')
    assert combine(a,b)['status']=='clear_anomaly'
    assert combine(b,a)['status']=='clear_anomaly'
    assert combine(a,c)['status']=='uncertain'
    clean=result(status='no_visible_anomaly');clean.update(before='桌子和墙面位置稳定',after='桌子和墙面保持稳定',timeline=[{'frame':0,'observation':'桌面稳定'},{'frame':24,'observation':'桌面稳定'}])
    assert combine(clean,clean)['status']=='no_visible_anomaly'
    with pytest.raises(ValueError,match='mismatch'):combine(a,result(lane='deformation'))


def test_recheck_failure_not_counted_as_success(tmp_path, monkeypatch):
    from drone_pipeline.tasks.annotation.vlm_caption import badcase_specialists as op
    values=[{'execution':'succeeded','judgment':result(status='no_visible_anomaly'),'seconds':1},
            {'execution':'failed','error':'timeout','seconds':2}]
    monkeypatch.setattr(op,'inspect_once',lambda *args,**kwargs: values.pop(0))
    output=op.inspect([], 'appearance', tmp_path, {}, {'independent_recheck_lanes':['appearance']})
    assert output['execution']=='failed' and output['error']=='independent_recheck_failed'
    assert output['primary_judgment']['status']=='no_visible_anomaly'


def test_empty_to_appearance_cannot_be_normal_even_if_both_calls_miss():
    from drone_pipeline.tasks.annotation.vlm_caption.badcase_specialists import combine
    a=result(status='no_visible_anomaly');a.update(before='搁板表面为空',after='表面出现白色小物件')
    b=result(status='no_visible_anomaly');b.update(before='搁板表面为空',after='表面出现白色小物件')
    assert combine(a,b)['status']=='uncertain'

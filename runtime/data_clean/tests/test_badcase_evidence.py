"""新门槛既不能 OR 放大误报，也不能把模型分歧洗成正常。"""
import copy
import pytest
from drone_pipeline.tasks.annotation.vlm_caption.badcase_evidence import evidence_gate, combine_verified
from drone_pipeline.tasks.annotation.vlm_caption import badcase_specialists as op


def judgment(status='clear_anomaly'):
    return dict(lane='appearance',status=status,subject='测试对象',before='区域可见',after='区域可见',reason='前后证据',normal_explanation='排除正常解释',
                evidence_frames=[0,10],timeline=[{'frame':0,'observation':'前'},{'frame':10,'observation':'后'}],
                visibility_before='clear',visibility_after='clear',same_subject='yes',normal_explanation_status='ruled_out',
                physical_change_visible=status=='clear_anomaly',counterevidence='检查过边缘和遮挡',presence_before='present',presence_after='present',normal_mechanism='no_change',normal_cause_observed=True)


def test_supported_normal_explanation_downgrades_positive_not_overwrites_raw():
    j=judgment();j['normal_explanation_status']='supported';original=copy.deepcopy(j)
    r=evidence_gate(j)
    assert r['status']=='uncertain' and 'normal_explanation_not_ruled_out' in r['gate_flags']
    assert j==original and r['reported_status']=='clear_anomaly'


@pytest.mark.parametrize('visibility',['small_or_blurred','occluded','out_of_view','uncertain'])
def test_not_visible_is_not_proven_absence(visibility):
    j=judgment();j['visibility_before']=visibility
    assert evidence_gate(j)['status']=='uncertain'


def test_disagreement_not_or_and_not_false_normal():
    bad=judgment();normal=judgment('no_visible_anomaly')
    assert combine_verified(bad,normal)['status']=='uncertain'
    assert combine_verified(normal,bad)['status']=='uncertain'
    assert combine_verified(bad,bad)['status']=='clear_anomaly'
    assert combine_verified(normal,normal)['status']=='no_visible_anomaly'


def test_normal_status_with_visible_anomaly_is_reviewed():
    j=judgment('no_visible_anomaly');j['physical_change_visible']=True
    assert evidence_gate(j)['status']=='uncertain'


def test_approaching_camera_does_not_prove_object_preexisted():
    j=judgment('no_visible_anomaly');j.update(presence_before='absent',presence_after='present',normal_mechanism='perspective',normal_cause_observed=True,normal_explanation_status='supported')
    assert evidence_gate(j)['status']=='uncertain'
    j.update(normal_mechanism='frame_entry_exit')
    assert evidence_gate(j)['status']=='no_visible_anomaly'


def test_unobserved_normal_explanation_is_not_a_pass():
    j=judgment('no_visible_anomaly');j.update(normal_explanation_status='supported',normal_cause_observed=False)
    assert evidence_gate(j)['status']=='uncertain'


def test_malformed_evidence_fields_cannot_silently_pass():
    j=judgment();j['physical_change_visible']='false'
    with pytest.raises(ValueError,match='physical_flag'):evidence_gate(j)


def test_failed_dense_verification_stays_failed(tmp_path,monkeypatch):
    calls=[]
    def fake(evidence,lane,folder,model,settings,independent=False,focus=None):
        calls.append((evidence,focus))
        return dict(execution='failed' if independent else 'succeeded',judgment=judgment(),seconds=1)
    monkeypatch.setattr(op,'inspect_once',fake)
    result=op.inspect([{'frame':0}], 'appearance',tmp_path,{}, {'evidence_protocol':'visibility-evidence-v4'},[{'frame':10}])
    assert result['execution']=='failed' and result['verification_execution']=='failed'
    assert calls[1]==([{'frame':10}],'测试对象')


def test_normal_primary_does_not_spend_another_request(tmp_path,monkeypatch):
    calls=[]
    def fake(*args,**kwargs):
        calls.append(1);return dict(execution='succeeded',judgment=judgment('no_visible_anomaly'),seconds=1)
    monkeypatch.setattr(op,'inspect_once',fake)
    result=op.inspect([], 'appearance',tmp_path,{}, {'evidence_protocol':'visibility-evidence-v4'},[])
    assert result['execution']=='succeeded' and result['verification_execution']=='not_needed' and len(calls)==1


def test_json_enums_are_visible_in_actual_model_input(tmp_path,monkeypatch):
    """约束解码不一定把 schema 给模型；实际请求里必须明确枚举。"""
    import json
    captured=[]
    class Client:
        def __init__(self,cfg):self.receipts=[]
        def post(self,payload,context):
            captured.append(payload)
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(judgment(),ensure_ascii=False)}}]}
    monkeypatch.setattr(op,'SharedModelClient',Client)
    monkeypatch.setattr(op,'encoded_frame',lambda *a:'data:image/jpeg;base64,test')
    evidence=[{'frame':n,'pts':float(n),'path':'test.jpg','sha256':'test'} for n in (0,10)]
    result=op.inspect_once(evidence,'appearance',tmp_path/'request',{'model':'test','revision':'test'},
                           {'evidence_protocol':'visibility-evidence-v4','max_image_side':832,'max_tokens':2400})
    assert result['execution']=='succeeded'
    actual=captured[0]['messages'][1]['content'][0]['text']
    assert '"enum":["yes","no","uncertain"]' in actual
    assert captured[0]['response_format']['json_schema']['schema']['properties']['same_subject']['enum']==['yes','no','uncertain']

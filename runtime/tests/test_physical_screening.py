import json
import pytest
from drone_pipeline.tasks.annotation.vlm_caption.physical_screening import CHECKS,parse,decision

def result(status='no_visible_anomaly'):
    return {'summary':'检查画面','checks':[dict(id=k,status=status,object='木箱',reason='相对地面参照不变',alternative_explanation='正常相机运动',evidence_frames=[0,23]) for k in CHECKS]}

def test_task_and_clearance_are_not_physical_categories():
    assert set(CHECKS)=={'appearance','static_drift','deformation','penetration'}

def test_unknown_does_not_become_bad():
    assert decision([{'result':result('uncertain')}])['disposition']=='review'

def test_isolated_flag_cannot_exclude():
    assert decision([{'result':result('clear_anomaly')},{'result':result()}])['disposition']=='review'

def test_confirmed_issue_goes_to_exclusion_list_without_training_claim():
    d=decision([{'result':result('clear_anomaly')},{'result':result('clear_anomaly')}])
    assert d['disposition']=='exclude' and not d['training_eligible'] and not d['physical_truth_verified']

def test_valid_no_issue_retained_not_human_approved():
    d=decision([{'result':result()}]);assert d['disposition']=='retain' and d['human_review']=='unreviewed'

def test_before_after_frames_must_exist():
    v=result('clear_anomaly');v['checks'][0]['evidence_frames']=[0,24]
    with pytest.raises(ValueError,match='evidence_invalid'):parse(json.dumps(v),[0,23])
    v['checks'][0]['evidence_frames']=[0]
    with pytest.raises(ValueError,match='temporal'):parse(json.dumps(v),[0,23])

def test_full_round_schema():
    assert parse(json.dumps(result()),[0,23])['checks']==result()['checks']
    v=result();v['checks'].pop()
    with pytest.raises(ValueError,match='incomplete'):parse(json.dumps(v),[0,23])

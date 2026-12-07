import copy
import json
import pytest
from .semantic_gate import assess, requirements, risk_matches
from .test_curation import config
from .workflow import Workflow, load_publication, trace
from .rescreen import rescreen
from video2data.common.storage.local import sha256, read_json


def record(caption="镜头向前移动", decision="consistent", reference="向前移动"):
    return dict(execution="succeeded", evidence=[{"source_frame_index": i} for i in [0,12,24]],
        observation=dict(short_caption=caption, completion=caption, visible_actions=[caption], anomalies=[]),
        comparison=dict(decision=decision, reason="画面证据", evidence_frames=[0,24], checks=dict(
            observation_consistency="supported", requirements=[dict(id=r["id"], status="supported", reason="可见", evidence_frames=[0,24]) for r in requirements(reference)])))


def test_blind_solid_passage_cannot_be_overruled():
    r=record("镜头穿过带有靴子浮雕的柱子，进入空旷大厅。",reference="从石柱右侧绕过")
    before=copy.deepcopy(r)
    v=assess(r,"从石柱右侧绕过")
    assert v["effective_decision"]=="uncertain" and not v["candidate_pass"]
    assert "cross_stage_motion_conflict" in {f["code"] for f in v["findings"]}
    assert r==before and r["comparison"]["decision"]=="consistent"


@pytest.mark.parametrize('text',["没有穿模，镜头从柱子右侧通过", "未发现穿过柱子的情况", "镜头穿过石拱门进入庭院", "镜头穿过两柱之间的空隙", "镜头通过柱子旁边", "The camera did not pass through the wall"])
def test_negation_and_openings_are_not_solid_passage(text):
    assert not [h for h in risk_matches(text) if h['code']=='solid_passage_claim']


def test_uncertain_penetration_stays_review():
    assert risk_matches('无法确认是否穿模')


def test_moving_object_is_not_camera_bypass():
    v=assess(record('仓库内木箱平移'), '向前移动')
    assert v['effective_decision']=='uncertain'
    assert 'object_motion_conflict' in {f['code'] for f in v['findings']}


def test_old_schema_fail_closed():
    r=record();del r['comparison']['checks']
    assert assess(r,'向前移动')['effective_decision']=='uncertain'


def test_non_conflicting_candidate_is_not_human_acceptance():
    v=assess(record(),'向前移动')
    assert v['effective_decision']=='consistent' and v['candidate_pass']
    assert not v['auto_accept'] and not v['training_eligible'] and v['human_review_status']=='pending'


@pytest.mark.parametrize('fault',['missing','duplicate','out_of_range','unsupported','conflict','empty_evidence'])
def test_requirement_and_evidence_guards(fault):
    r=record(reference='向前移动，保持朝向')
    rows=r['comparison']['checks']['requirements']
    if fault=='missing':rows.pop()
    if fault=='duplicate':rows.append(copy.deepcopy(rows[0]))
    if fault=='out_of_range':rows[0]['evidence_frames']=[999]
    if fault=='unsupported':rows[0]['status']='not_observable'
    if fault=='conflict':r['comparison']['checks']['observation_consistency']='conflict'
    if fault=='empty_evidence':rows[0]['evidence_frames']=[]
    assert assess(r,'向前移动，保持朝向')['effective_decision']=='uncertain'


def test_body_clearance_never_inferred_from_camera_pose():
    r=record(reference='整个机体通过障碍物')
    assert assess(r,'整个机体通过障碍物')['effective_decision']=='uncertain'


def test_empty_comparison_evidence_cannot_pass():
    r=record();r['comparison']['evidence_frames']=[]
    assert assess(r,'向前移动')['effective_decision']=='uncertain'


def test_requirement_invalid_id_fails_closed():
    r=record();r['comparison']['checks']['requirements'][0]['id']=[]
    assert assess(r,'向前移动')['effective_decision']=='uncertain'


def test_inconsistent_not_promoted_and_failed_not_accepted():
    r=record(decision='inconsistent');del r['comparison']['checks']
    assert assess(r,'向前移动')['effective_decision']=='inconsistent'
    r['execution']='failed'
    assert assess(r,'向前移动')['effective_decision']=='uncertain'


def test_conflicting_negative_is_not_automatic_rejection():
    r=record(decision='inconsistent')
    r['comparison']['checks']['observation_consistency']='conflict'
    assert assess(r,'向前移动')['effective_decision']=='uncertain'


def test_no_reference_stays_needs_review_after_cleaning_fixes():
    r=record(caption="镜头穿过带有靴子浮雕的柱子，进入空旷大厅。",decision="uncertain")
    r.pop("comparison")
    v=assess(r,"")
    assert v["status"]=="needs_review"
    assert v["candidate_pass"] is False
    assert v["training_eligible"] is False
    assert "solid_passage_claim" in {f["code"] for f in v["findings"]}


def test_rescreen_is_new_version_not_gpu_replay(config,monkeypatch):
    old=Workflow(config);old.execute()
    original,manifest,rows=load_publication(old.root,old.id)
    old_hash=sha256(original/'samples.jsonl')
    def forbidden(*a,**kw):raise AssertionError('Rescreen must not invoke models')
    from . import models
    monkeypatch.setattr(models,'annotate',forbidden);monkeypatch.setattr(models,'vipe_pose',forbidden)
    result=rescreen(config,old.id)
    assert result['run_id']!=old.id and result['dataset_version']!=manifest['dataset_version']
    assert sha256(original/'samples.jsonl')==old_hash
    assert result['model_invocations_this_run']==0 and not result['full_plan_complete']
    new,man,rows=load_publication(old.root,result['run_id'])
    assert man['human_reviewed']==0 and man['upstream']['run_id']==old.id
    t=trace(old.root,result['run_id'],'test_video',0)
    assert t['processing_origin']['run_id']==old.id
    assert [h['stage'] for h in t['stage_runs']]==['semantic_gate']
    history=read_json(old.root/'runs'/result['run_id']/'stage_history.json')
    assert [h['stage'] for h in history]==['semantic_gate','publish']
    repeated=rescreen(config,old.id,result['run_id'])
    assert repeated['dataset_version']==result['dataset_version']

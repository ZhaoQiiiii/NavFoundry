"""反馈只附着到对应原片，不能替换冻结的模型判断。"""
import json
from video2data.web.backend.collection import attach_reported_cases


def test_reported_issue_keeps_model_decision_and_does_not_label_human(tmp_path):
    path=tmp_path/'notes.json'
    path.write_text(json.dumps({'cases':[{'sample_id':'s','source_sha256':'abc','observation':'有疑点'}]}))
    value={'rows':[{'sample_id':'s','source_sha256':'abc','disposition':'retain','human_review':'unreviewed'}]}
    attach_reported_cases(value,path)
    assert value['rows'][0]['reported_issue']['observation']=='有疑点'
    assert value['rows'][0]['disposition']=='retain'
    assert value['rows'][0]['human_review']=='unreviewed'


def test_same_name_changed_video_does_not_inherit_observation(tmp_path):
    path=tmp_path/'notes.json'
    path.write_text(json.dumps({'cases':[{'sample_id':'s','source_sha256':'old'}]}))
    value={'rows':[{'sample_id':'s','source_sha256':'new'}]}
    attach_reported_cases(value,path)
    assert not value['reported_cases']
    assert 'reported_issue' not in value['rows'][0]

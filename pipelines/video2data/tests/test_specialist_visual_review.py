"""复看只能作为独立意见，既不能覆盖原判断，也不能冒充人工验收。"""
import json
from video2data.web.backend.visual_audit import load_visual_audit
from video2data.web.backend.specialists import payload


def fixtures(tmp_path):
    sources = [dict(sample_id=str(i), source_sha256=str(i), status='abnormal',
                    task='test', dataset='test', all_checks_complete=True, abnormal_lanes=['appearance'],
                    human_review='unreviewed', training_eligible=False) for i in range(4)]
    rows = [dict(sample_id=str(i), source_sha256=str(i), title='复看', label='复看',
                 verdict=v, human_confirmation=False) for i, v in enumerate(
                     ['confirmed_anomaly', 'not_supported', 'uncertain'])]
    doc = dict(schema_version=1, review_type='assistant_visual_review', human_confirmation=False, rows=rows)
    (tmp_path/'visual_audit.json').write_text(json.dumps(doc))
    return sources, doc


def test_only_positive_subset_and_uncertainty_have_separate_denominators(tmp_path):
    sources, _ = fixtures(tmp_path)
    summary, _ = load_visual_audit(tmp_path, sources)
    assert summary['count'] == 3 and summary['flagged_count'] == 4
    assert summary['confirmed_fraction'] == 1/3
    assert summary['precision_among_decided'] == 1/2
    assert summary['dataset_accuracy'] is None and summary['recall'] is None


def test_changed_source_duplicate_or_human_claim_is_not_displayed(tmp_path):
    sources, doc = fixtures(tmp_path)
    doc['rows'][0]['source_sha256'] = 'changed'
    doc['rows'].append(dict(doc['rows'][1]))
    doc['rows'][2]['human_confirmation'] = True
    (tmp_path/'visual_audit.json').write_text(json.dumps(doc))
    summary, rows = load_visual_audit(tmp_path, sources)
    assert not rows and summary['count'] == 0
    assert summary['confirmed_fraction'] is None


def test_payload_keeps_model_and_human_state(tmp_path):
    sources, _ = fixtures(tmp_path)
    (tmp_path/'index.json').write_text(json.dumps({'rows': sources}))
    target = tmp_path/'samples'/'0'; target.mkdir(parents=True)
    (target/'prepared.json').write_text('{}')
    result = payload(tmp_path, '0')
    assert result['selected']['status'] == 'abnormal'
    assert result['selected']['human_review'] == 'unreviewed'
    assert result['selected']['training_eligible'] is False
    assert result['selected']['visual_review']['verdict'] == 'confirmed_anomaly'
    assert 'visual_review' not in json.loads((tmp_path/'index.json').read_text())['rows'][0]


def test_existing_batch_without_audit_is_compatible(tmp_path):
    assert load_visual_audit(tmp_path, []) == (None, {})


def test_failed_recheck_not_hidden_by_retained_primary_judgment(tmp_path):
    sources, _ = fixtures(tmp_path)
    sources[0]['lanes']={'appearance':{'execution':'failed','judgment':{'status':'no_visible_anomaly'}}}
    (tmp_path/'index.json').write_text(json.dumps({'rows':sources}))
    assert payload(tmp_path)['failed_calls']==1

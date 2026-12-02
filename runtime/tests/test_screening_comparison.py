import copy
import pytest
from drone_pipeline.tasks.evaluation.dataset_statistics.screening_comparison import evaluate, identity


def index():
    def result(status,raw=(),complete=True):
        return dict(status=status,complete=complete,raw_positive_lanes=list(raw),gated_positive_lanes=list(raw))
    return dict(expected=3,updated_at=123,rows=[
        dict(sample_id='a',source_sha256='ha',old_screening=result('abnormal'),new_screening=result('review',['appearance'])),
        dict(sample_id='b',source_sha256='hb',old_screening=result('no_visible_anomaly'),new_screening=result('no_visible_anomaly')),
        dict(sample_id='c',source_sha256='hc',old_screening=result('abnormal'),new_screening=result('pending',complete=False))])


def test_pending_not_normal_and_raw_disagreement_kept():
    i=index();before=copy.deepcopy(i);r=evaluate(i)
    assert i==before and r['same_finished_samples']==2
    assert r['old_flagged_now_not_flagged']==['a'] and r['raw_positive_suppressed']==['a']
    assert r['same_answers_rule_counts']==dict(raw_any=1,evidence_any=1,actual_final=0)
    assert r['metrics']['new_screening']['precision'] is None


def test_human_labels_require_source_identity_and_review_is_abstention():
    label=lambda sid,h,kind='human':dict(sample_id=sid,source_sha256=h,physical_anomaly=True,reviewer_type=kind,reviewed_by='reviewer',reason='visible')
    r=evaluate(index(),{'rows':[label('a','ha'),label('b','hb','assistant'),label('c','wrong')]})
    assert r['human_labels']==1 and r['invalid_label_ids']==['b','c']
    m=r['metrics']['new_screening'];assert m['recall_confirmed']==0 and m['recall_including_review']==1
    assert m['decision_coverage']==0 and m['accuracy_on_decided'] is None


def test_duplicate_identity_rejected():
    with pytest.raises(ValueError,match='duplicate'):
        identity([dict(sample_id='a',source={'sha256':'x'})]*2)

"""指标回归：待确认、未完成及历史全分类不能被统计口径吞掉。"""
import copy

import pytest

from drone_pipeline.tasks.evaluation.dataset_statistics.prompt_screening_human import compare, metrics, prediction


def fixture():
    labels = [('problem', 'reject'), ('ok', 'retain_candidate'), ('ok', 'reject'),
              ('problem', 'retain_candidate'), ('problem', 'review'), ('ok', 'review'),
              ('problem', 'reject')]
    human = dict(total=7, statuses=dict(ok=3, problem=4), reviewer='human', exported_at='date',
                 reasons=[dict(id='instruction_not_followed', label='不跟随指令')], videos=[])
    sources, results = [], []
    for i, (h, m) in enumerate(labels):
        sid = str(i)
        human['videos'].append(dict(sample_id=sid, status=h, issue_types=['instruction_not_followed'] if h=='problem' else [],
                                    issue_labels=[], custom_reason='', video_path=sid+'.mp4'))
        sources.append(dict(sample_id=sid, source_video='/data/'+sid+'.mp4',
                            source_sha256='hash'+sid, prompt_sha256='prompt'+sid))
        results.append(dict(sample_id=sid, source_sha256='hash'+sid,
                            execution='incomplete' if i==6 else 'succeeded', status=m,
                            successful_calls=1 if i==6 else 2, expected_calls=2, failed_calls=0, findings=[]))
    run=dict(id='model', title='Model', lane='luna', native=True, sources=sources,
             index=dict(rows=results), development=['0', '1'])
    return human, [run]


def test_uncertain_is_not_correct_and_unfinished_not_negative():
    h, runs=fixture();before=copy.deepcopy((h,runs));result=compare(h, {}, runs)
    assert (h,runs)==before
    metric=result['versions'][0]['metrics']['all']
    assert metric['completed']==6 and metric['correct']==2
    assert metric['agreement']==pytest.approx(2/6)
    assert metric['recall']==pytest.approx(1/3)
    assert metric['recall_with_review']==pytest.approx(2/3)
    assert metric['decided_agreement']==.5
    assert metric['counts']==dict(tp=1,tn=1,fp=1,fn=1,up=1,un=1,unfinished=1)
    assert result['excluded_human_reasons']==[]
    assert len(result['common_native_ids'])==6
    assert prediction(runs[0]['index']['rows'][-1])=='unfinished'


def test_all_original_categories_and_empty_reason_are_retained():
    h,runs=fixture()
    for index, code in zip([0,3,4], ['instruction_not_followed','unrelated_drone','incorrect_initial_image']):
        h['videos'][index]['issue_types']=[code]
    h['videos'][-1]['issue_types']=[]
    result=compare(h,{},runs)
    assert [r['human']['issue_types'] for r in result['rows']]==[r['issue_types'] for r in h['videos']]
    assert result['versions'][0]['metrics']['all']['positive']==3
    assert result['identity']['human_video_hash_available'] is False


@pytest.mark.parametrize('kind',['duplicate','index_hash','cross_version_hash','filename','population','stats'])
def test_comparison_fails_closed_for_mismatched_sources(kind):
    h,runs=fixture();stats={}
    if kind=='duplicate':h['videos'].append(h['videos'][0])
    elif kind=='index_hash':runs[0]['index']['rows'][0]['source_sha256']='wrong'
    elif kind=='cross_version_hash':
        other=copy.deepcopy(runs[0]);other['id']='other';other['sources'][0]['prompt_sha256']='changed';runs.append(other)
    elif kind=='filename':h['videos'][0]['video_path']='other.mp4'
    elif kind=='population':runs[0]['sources'].pop()
    else:stats={'total':10}
    with pytest.raises(ValueError):compare(h,stats,runs)


def test_empty_completed_population_has_no_fabricated_accuracy():
    h,runs=fixture();result=compare(h,{},runs)
    empty=metrics(result['rows'],'model',set())
    assert empty['agreement'] is None and empty['recall'] is None


def test_cross_model_comparison_uses_same_samples_and_keeps_blocked_lane_unknown():
    h,runs=fixture()
    remote=copy.deepcopy(runs[0]);remote.update(id='remote',native=False)
    remote['index']['rows'][0]['execution']='incomplete'
    blocked=copy.deepcopy(runs[0]);blocked.update(id='blocked',native=False,comparison_eligible=False)
    for row in blocked['index']['rows']:row['execution']='incomplete'
    result=compare(h,{},runs+[remote,blocked])
    assert len(result['common_native_ids'])==6
    assert len(result['common_all_ids'])==5
    assert result['common_model_ids']==['model','remote']
    assert [v['metrics']['common_all']['completed'] for v in result['versions']]==[5,5,0]
    assert result['versions'][2]['metrics']['common_all']['agreement'] is None


def test_finished_partial_lane_does_not_keep_old_running_note():
    from drone_pipeline.tasks.evaluation.dataset_statistics.prompt_screening_human import execution_note
    note=execution_note(dict(note='全量正在处理'),dict(status='partial'),dict(completed=358))
    assert note=='自动运行已结束，2条未完整通过'
    assert '尚未扩到全量' in execution_note({},dict(status='waiting_regression_review'),dict(completed=63))

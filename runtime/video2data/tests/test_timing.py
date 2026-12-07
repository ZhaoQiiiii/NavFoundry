import json
import pytest
from video2data.common.utils.timing import Recorder, span, report, timed


def test_nested_spans_and_failure_are_not_double_counted(tmp_path):
    path=tmp_path/'timing.jsonl'
    with Recorder(path,'test').activate():
        with span('root',kind='run'):
            with span('stage',kind='stage',name_key='quality'):
                with span('decode'):
                    pass
            with pytest.raises(ValueError):
                with span('model'):
                    raise ValueError('deliberately_not_logged')
    result=report(path)
    records=result['records']
    assert result['attempt_count']==1 and result['incomplete_spans']==0
    assert abs(sum(r['self_seconds'] for r in records)-result['total_wall_seconds']) < .01
    assert next(r for r in records if r['name']=='model')['status']=='failed'
    assert 'deliberately_not_logged' not in path.read_text()


def test_restarts_and_unfinished_work_visible(tmp_path):
    path=tmp_path/'timing.jsonl'
    for _ in range(2):
        with Recorder(path,'run').activate():
            with span('root',kind='run'):pass
    with path.open('a') as f:
        f.write(json.dumps({'id':'interrupted','event':'start'})+'\n')
    result=report(path)
    assert result['attempt_count']==2 and result['incomplete_spans']==1
    assert not report(tmp_path/'absent')['available']


def test_decorator_records_only_selected_id_not_source(tmp_path):
    @timed('item',kind='sample',argument='row')
    def item(row):return 2
    path=tmp_path/'timing.jsonl'
    with Recorder(path,'run').activate():
        assert item({'sample_id':'safe','password':'never-record'})==2
    assert 'never-record' not in path.read_text()
    assert report(path)['records'][0]['labels']=={'sample_id':'safe'}

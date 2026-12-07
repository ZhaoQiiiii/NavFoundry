from copy import deepcopy
from video2data.web.backend.presentation import aggregate, model_label, presentation


def fixture():
    model = {'model':'deepseek-v4.1-flash-1017-h20', 'mode':'shared'}
    row = {'sample_id':'a', 'source':{'kind':'spatialvid'},
           'vipe':{'execution':'not_applicable'},
           'qwen':{'execution':'succeeded','results':[{'model':model}]}}
    history = [dict(stage=k,execution='succeeded',run_id=k,input_dataset='source',output_dataset=k)
               for k in ('vipe','qwen')]
    benchmark = dict(stages=[dict(stage=k,wall_seconds=10) for k in ('vipe','qwen')],
                     detailed_timing={'records':[
                         dict(id='outer',kind='stage',labels={'name':'qwen'},seconds=10),
                         dict(id='sample',parent_id='outer',kind='sample',labels={'sample_id':'a'},seconds=3),
                         dict(id='inner',parent_id='sample',kind='substep',labels={},seconds=2)]})
    manifest = dict(namespace='test',run_id='test-run',dataset_version='v',training_eligible=False)
    return manifest,[row],history,benchmark,{'qwen':model},{}


def test_shared_name_and_source_pose_skip_are_not_model_success():
    result=presentation(*fixture())
    assert result['model_summary']=='DeepSeek1017 · 共享接口'
    skipped=result['stages'][0]
    assert skipped['execution']=='not_applicable'
    assert '未重新估计' in skipped['status_label'] and '仅适用性' in skipped['timing_note']
    assert skipped['recorded_execution']=='succeeded'
    assert result['stages'][1]['outputs']==['qwen']  # Historical identity unchanged.


def test_sample_time_not_substep_double_count_or_batch_average():
    result=presentation(*fixture())
    assert result['samples']['a']['qwen']['seconds']==3
    assert result['samples']['a']['qwen']['time_scope']=='本样本'
    assert result['samples']['a']['vipe']['time_scope']=='本批合计'
    assert result['stages'][1]['seconds']==10


def test_historical_qwen_remains_qwen_and_missing_stays_unexecuted():
    args=list(fixture());args[1]=deepcopy(args[1])
    args[1][0]['qwen']['results'][0]['model']={'model':'Qwen/Qwen3.5-9B','endpoint':'http://127.0.0.1:8000'}
    result=presentation(*args)
    assert 'Qwen/Qwen3.5-9B · H20 本地服务'==result['model_summary']
    assert 'DeepSeek' not in result['model_summary']
    assert aggregate([])=='not_executed'
    assert aggregate(['succeeded','blocked'])=='partial'
    assert aggregate(['not_applicable','not_applicable'])=='not_applicable'
    assert aggregate(['failed'])=='failed'
    assert '部署位置未记录' in model_label({'model':'Unknown'})


def test_names_are_stable_across_models_states_and_batch_order():
    args=list(fixture())
    first=presentation(*args)
    args[1]=deepcopy(args[1])
    args[1][0]['qwen']['results'][0]['model']={'model':'Qwen/Qwen3.5-9B'}
    args[1][0]['vipe']['execution']='failed'
    second=presentation(*args)
    assert [s['title'] for s in first['stages']]==[s['title'] for s in second['stages']]
    assert first['stages'][1]['title']=='标注 · 内容描述与指令比对'
    assert first['dataset_labels']['qwen']=='内容标注结果'
    assert first['stages'][0]['title']=='时空对齐 · 相机轨迹估计'
    assert first['stages'][0]['execution']=='not_applicable'
    assert second['stages'][0]['execution']=='failed'
    assert 'DeepSeek' in first['stages'][1]['method']
    assert 'Qwen' in second['stages'][1]['method']
    assert args[0]['dataset_version']=='v'


def test_spatialvid_sample_names_use_the_same_prefix_everywhere():
    from video2data.common.lineage.naming import sample_label
    row={'sample_id':'spatialvid_a5303d8f-4bfb-5360-bb29-bd9663a73a65', 'source':{'kind':'spatialvid'}}
    assert sample_label(row)=='SpatialVID · 视频 a5303d8f'
    assert row['sample_id'].endswith('a73a65')


def test_analysis_display_explains_ranges_without_renaming_lineage():
    args = list(fixture())
    args[1][0]['analysis'] = {'execution': 'succeeded'}
    args[2].append(dict(stage='analysis', execution='succeeded', run_id='original-run',
                        input_dataset='duplicates', output_dataset='analysis_original'))
    args[3]['stages'].append(dict(stage='analysis', wall_seconds=0.2))
    result = presentation(*args)
    stage = next(s for s in result['stages'] if s['key'] == 'analysis')
    assert '镜头检测与分析范围划分' in stage['title']
    assert '不导出切片' in stage['output']
    assert '事件切分还没做' in stage['output']
    assert stage['outputs'] == ['analysis_original']
    assert stage['run_id'] == 'original-run'
    assert stage['seconds'] == 0.2


def test_sekai_uses_actual_trajectory_and_window_settings():
    args=list(fixture());row=args[1][0]
    row['source']={'kind':'sekai_game_drone'}
    row['source_pose']={'execution':'not_applicable'}
    row['vipe']={'execution':'succeeded'}
    row['segments']={'execution':'succeeded'}
    args[4].update(trajectory={'backend':'pi3x'},parameters={'max_seconds':20.0})
    for key in ('source_pose','segments'):
        args[2].append(dict(stage=key,execution='succeeded',run_id=key,input_dataset='in',output_dataset='out'))
        args[3]['stages'].append(dict(stage=key,wall_seconds=1.0))
    result=presentation(*args);stages={r['key']:r for r in result['stages']}
    assert result['batch_title'].startswith('Sekai 游戏航拍')
    assert stages['vipe']['method']=='Pi3X'
    assert '未导入' in stages['source_pose']['work']
    assert '没有已导入轨迹' in stages['source_pose']['output']
    assert '上限 20 秒' in stages['segments']['work']
    assert '10' not in stages['segments']['work']

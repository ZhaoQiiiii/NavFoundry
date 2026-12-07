from video2data.common.storage.local import atomic_json, read_json
from video2data.workflows.web_video_to_dataset import full_replay as replay


def test_specialists_only_select_generated_sources(tmp_path):
    path=tmp_path/'config.json'
    atomic_json(path, {'inputs':[{'sample_id':'a','kind':'generated'}, {'sample_id':'b','kind':'internal_t2v'},
        {'sample_id':'c','kind':'sekai_game_drone'}, {'sample_id':'d','kind':'spatialvid'}, {'sample_id':'e','kind':'web_video'}]})
    assert replay.generated_ids([{'config':str(path)}])==['a','b']


def test_failed_group_does_not_stop_next_or_claim_complete(tmp_path, monkeypatch):
    cfg=tmp_path/'config.json';atomic_json(cfg, {'inputs':[{'sample_id':'a','kind':'web_video'}]})
    jobs=[{'name':name,'root':str(tmp_path/name),'run_id':'run','config':str(cfg)} for name in ['first','second']]
    atomic_json(tmp_path/'jobs.json', {'jobs':jobs})
    plan=tmp_path/'plan.json';atomic_json(plan, {'root':str(tmp_path),'specialist_root':str(tmp_path/'specialists')})
    seen=[]
    def run_group(job):
        seen.append(job['name'])
        if job['name']=='first':raise ValueError('isolated_failure')
        return True
    monkeypatch.setattr(replay,'run_group',run_group)
    monkeypatch.setattr(replay,'write_report',lambda *a:None)
    result=replay.run(plan)
    assert seen==['first','second'] and result['status']=='needs_attention'
    assert result['outcomes']['second']['passed']
    atomic_json(plan, {'root':str(tmp_path),'specialist_root':str(tmp_path/'changed')})
    import pytest
    with pytest.raises(ValueError, match='plan_changed'):replay.run(plan)

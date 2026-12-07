from video2data.web.backend.collection import selected_job

def test_old_frozen_link_keeps_old_dataset_root(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';version='review_'+'a'*32
    (old/'published'/version).mkdir(parents=True)
    jobs=[{'name':'internal','root':str(new)},{'name':'internal_legacy','root':str(old)}]
    assert selected_job(jobs,'internal')['root']==str(new)
    assert selected_job(jobs,'internal',version)['root']==str(old)
    assert selected_job(jobs,'internal','../../old')['root']==str(new)
    assert selected_job(jobs,'missing') is None

def test_history_is_version_only_and_not_in_current_batch(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';version='review_'+'b'*32
    (old/'published'/version).mkdir(parents=True)
    jobs=[{'name':'internal','root':str(new)}]
    history=[{'name':'internal_legacy','root':str(old)}]
    assert selected_job(jobs,'internal',history=history)['root']==str(new)
    assert selected_job(jobs,'internal',version,history)['root']==str(old)
    assert selected_job(jobs,'internal_legacy',history=history) is None
    assert len(jobs)==1

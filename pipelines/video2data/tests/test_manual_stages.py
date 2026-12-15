"""Manual boundaries use real media operators; model stubs are isolated test only."""
import copy
import json
from pathlib import Path

import pytest
from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.video_curation.test_curation import config
from video2data.workflows.web_video_to_dataset import manual
from video2data.workflows.web_video_to_dataset.workflow import Workflow
from video2data.tasks.registry import VIDEO_ORDER, REGISTRY


@pytest.fixture(autouse=True)
def offline_lineage(monkeypatch):
    monkeypatch.setattr('video2data.common.lineage.client.Outbox.drain',lambda *a,**k:{'pending':1,'sent':0})


def test_init_and_missing_dependency_do_not_run_operators(config,monkeypatch):
    monkeypatch.setattr(REGISTRY,'invoke',lambda *a,**k:pytest.fail('unexpected operator'))
    rid=manual.initialize(config)['run_id']
    assert manual.status(config['root'],rid)['next_stage']=='register'
    with pytest.raises(ValueError,match='missing_dependency_register'):
        manual.step(config,rid,'quality')
    assert not list((Path(config['root'])/'runs'/rid/'stages').glob('*.json'))


def test_only_named_stage_runs_and_can_restart_in_new_worker(config,monkeypatch):
    rid=manual.initialize(config)['run_id']; real=REGISTRY.invoke; calls=[]
    def observed(name,*a,**k):
        calls.append(name);return real(name,*a,**k)
    monkeypatch.setattr(REGISTRY,'invoke',observed)
    manual.step(config,rid,'register');calls.clear()
    manual.step(config,rid,'quality')
    assert calls==['quality']
    path=Path(config['root'])/'runs'/rid/'stages/quality.json'
    before=(path.stat().st_mtime_ns,sha256(path));calls.clear()
    reused=manual.step(config,rid,'quality')
    assert reused['reused'] and not calls
    assert before==(path.stat().st_mtime_ns,sha256(path))
    assert manual.result(config['root'],rid,'quality','test_video')['result'][0]['result']['frame_count']==23
    assert manual.status(config['root'],rid)['next_stage']=='duplicates'


def test_modified_upstream_refused_without_silent_reprocessing(config,monkeypatch):
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    run=Path(config['root'])/'runs'/rid
    data=read_json(run/'stages/register.json');data['value'][0]['asset_id']='tampered'
    atomic_json(run/'stages/register.json',data)
    monkeypatch.setattr(REGISTRY,'invoke',lambda *a,**k:pytest.fail('must not auto repair upstream'))
    with pytest.raises(ValueError,match='changed_manifest_register'):
        manual.step(config,rid,'quality')


def test_source_and_config_changes_require_new_run(config):
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    modified=copy.deepcopy(config);modified['parameters']['max_seconds']=2
    with pytest.raises(ValueError,match='changed_config_or_code'):
        manual.step(modified,rid,'quality')
    Path(config['inputs'][0]['path']).write_bytes(b'tampered')
    with pytest.raises(ValueError,match='source_changed'):
        manual.step(config,rid,'quality')


def test_failure_in_one_step_retry_does_not_repeat_previous(config,monkeypatch):
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    real=REGISTRY.invoke
    def failed(name,*a,**k):
        assert name=='quality';raise ValueError('isolated_failure')
    monkeypatch.setattr(REGISTRY,'invoke',failed)
    assert manual.step(config,rid,'quality')['execution']=='partial'
    monkeypatch.setattr(REGISTRY,'invoke',real)
    assert manual.step(config,rid,'quality')['execution']=='succeeded'


def test_partial_cpu_run_keeps_gpu_blocked(config):
    rid=manual.initialize(config)['run_id']
    for name in VIDEO_ORDER[:5]:manual.step(config,rid,name)
    value=manual.step(config,rid,'trajectory')
    assert value['execution']=='partial'
    assert manual.status(config['root'],rid)['next_stage']=='vipe'
    with pytest.raises(ValueError,match='missing_dependency_vipe'):
        manual.step(config,rid,'annotation')


def test_full_manual_sequence_publish_and_auto_compatibility(config,monkeypatch):
    # In this test only, avoid model/network use. Never deploy these stubs.
    config['inputs'][0]['kind']='video'
    config['gpu_enabled']=True
    endpoint='http://127.0.0.1:19090/v1/chat/completions'
    config['qwen']=dict(mode='shared',endpoint=endpoint,allowed_endpoints=[endpoint],model='test-only',
        revision='test-only',supports_vision=True,supports_json_schema=True,api_key_env='TEST_ONLY_KEY')
    real=REGISTRY.invoke;calls=[]
    def isolated(name,*a,**k):
        calls.append(name)
        if name=='vipe':return dict(execution='succeeded',shots=[],synthetic_test_only=True)
        if name=='caption':return dict(execution='succeeded',model_called=False,results=[],synthetic_test_only=True)
        return real(name,*a,**k)
    monkeypatch.setattr(REGISTRY,'invoke',isolated)
    rid=manual.initialize(config)['run_id']
    # Switch freely between manual steps and the automatic executor, same operators.
    for name in VIDEO_ORDER[:-1]:
        before=len(calls);manual.step(config,rid,name)
        assert calls[before:]==[name]
    calls.clear()
    import video2data.workflows.web_video_to_dataset.workflow as wf
    monkeypatch.setattr(wf,'verify',lambda *a,**k:dict(full_plan_complete=False,pending_events=1))
    publication=manual.step(config,rid,'publish')
    assert calls==['publish']
    assert publication['verification']['full_plan_complete'] is False
    assert manual.status(config['root'],rid)['published']
    folder=Path(publication['published_path']); before=sha256(folder/'samples.jsonl')
    calls.clear(); assert manual.step(config,rid,'publish')['reused']
    assert not calls and before==sha256(folder/'samples.jsonl')
    with pytest.raises(ValueError,match='immutable'):
        manual.step(config,rid,'quality')
    (folder/'samples.jsonl').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='file_integrity_failed'):
        manual.step(config,rid,'publish')


def test_status_and_result_are_read_only(config):
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    run=Path(config['root'])/'runs'/rid
    before={str(p):p.stat().st_mtime_ns for p in run.rglob('*') if p.is_file()}
    manual.status(config['root'],rid);manual.result(config['root'],rid,'register')
    assert before=={str(p):p.stat().st_mtime_ns for p in run.rglob('*') if p.is_file()}


def test_manual_and_automatic_share_checkpoints(config,monkeypatch):
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    real=REGISTRY.invoke;calls=[]
    def observed(name,*a,**k):
        calls.append(name);return real(name,*a,**k)
    monkeypatch.setattr(REGISTRY,'invoke',observed)
    Workflow(config,rid).execute('quality')
    assert calls==['quality']
    calls.clear();manual.step(config,rid,'duplicates')
    assert calls==['duplicates']


def test_corruption_with_downstream_requires_new_run(config,monkeypatch):
    rid=manual.initialize(config)['run_id']
    for name in ('register','quality','duplicates'):manual.step(config,rid,name)
    run=Path(config['root'])/'runs'/rid
    atomic_json(run/'stages/quality.json',{'tampered':True})
    monkeypatch.setattr(REGISTRY,'invoke',lambda *a,**k:pytest.fail('no implicit downstream invalidation'))
    with pytest.raises(ValueError,match='downstream_exists'):
        manual.step(config,rid,'quality')
    s=next(s for s in manual.status(config['root'],rid)['stages'] if s['stage']=='quality')
    assert not s['ready'] and s['reason']=='downstream_exists_requires_new_run'


def test_manual_http_before_publication(config):
    import threading
    import requests
    from http.server import ThreadingHTTPServer
    from video2data.web.backend.server import handler
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(config['root'],rid))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        base='http://127.0.0.1:'+str(server.server_port)
        assert requests.get(base+'/manual').status_code==200
        assert requests.get(base+'/api/stages').json()['next_stage']=='quality'
        assert requests.get(base+'/api/stage-result?stage=register').json()['result']
        assert requests.get(base+'/api/stage-result?stage=caption').status_code==404
        assert requests.post(base+'/api/stages').status_code==403
    finally:server.shutdown();server.server_close();thread.join()


def test_cli_requires_explicit_run_and_stage(config,tmp_path,capsys):
    from video2data.workflows.web_video_to_dataset.__main__ import main
    path=tmp_path/'config.json';atomic_json(path,config)
    with pytest.raises(SystemExit):main(['step','--config',str(path),'--stage','quality'])
    with pytest.raises(SystemExit):main(['step','--config',str(path),'--run-id','bad'])
    assert main(['init','--config',str(path)])==0
    capsys.readouterr()


def test_cli_diagnostics_do_not_break_json(capsys):
    import logging
    import sys
    from video2data.workflows.web_video_to_dataset.__main__ import diagnostics_to_stderr
    logger=logging.getLogger('manual_json_test');logger.propagate=False
    handler=logging.StreamHandler(sys.stdout);logger.addHandler(handler)
    try:
        with diagnostics_to_stderr():
            print('operator diagnostic')
            logger.warning('third party log')
        print(json.dumps({'ok':True}))
        captured=capsys.readouterr()
        assert json.loads(captured.out)=={'ok':True}
        assert 'operator diagnostic' in captured.err and 'third party log' in captured.err
    finally:logger.removeHandler(handler)

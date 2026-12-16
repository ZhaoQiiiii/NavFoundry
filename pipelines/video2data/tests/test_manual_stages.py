"""Manual boundaries use real media operators; model stubs are isolated test only."""
import copy
import json
from pathlib import Path

import pytest
from video2data.shared.storage.local import atomic_json, read_json, sha256
from video2data.tests.fixtures.video_config import config
from video2data.core import manual
from video2data.core.workflow import Workflow
from video2data.core.stages.registry import VIDEO_ORDER, REGISTRY


@pytest.fixture(autouse=True)
def offline_lineage(monkeypatch):
    monkeypatch.setattr('video2data.shared.lineage.client.Outbox.drain',lambda *a,**k:{'pending':1,'sent':0})


def test_manual_stage_rejects_removed_stage():
    with pytest.raises(ValueError, match='unknown_stage'):
        manual.stage_name('caption')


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
    quality_result = manual.result(config['root'],rid,'quality','test_video')['result'][0]['result']
    assert quality_result['frame_count']==23
    assert quality_result['decoded_frames']==23
    assert len(quality_result['pts'])==23
    assert 'hashes' not in quality_result
    assert 'phash_distance' not in quality_result['thresholds']
    assert manual.status(config['root'],rid)['next_stage']=='analysis'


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
    for name in ('register','quality','analysis'):manual.step(config,rid,name)
    value=manual.step(config,rid,'trajectory')
    assert value['execution']=='partial'
    assert manual.status(config['root'],rid)['next_stage']=='vipe'
    with pytest.raises(ValueError,match='unknown_stage'):
        manual.step(config,rid,'caption')


def test_full_manual_sequence_completes_core_stages(config,monkeypatch):
    # In this test only, avoid model/network use. Never deploy these stubs.
    config['inputs'][0]['kind']='video'
    config['gpu_enabled']=True
    real=REGISTRY.invoke;calls=[]
    def isolated(name,*a,**k):
        calls.append(name)
        if name=='vipe':return dict(execution='succeeded',shots=[],synthetic_test_only=True)
        return real(name,*a,**k)
    monkeypatch.setattr(REGISTRY,'invoke',isolated)
    rid=manual.initialize(config)['run_id']
    # Switch freely between manual steps and the automatic executor, same operators.
    for name in VIDEO_ORDER:
        before=len(calls);manual.step(config,rid,name)
        assert calls[before:]==[name]
    status=manual.status(config['root'],rid)
    assert status['next_stage'] is None
    assert all(stage['reusable'] for stage in status['stages'])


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
    calls.clear();manual.step(config,rid,'analysis')
    assert calls==['analysis']


def test_corruption_with_downstream_requires_new_run(config,monkeypatch):
    rid=manual.initialize(config)['run_id']
    for name in ('register','quality','analysis'):manual.step(config,rid,name)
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
    from video2data.core.web.backend.server import handler
    rid=manual.initialize(config)['run_id'];manual.step(config,rid,'register')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(config['root'],rid))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        base='http://127.0.0.1:'+str(server.server_port)
        assert requests.get(base+'/manual').status_code==200
        stages = requests.get(base+'/api/stages').json()
        assert stages['next_stage']=='quality'
        assert Path(stages['working_directory']) == Path(__file__).resolve().parents[2]
        assert (Path(stages['working_directory'])/'video2data'/'__init__.py').is_file()
        assert requests.get(base+'/api/stage-result?stage=register').json()['result']
        assert requests.get(base+'/api/stage-result?stage=caption').status_code==404
        assert requests.post(base+'/api/stages').status_code==403
    finally:server.shutdown();server.server_close();thread.join()


def test_cli_requires_explicit_run_and_stage(config,tmp_path,capsys):
    from video2data.core.__main__ import main
    path=tmp_path/'config.json';atomic_json(path,config)
    with pytest.raises(SystemExit):main(['step','--config',str(path),'--stage','quality'])
    with pytest.raises(SystemExit):main(['step','--config',str(path),'--run-id','bad'])
    assert main(['init','--config',str(path)])==0
    capsys.readouterr()


def test_cli_diagnostics_do_not_break_json(capsys):
    import logging
    import sys
    from video2data.core.__main__ import diagnostics_to_stderr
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


def test_run_viewer_get_does_not_write_or_invoke_models(config, monkeypatch):
    import threading
    import requests
    from http.server import ThreadingHTTPServer
    from video2data.core.web.backend.server import handler
    rid = manual.initialize(config)['run_id']
    manual.step(config, rid, 'register')
    manual.step(config, rid, 'quality')
    run = Path(config['root']) / 'runs' / rid
    before = {str(path): (path.stat().st_mtime_ns, sha256(path))
              for path in run.rglob('*') if path.is_file()}
    model_calls = []
    monkeypatch.setattr(REGISTRY, 'invoke',
                        lambda *args, **kwargs: model_calls.append(args))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(config['root'], rid))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = 'http://127.0.0.1:' + str(server.server_port)
        for path in ('/', '/manual', '/lineage', '/api/stages',
                     '/api/stage-result?stage=quality',
                     '/api/stage-preview?stage=quality',
                     '/api/lineage-view'):
            assert requests.get(base + path).status_code == 200, path
        for path in ('/results', '/overview', '/timing', '/intermediates',
                     '/api/catalog', '/api/trace?sample=test_video&frame=0'):
            assert requests.get(base + path).status_code == 404, path
        assert requests.post(base + '/api/review', json={}).status_code == 404
        assert requests.post(base + '/api/publish', json={}).status_code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert model_calls == []
    after = {str(path): (path.stat().st_mtime_ns, sha256(path))
             for path in run.rglob('*') if path.is_file()}
    assert after == before


def test_lineage_view_uses_current_run_receipts(config):
    from video2data.core.web.backend.server import lineage_view
    rid = manual.initialize(config)['run_id']
    manual.step(config, rid, 'register')
    other_rid = manual.initialize(config)['run_id']
    run = Path(config['root']) / 'runs' / rid
    other = Path(config['root']) / 'runs' / other_rid
    atomic_json(run / 'sequence_exports' / 'dataset_aaa.json', {
        'run_id': rid, 'dataset_id': 'dataset_aaa',
        'dataset_dir': '/out/dataset_aaa',
        'manifest_uri': 'file:///out/dataset_aaa/manifest.json',
        'manifest_sha256': 'a' * 64, 'execution': 'succeeded',
    })
    atomic_json(other / 'sequence_exports' / 'dataset_bbb.json', {
        'run_id': other_rid, 'dataset_id': 'dataset_bbb',
        'dataset_dir': '/out/dataset_bbb',
        'manifest_uri': 'file:///out/dataset_bbb/manifest.json',
        'manifest_sha256': 'b' * 64, 'execution': 'succeeded',
    })
    view = lineage_view(Path(config['root']), rid)
    assert view['run_id'] == rid
    assert view['namespace'] == config['namespace']
    stages = {row['stage']: row for row in view['stages']}
    assert list(stages) == ['register', 'quality', 'analysis', 'vipe']
    assert stages['register']['execution'] == 'succeeded'
    assert stages['quality']['execution'] == 'not_executed'
    assert stages['vipe']['execution'] == 'not_executed'
    assert view['dataset']['dataset_id'] == 'dataset_aaa'
    assert 'dataset_bbb' not in json.dumps(view)
    assert 'raw=1' in view['raw_graph_url']


def test_runtime_without_qwen_runs_cpu_stages(config):
    config.pop('qwen', None)
    config.pop('annotation_workers', None)
    rid = manual.initialize(config)['run_id']
    for name in ('register', 'quality', 'analysis'):
        value = manual.step(config, rid, name)
        assert value['execution'] == 'succeeded', name
    status = manual.status(config['root'], rid)
    assert status['next_stage'] == 'vipe'
    run = Path(config['root']) / 'runs' / rid
    assert not (run / 'runtime' / 'qwen').exists()


def test_workflow_initializes_without_legacy_base_class(config):
    workflow = Workflow(config)
    assert workflow.name == 'video_to_review'
    assert workflow.logger.name == 'workflow.video_to_review'
    assert workflow.config['root'] == config['root']
    assert not hasattr(workflow, 'tasks')
    assert not hasattr(workflow, 'output_dir')


def test_lineage_view_reports_failed_stage_state(config):
    from video2data.core.web.backend.server import lineage_view
    rid = manual.initialize(config)['run_id']
    run = Path(config['root']) / 'runs' / rid
    atomic_json(run / 'state.json', {
        'run_id': rid, 'execution': 'interrupted', 'failed_stage': 'vipe',
        'error_code': 'vipe_process_failed'})
    atomic_json(run / 'stages' / 'vipe.state.json', {
        'stage': 'vipe', 'run_id': '11111111-1111-1111-1111-111111111111',
        'execution': 'failed', 'error_code': 'vipe_process_failed',
        'input_dataset': 'analysis_x'})
    view = lineage_view(Path(config['root']), rid)
    stages = {row['stage']: row for row in view['stages']}
    assert stages['vipe']['execution'] == 'failed'
    assert stages['vipe']['reason'] == 'vipe_process_failed'
    assert stages['vipe']['run_id'] == '11111111-1111-1111-1111-111111111111'
    assert stages['quality']['execution'] == 'not_executed'
    assert view['error_code'] == 'vipe_process_failed'
    (run / 'stages' / 'vipe.state.json').unlink()
    fallback = lineage_view(Path(config['root']), rid)
    stages = {row['stage']: row for row in fallback['stages']}
    assert stages['vipe']['execution'] == 'failed'
    assert stages['vipe']['reason'] == 'vipe_process_failed'

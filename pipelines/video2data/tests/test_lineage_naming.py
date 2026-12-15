from video2data.common.lineage.naming import dataset_name, job_name, wire_namespace, wire_event


def test_new_readable_identity_retains_full_digest_and_old_batches_unchanged():
    raw='quality_'+'a'*64
    cfg={'lineage_naming':'zh_v1'}
    assert dataset_name({},raw)==raw
    name=dataset_name(cfg,raw)
    assert name=='02-完整解码与画质检查__'+'a'*64
    assert dataset_name(cfg,name)==name
    assert dataset_name(cfg,'generated_'+'b'*64)=='generated_'+'b'*64


def test_model_and_skip_names_are_accurate():
    cfg={'lineage_naming':'zh_v1','inputs':[{'kind':'video'}],
         'qwen':{'model':'deepseek-v4.1-flash-1017-h20'}}
    assert 'DeepSeek1017' in job_name(cfg,'caption')
    assert '轨迹估计' in job_name(cfg,'vipe')
    assert job_name({},'caption')=='video_curation.caption'


def test_v2_pose_labels_do_not_rewrite_historical_wire_names():
    cfg = {"lineage_naming": "zh_v2", "inputs": [{"kind": "generated"}]}
    assert dataset_name(cfg, "vipe_" + "a" * 32).startswith("06-相机轨迹估计-ViPE__")
    assert job_name(cfg, "vipe") == "06-相机轨迹估计-ViPE"
    cfg["lineage_naming"] = "zh_v1"
    assert dataset_name(cfg, "vipe_" + "a" * 32).startswith("06-轨迹估计__")


def test_expanded_batch_is_explicit_and_bounded(tmp_path):
    import copy
    import pytest
    from video2data.workflows.web_video_to_dataset.workflow import validate_config
    cfg={'root':str(tmp_path/'out'),'gpu_enabled':False,'qwen':{'endpoint':'http://127.0.0.1:9000'},
         'inputs':[{'sample_id':'case_'+str(i),'kind':'video','path':str(tmp_path/('input_'+str(i)+'.mp4')),'sha256':'a'*64} for i in range(30)]}
    with pytest.raises(ValueError,match='invalid_scope'):validate_config(cfg)
    cfg['batch_limit']=30;cfg['lineage_naming']='zh_v1'
    assert len(validate_config(cfg)['inputs'])==30
    cfg['batch_limit']=65
    with pytest.raises(ValueError,match='invalid_batch_limit'):validate_config(cfg)


def test_readable_names_reach_serialized_event(tmp_path):
    import uuid
    from video2data.common.lineage.client import make_event
    cfg={'lineage_naming':'zh_v1','qwen':{'model':'deepseek-v4.1-flash-1017-h20'}}
    manifest=tmp_path/'manifest.json';manifest.write_text('{}')
    from video2data.common.storage.local import sha256
    state=dict(run_id=str(uuid.uuid4()),namespace='test-readable',job_name=job_name(cfg,'caption'),
        stage='caption',input_dataset=dataset_name(cfg,'vipe_'+'a'*64),batch_id='test',
        code_sha256='a'*64,parameters={},processing_status='succeeded',training_eligible=False,
        manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest))
    event=make_event(state,'COMPLETE',dataset_name(cfg,'caption_'+'b'*64))
    assert event['job']['name'].endswith('DeepSeek1017')
    assert event['inputs'][0]['name'].startswith('06-')
    assert event['outputs'][0]['name'].startswith('07-视频观察')


def test_namespace_transport_is_stable_and_preserves_source_events():
    import copy
    old='SpatialVID_30_视频清洗与血缘_20261023'
    assert wire_namespace('old_namespace')=='old_namespace'
    assert wire_namespace(old).isascii()
    assert wire_namespace(wire_namespace(old))==wire_namespace(old)
    assert wire_namespace(old)!=wire_namespace(old+'新')
    source={'job':{'namespace':old,'name':'中文算子'},'run':{'runId':'stable','facets':{'parent':{'job':{'namespace':old,'name':'父任务'}}}},'inputs':[{'namespace':old,'name':'原视频'}],'outputs':[]}
    before=copy.deepcopy(source);wire=wire_event(source)
    assert source==before
    assert wire['job']['namespace']==wire_namespace(old)
    assert wire['job']['name']=='中文算子'
    assert wire['inputs'][0]['name']=='原视频'
    assert wire['run']['runId']=='stable'
    assert wire['run']['facets']['parent']['job']['namespace']==wire_namespace(old)


def test_outbox_keeps_original_and_audits_transport(tmp_path,monkeypatch):
    import uuid
    from video2data.common.lineage.client import Outbox,make_event
    from video2data.common.storage.local import read_json,sha256,digest
    state=dict(run_id=str(uuid.uuid4()),namespace='中文批次',job_name='文件登记',stage='register',
               input_dataset='原视频',batch_id='test',code_sha256='a'*64,parameters={},processing_status='running',training_eligible=False)
    event=make_event(state,'START');box=Outbox(tmp_path/'box','http://127.0.0.1:15000')
    path=box.enqueue(event);original=path.read_bytes();calls=[]
    def post(url,**kw):
        import json
        from types import SimpleNamespace
        calls.append(json.loads(kw['data']));return SimpleNamespace(status_code=201)
    monkeypatch.setattr('video2data.common.lineage.client.requests.post',post)
    assert box.drain(attempts=1)['pending']==0
    assert (box.root/'sent'/path.name).read_bytes()==original
    receipt=read_json(box.root/'transport'/path.name)
    assert receipt['source_event_sha256']==digest(event)
    assert receipt['wire_event_sha256']==digest(calls[0])
    assert calls[0]['job']['namespace'].isascii()
    assert calls[0]['run']['runId']==state['run_id']
    box.drain(attempts=1);assert len(calls)==1

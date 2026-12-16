"""Runtime failure tests. All media and responses are isolated synthetic fixtures."""
import requests

from video2data.shared.storage.local import atomic_json,read_json
from video2data.shared.tasks.annotation import vlm_caption as models
from video2data.tests.fixtures.video_config import config
from video2data.shared.tasks.annotation.vlm_caption.vlm_client import VLMClient


def test_model_timeout_keeps_failed_record(config,tmp_path,monkeypatch):
    config['gpu_enabled']=True
    lock=tmp_path/'weights.json';atomic_json(lock,{'synthetic_test_only':True})
    config['qwen'].update(revision='test-only',weights_manifest=str(lock))
    monkeypatch.setattr('video2data.shared.runtime.gpu_runtime.verify_weights',lambda p:'test-only')
    monkeypatch.setattr(models.time,'sleep',lambda n:None)
    calls=[]
    def timeout(self,payload):
        calls.append(payload)
        raise requests.Timeout('isolated timeout test')
    monkeypatch.setattr(VLMClient,'_post',timeout)
    folder=tmp_path/'run/artifacts/test/qwen/attempt';folder.mkdir(parents=True)
    segments={'segments':[dict(segment_id='s1',start_frame=0,end_frame_exclusive=3)]}
    result=models.annotate(config['inputs'][0],dict(readable=True,pts=[0,.1,.2]),segments,folder,config)
    assert len(calls)==2
    assert result['execution']=='failed'
    assert result['results'][0]['response_count']==0
    assert read_json(folder/'s1/result.json')['reason']=='RuntimeError'
    assert not list((tmp_path/'run/checkpoint_parts').rglob('receipt.json'))


def test_illegal_model_json_keeps_raw_response(config,tmp_path,monkeypatch):
    config['gpu_enabled']=True
    config['qwen'].update(revision='test-only',weights_manifest='test-only')
    monkeypatch.setattr('video2data.shared.runtime.gpu_runtime.verify_weights',lambda p:'test-only')
    monkeypatch.setattr(VLMClient,'_post',lambda self,payload:{'model':'Qwen/Qwen3.5-9B','choices':[{'message':{'content':'not JSON'}}]})
    folder=tmp_path/'run/artifacts/test/qwen/attempt';folder.mkdir(parents=True)
    result=models.annotate(config['inputs'][0],dict(readable=True,pts=[0,.1]),{'segments':[dict(segment_id='s1',start_frame=0,end_frame_exclusive=2)]},folder,config)
    assert result['execution']=='failed'
    assert read_json(folder/'s1/observation_response.json')['raw']=='not JSON'
    assert len(read_json(folder/'s1/responses.json'))==1


def test_structured_response_cannot_cite_unseen_frames():
    import jsonschema
    import pytest
    schema=models.annotation_schema([0,12,24],True)
    checks={'observation_consistency':'uncertain','requirements':[]}
    jsonschema.validate({'decision':'uncertain','reason':'insufficient evidence','evidence_frames':[],'checks':checks},schema)
    try:jsonschema.validate({'decision':'consistent','reason':'x','evidence_frames':[1],'checks':checks},schema)
    except jsonschema.ValidationError:pass
    else:raise AssertionError('unseen frame accepted')
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({'decision':'consistent','reason':'x','evidence_frames':[0]},schema)

def test_truncated_output_retries_once_and_preserves_both_responses(config,tmp_path,monkeypatch):
    import json
    config['gpu_enabled']=True
    config['qwen'].update(revision='test-only',weights_manifest='test-only')
    monkeypatch.setattr('video2data.shared.runtime.gpu_runtime.verify_weights',lambda p:'test-only')
    budgets=[]
    observation=dict(caption='测试视频中画面保持不变，没有观察到明显的相机运动或物体运动。',short_caption='test',scene='test',objects=[],visible_actions=[],completion='unknown',anomalies=[],evidence_frames=[0])
    def post(self,payload):
        budgets.append(payload['max_tokens'])
        return {'model':'Qwen/Qwen3.5-9B','choices':[{'finish_reason':'length' if len(budgets)==1 else 'stop',
            'message':{'content':'{"incomplete":' if len(budgets)==1 else json.dumps(observation)}}]}
    monkeypatch.setattr(VLMClient,'_post',post)
    folder=tmp_path/'run/artifacts/test/qwen/attempt';folder.mkdir(parents=True)
    result=models.annotate(config['inputs'][0],dict(readable=True,pts=[0,.1]),{'segments':[dict(segment_id='s1',start_frame=0,end_frame_exclusive=2)]},folder,config)
    assert result['execution']=='succeeded'
    assert budgets==[4096,8192]
    calls=read_json(folder/'s1/responses.json')
    assert [c['finish_reason'] for c in calls]==['length','stop']
    assert calls[0]['response']['choices'][0]['message']['content']=='{"incomplete":'

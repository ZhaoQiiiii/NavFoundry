import copy
import json
import subprocess
import threading
import uuid
from pathlib import Path
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import requests
from video2data.common.storage.local import atomic_json,read_json,sha256
from video2data.common.lineage.client import Outbox
from video2data.video_curation import media,models
from video2data.video_curation.workflow import Workflow,load_publication,publish,review,verify,trace
from video2data.video_curation.server import handler
from video2data.video_curation.gpu_runtime import gpu_environment,verify_weights,qwen_service
from video2data.video_curation.pose_to_txt import write_19d_txt


@pytest.fixture
def config(tmp_path):
    source=tmp_path/'input.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=2.3',
        '-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(source)],check=True)
    return dict(root=str(tmp_path/'output'),namespace='wfzf_curation_test_'+uuid.uuid4().hex,
        lineage_endpoint='http://127.0.0.1:9',gpu_enabled=False,parameters=media.DEFAULTS|{'max_seconds':1},
        qwen=dict(endpoint='http://127.0.0.1:18114/v1/chat/completions',model='Qwen/Qwen3.5-9B',revision=None,weights_manifest=None),
        vipe=dict(commit=None,weights_manifest=None),inputs=[dict(sample_id='test_video',kind='generated',path=str(source),sha256=sha256(source))])


def test_time_resets_and_gaps():
    pts=[0,.1,.2,0,.1,5,5.1]
    bounds=media.time_boundaries(pts,1)
    assert [r['frame'] for r in bounds]==[3,5]
    assert media.partition(pts,[r['frame'] for r in bounds],10)==[(0,3,0),(3,5,3),(5,7,5)]


def test_analysis_window_retains_tail():
    assert media.partition([i/10 for i in range(23)],[],1)==[(0,10,0),(10,20,0),(20,23,0)]


def test_scene_boundary_never_crossed():
    assert media.partition([i/10 for i in range(20)],[7],10)==[(0,7,0),(7,20,7)]


def test_deterministic_sampling():
    pts=[i/24 for i in range(250)]
    a=media.sample_indices(pts)
    assert a==media.sample_indices(pts) and a[0]==0 and a[-1]==249 and len(a)<=24


def test_sampling_rejects_time_reset():
    with pytest.raises(ValueError):media.sample_indices([0,.1,0])


def test_duplicate_candidates():
    a=dict(sample_id='a',source={'sha256':'f'},quality={'hashes':[{'phash':'0000'}]*4})
    b=dict(sample_id='b',source={'sha256':'g'},quality={'hashes':[{'phash':'0001'}]*4})
    assert media.duplicates([a,b])['pairs'][0]['type']=='near_duplicate_candidate'
    b['source']['sha256']='f'
    assert media.duplicates([a,b])['pairs'][0]['type']=='exact_duplicate'


@pytest.mark.parametrize('fault',['count','reflection','index','nan','focal'])
def test_invalid_pose(fault):
    p=np.tile(np.eye(4),(2,1,1));k=np.ones((2,4));idx=np.array([0,1])
    if fault=='count':k=k[:1]
    if fault=='reflection':p[0,0,0]=-1
    if fault=='index':idx[1]=200
    if fault=='nan':p[0,0,0]=np.nan
    if fault=='focal':k[0,0]=0
    with pytest.raises(ValueError):models.validate_pose(p,k,idx,10)


def test_legacy_pose_count_no_silent_truncation(tmp_path):
    with pytest.raises(ValueError,match='pose_intrinsics_count_mismatch'):
        write_19d_txt(np.tile(np.eye(4),(2,1,1)),np.ones((1,4)),100,100,tmp_path/'pose.txt')


@pytest.mark.parametrize('endpoint',['https://api.example.com/v1','http://127.0.0.1@evil.test/v1','http://user:pass@localhost/v1'])
def test_no_cloud_fallback(endpoint):
    with pytest.raises(ValueError):models.local_endpoint(endpoint)


@pytest.mark.parametrize('value',['not json','{"decision":"consistent","reason":"x","evidence_frames":[99]}','{"decision":"consistent","reason":"x","evidence_frames":[]}'])
def test_annotation_evidence_validation(value):
    with pytest.raises(ValueError):models.parse_annotation(value,[0,1],True)


def test_cpu_mode_never_calls_gpu(config,tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('GPU call in CPU mode')
    monkeypatch.setattr(models.subprocess,'run',forbidden)
    source=config['inputs'][0]
    assert models.vipe_pose(source,{},dict(readable=True),tmp_path,tmp_path,config)['execution']=='blocked'
    assert models.annotate(source,dict(readable=True),{},tmp_path,config)['model_called'] is False


def test_gpu_environment_uses_only_selected_runtime(monkeypatch):
    monkeypatch.setenv('HTTPS_PROXY','http://127.0.0.1:9')
    env=gpu_environment(dict(python='/isolated/bin/python',gpu=0,environment={'HF_HUB_OFFLINE':'1'}))
    assert env['PATH'].startswith('/isolated/bin:')
    assert env['CUDA_VISIBLE_DEVICES']=='0' and 'HTTPS_PROXY' not in env
    with pytest.raises(ValueError):gpu_environment({'environment':{'API_TOKEN':'not-allowed'}})


def test_model_weight_change_detected(tmp_path):
    weights=tmp_path/'weights';weights.write_bytes(b'original')
    manifest=tmp_path/'manifest.json'
    atomic_json(manifest,{'files':[dict(path=str(weights),sha256=sha256(weights))]})
    assert verify_weights(manifest)==sha256(manifest)
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError,match='model_weight_hash_mismatch'):verify_weights(manifest)


def test_qwen_service_never_replaces_existing_listener(tmp_path):
    import socket
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));listener.listen()
        cfg=dict(managed_service=True,port=listener.getsockname()[1])
        with pytest.raises(ValueError,match='already_owned'):
            with qwen_service(cfg,tmp_path):pass
        assert listener.fileno()>=0


def test_full_cpu_recovery_publication_and_review(config):
    w=Workflow(config);first=w.execute(stop_after='quality')
    checkpoint=read_json(w.run/'checkpoint/test_video/quality.json')
    mtime=(w.run/checkpoint['result']['artifact_dir']/'pts.json').stat().st_mtime_ns
    result=Workflow(config,w.id).execute()
    assert result['cpu_processing_passed'] and not result['full_plan_complete']
    assert result['lineage']['status']=='unavailable' and result['pending_events']>0
    assert (w.run/checkpoint['result']['artifact_dir']/'pts.json').stat().st_mtime_ns==mtime
    folder,manifest,rows=load_publication(w.root,w.id)
    assert len(rows[0]['segments']['segments'])==3 and rows[0]['human_review_status']=='pending'
    assert trace(w.root,w.id,'test_video',22)['source_frame_index']==22
    frozen_hash=sha256(folder/'samples.jsonl')
    a=publish(w.root,w.id);b=publish(w.root,w.id)
    assert a==b
    record=review(w.root,w.id,'test_video','keep','isolated-test',reviewer_type='test')
    revised=publish(w.root,w.id)
    assert revised['dataset_version']!=a['dataset_version']
    assert sha256(folder/'samples.jsonl')==frozen_hash
    assert read_json(Path(revised['published_path'])/'dataset_manifest.json')['human_reviewed']==0
    assert verify(w.root,w.id)['deterministic_export']


def test_corrupt_checkpoint_recomputes_only_affected_item(config):
    config['inputs'].append(config['inputs'][0]|{'sample_id':'test_second'})
    w=Workflow(config);w.execute(stop_after='quality')
    first=read_json(w.run/'checkpoint/test_video/quality.json')
    other=read_json(w.run/'checkpoint/test_second/quality.json')
    atomic_json(w.run/first['result']['artifact_dir']/'pts.json',['corrupted'])
    Workflow(config,w.id).execute()
    assert read_json(w.run/'checkpoint/test_video/quality.json')['result']['artifact_dir']!=first['result']['artifact_dir']
    assert read_json(w.run/'checkpoint/test_second/quality.json')['result']['artifact_dir']==other['result']['artifact_dir']


def test_changed_parameters_require_new_run(config):
    w=Workflow(config);w.execute(stop_after='register')
    config['parameters']['max_seconds']=2
    with pytest.raises(ValueError,match='requires_new_run'):Workflow(config,w.id).execute()
    assert Workflow(config).id!=w.id


def test_resume_after_files_published_before_terminal_event(config,monkeypatch):
    w=Workflow(config)
    original=w.emit
    def interrupt(state,kind,output=None):
        if state['stage']=='publish':raise KeyboardInterrupt()
        return original(state,kind,output)
    monkeypatch.setattr(w,'emit',interrupt)
    with pytest.raises(KeyboardInterrupt):w.execute()
    folder=load_publication(w.root,w.id)[0]
    before=sha256(folder/'samples.jsonl')
    result=Workflow(config,w.id).execute()
    assert result['cpu_processing_passed'] and sha256(folder/'samples.jsonl')==before


def test_review_quality_info_uses_effective_quality(config):
    from video2data.tasks.processing.filter.media_quality_filter.scene_refinement import effective_quality
    w=Workflow(config);w.execute()
    rows=read_json(w.run/'results.json')
    row=rows[0];pts=row['quality']['pts'];frame=10
    row['analysis']['scene_candidates']=[{'frame':frame,'pts':pts[frame],
        'reason':'scene_change_candidate','detectors':['adaptive'],'evidence_images':[]}]
    row['quality']['anomalies']={'flicker':[{'start_frame':frame,'end_frame':frame,
        'start_pts':pts[frame],'end_pts':pts[frame]}]}
    row['quality']['hard_boundaries']=[]
    row['quality']['status']='needs_review'
    effective=effective_quality(row['quality'],row['analysis'])
    assert effective['status']=='passed'
    row['analysis']['quality_refinement']=effective['quality_refinement']
    atomic_json(w.run/'results.json',rows)
    result=publish(w.root,w.id)
    frozen=load_publication(w.root,w.id,result['dataset_version'])[2][0]
    info=frozen['quality_info']
    assert info['status']=='passed'
    assert info['anomalies']['flicker']==[]
    assert info['raw_anomalies']['flicker']==row['quality']['anomalies']['flicker']
    assert info['quality_refinement']==effective['quality_refinement']


def test_human_review_updates_new_version_not_old(config):
    w=Workflow(config);w.execute()
    old=load_publication(w.root,w.id)[0]
    before=sha256(old/'samples.jsonl')
    review(w.root,w.id,'test_video','keep','test-person',caption='仅在隔离测试中使用的标注')
    new=publish(w.root,w.id)
    rows=load_publication(w.root,w.id,new['dataset_version'])[2]
    assert rows[0]['human_review_status']=='keep' and rows[0]['disposition']=='candidate'
    assert rows[0]['human_caption']=='仅在隔离测试中使用的标注'
    assert rows[0]['training_eligible'] is False and sha256(old/'samples.jsonl')==before


def test_bad_hash_isolated(config):
    config['inputs'][0]['sha256']='0'*64
    w=Workflow(config);w.execute()
    row=read_json(w.run/'results.json')[0]
    assert row['register']['execution']=='failed'
    assert row['quality']['reason']=='registration_failed'
    assert row['caption']['reason']=='registration_failed'


def test_corrupt_video(config,tmp_path):
    bad=tmp_path/'bad.mp4';bad.write_bytes(b'not a video')
    config['inputs'][0].update(path=str(bad),sha256=sha256(bad))
    w=Workflow(config);w.execute()
    row=read_json(w.run/'results.json')[0]
    assert row['quality']['execution']=='failed' and row['segments']['execution']=='blocked'


def test_http_read_trace_range_and_review(config):
    w=Workflow(config);w.execute()
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(w.root,w.id))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base='http://127.0.0.1:'+str(server.server_port)
    try:
        catalog=requests.get(base+'/api/catalog').json();row=catalog['rows'][0]
        media_url=base+'/media?path='+row['register']['artifact_dir']+'/video.mp4'
        r=requests.get(media_url,headers={'Range':'bytes=0-31'})
        assert r.status_code==206 and len(r.content)==32
        assert requests.get(base+'/api/trace?sample=test_video&frame=5').json()['source_frame_index']==5
        assert requests.get(base+'/media?path=../../config.json').status_code==400
        payload=dict(sample_id='test_video',decision='pending',reviewer='isolated-http-test')
        assert requests.post(base+'/api/review',json=payload).status_code==403
        r=requests.post(base+'/api/review',json=payload,headers={'X-Review-Request':'1','Origin':base})
        assert r.status_code==201
        assert load_publication(w.root,w.id)[2][0]['human_review_status']=='pending'
        headers={'X-Review-Request':'1','Origin':base}
        first=catalog['manifest']['dataset_version']
        revised=requests.post(base+'/api/publish',json={},headers=headers)
        assert revised.status_code==201
        version=revised.json()['dataset_version']
        assert version!=first
        revised_catalog=requests.get(base+'/api/catalog',params={'version':version}).json()
        assert revised_catalog['manifest']['human_reviewed']==0
        assert revised_catalog['verification'] is None
        assert requests.get(base+'/api/trace',params={'sample':'test_video','frame':5,'version':version}).json()['dataset_version']==version
        r=requests.post(base+'/api/review',json=payload|{'version':version},headers=headers)
        assert r.status_code==201 and r.json()['dataset_version']==version
    finally:server.shutdown();server.server_close()


def test_failed_vipe_is_not_success(config,tmp_path,monkeypatch):
    config['gpu_enabled']=True
    weight_lock=tmp_path/'test-weights.json';atomic_json(weight_lock,{'synthetic_test_only':True})
    config['vipe']=dict(commit='test',weights_manifest=str(weight_lock),executable='not-a-real-model')
    monkeypatch.setattr('video2data.deploy.models.gpu_runtime.verify_weights',lambda p: 'test')
    class FailedProcess:
        returncode=3
        def __init__(self,*a,**kw):pass
        def wait(self,**kw):return 3
    monkeypatch.setattr(models.subprocess,'Popen',FailedProcess)
    out=tmp_path/'run/artifacts/test/vipe/attempt';out.mkdir(parents=True)
    segments={'segments':[dict(segment_id='s1',media='clip.mp4',start_frame=0,end_frame_exclusive=2)]}
    result=models.vipe_pose(config['inputs'][0],segments,dict(readable=True,pts=[0,.1]),tmp_path,out,config)
    assert result['execution']=='failed' and result['model_called']
    assert result['successful_segments']==0 and result['attempted_segments']==1
    assert (out/'s1/invocation.json').exists()


def test_segment_cache_requires_verified_success(tmp_path):
    out=tmp_path/'out';out.mkdir();atomic_json(out/'output.json',{'value':1})
    cache=tmp_path/'cache'
    models.save_part(cache,out,dict(execution='failed'))
    assert models.restore_part(cache,tmp_path/'unused') is None
    models.save_part(cache,out,dict(execution='succeeded'))
    restored=tmp_path/'restored'
    assert models.restore_part(cache,restored)['execution']=='succeeded'
    assert sha256(restored/'output.json')==sha256(out/'output.json')
    atomic_json(cache/'files/output.json',{'tampered':True})
    assert models.restore_part(cache,tmp_path/'corrupt') is None


def test_annotation_rejects_wrong_types():
    value=dict(short_caption='x',scene='x',objects='not an array',visible_actions=[],completion='unknown',anomalies=[],evidence_frames=[0])
    with pytest.raises(ValueError,match='field_type'):models.parse_annotation(json.dumps(value),[0])


def test_invocation_flag_not_accepted_as_model_evidence(config):
    from video2data.video_curation.workflow import independent_model_check
    w=Workflow(config);w.execute();folder,_,rows=load_publication(w.root,w.id)
    rows[0]['caption'].update(model_called=True,execution='succeeded')
    rows[0]['vipe'].update(model_called=True,execution='succeeded')
    checked=independent_model_check(folder,rows)
    assert not checked['passed'] and checked['qwen_called']==0 and checked['vipe_valid']==0


def test_failed_stage_gets_new_lineage_run(config):
    w=Workflow(config);w.run.mkdir(parents=True,exist_ok=True)
    def failed():raise RuntimeError('isolated-test')
    with pytest.raises(RuntimeError):w.stage('caption','input',failed)
    previous=read_json(w.run/'stages/caption.state.json')
    assert previous['execution']=='failed'
    w.stage('caption','input',lambda:[])
    assert read_json(w.run/'stages/caption.state.json')['run_id']!=previous['run_id']

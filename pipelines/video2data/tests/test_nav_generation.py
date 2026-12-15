"""Isolated fixtures; these tests do not count as generated videos or human review."""
import copy
import json
import uuid
from pathlib import Path
import pytest
import requests
import yaml

from video2data.common.storage.local import atomic_json, read_json, sha256, inventory
from video2data.nav_generation.vendor import load_vendor
from video2data.nav_generation.pipeline import safe_generate, Generation, configured_tasks
from video2data.nav_generation.runtime import UnresolvedGeneration
from video2data.core.workflow import Workflow, trace, validate_generation_origin, load_publication
from video2data.tests.fixtures.video_config import config


@pytest.fixture(scope='module')
def vendor(tmp_path_factory):
    return load_vendor(tmp_path_factory.mktemp('navgen-vendor'))


@pytest.fixture
def request_record(vendor):
    return dict(sample_id='going_forward_test',prompt_id='fixture_prompt',video_prompt='test only',
        spec=dict(num_frames=124,seed=42,task_id='going_forward'))


@pytest.fixture
def video_config(tmp_path):
    return dict(base_url='http://127.0.0.1:9',width=832,height=480,fps=24,denoise_steps=8,
        audio_flow_shift=3,flow_shift=12,timeout=1,max_wait=1,poll_seconds=0,
        generation_identity_version=2,quality_debug_root=str(tmp_path/'debug'))


def test_quota_and_actual_step_semantics(vendor,video_config):
    from nav_t2v.tasks import build_tasks
    from nav_t2v.videos import form_for
    taxonomy=yaml.safe_load((vendor/'configs/tasks.yaml').read_text())
    taxonomy['sampling'].update(total_samples=6,seed=42)
    for key,value in taxonomy['tasks'].items():
        value.update(enabled=key in {'going_forward','translation','bypassing_objects'},weight=1)
    taxonomy['tasks']['translation']['motion_variants']['backward']['weight']=0
    taxonomy['tasks']['bypassing_objects']['duration_seconds']=8
    objects=[dict(source_id='fixture',accepted=True,environments=['indoor','outdoor'],affordances=['solid_obstacle','landmark','bypass','target'],size_class='medium')]
    # Populate every declared affordance without pretending this is a real object judgement.
    objects[0]['affordances'] += [v['requires'] for v in taxonomy['tasks'].values()]
    tasks,_=build_tasks({'video':video_config},taxonomy,objects)
    assert len(tasks)==6
    for kind in ('translation','bypassing_objects'):
        assert {r['motion_variant'] for r in tasks if r['task_id']==kind}=={'left','right'}
    assert [r['num_frames'] for r in tasks]==[124,124,192,124,124,192]
    assert form_for(dict(spec=tasks[0],sample_id=tasks[0]['sample_id'],prompt_id='test',video_prompt='test'),video_config)['num_inference_steps']=='9'


def test_prompt_change_changes_generation_identity(vendor,request_record,video_config):
    from nav_t2v.videos import generation_identity
    a=generation_identity(request_record,video_config)
    assert a==generation_identity(request_record,video_config|{'base_url':'http://127.0.0.1:10'})
    assert a!=generation_identity(request_record|{'video_prompt':'changed','prompt_id':'new'},video_config)
    assert a!=generation_identity(request_record,video_config|{'denoise_steps':7})


def test_outdoor_override_keeps_only_bypass_outdoors(vendor,video_config):
    taxonomy=yaml.safe_load((vendor/'configs/tasks.yaml').read_text())
    taxonomy['sampling'].update(total_samples=6,seed=42)
    for key,value in taxonomy['tasks'].items():
        value.update(enabled=key in {'going_forward','translation','bypassing_objects'},weight=1)
    taxonomy['tasks']['translation']['motion_variants']['backward']['weight']=0
    taxonomy['tasks']['bypassing_objects']['duration_seconds']=8
    objects=[dict(source_id='indoor',accepted=True,environments=['indoor'],affordances=['approach']),
             dict(source_id='outdoor',accepted=True,environments=['outdoor'],affordances=['orbit'])]
    rows,_=configured_tasks({'video':video_config},taxonomy,objects,{'bypassing_objects':{'outdoor':1}})
    assert len(rows)==6 and rows[0]['task_id']=='going_forward'
    assert {r['seed'] for r in rows}==set(range(42,48))
    for kind in ('going_forward','translation'):
        assert {r['environment'] for r in rows if r['task_id']==kind}=={'indoor','outdoor'}
    bypass=[r for r in rows if r['task_id']=='bypassing_objects']
    assert {r['motion_variant'] for r in bypass}=={'left','right'}
    assert all(r['environment']=='outdoor' and r['num_frames']==192 for r in bypass)
    assert rows==configured_tasks({'video':video_config},taxonomy,objects,{'bypassing_objects':{'outdoor':1}})[0]


def test_reused_objects_reject_changed_candidate_list(tmp_path):
    old=tmp_path/'generation/runs'/str(uuid.uuid4());old.mkdir(parents=True)
    current=tmp_path/'new';current.mkdir()
    manifest=old/'manifests/objects.json';atomic_json(manifest,{'fixture':True})
    origin={'run_id':old.name,'manifest_sha256':sha256(manifest)}
    atomic_json(old/'stages/objects.json',dict(execution='succeeded',manifest_sha256=origin['manifest_sha256']))
    atomic_json(old/'config.json',dict(qwen={},source_csv_sha256='same'))
    (old/'candidates.jsonl').write_text('original')
    (current/'candidates.jsonl').write_text('changed')
    g=Generation.__new__(Generation);g.root=tmp_path;g.run=current
    g.c=dict(reuse_objects_from=origin,qwen={},source_csv_sha256='same')
    with pytest.raises(ValueError,match='input_or_model_changed'):g.import_objects()


def test_unknown_submission_never_posts_again(vendor,request_record,video_config,tmp_path,monkeypatch):
    from nav_t2v import videos
    identity=videos.generation_identity(request_record,video_config)
    atomic_json(tmp_path/'video_records'/f'{identity}.json',dict(status='submit_unknown'))
    monkeypatch.setattr(videos.requests,'post',lambda *a,**k:pytest.fail('duplicate POST'))
    with pytest.raises(UnresolvedGeneration,match='submit_unknown'):
        safe_generate(request_record,video_config,tmp_path)


def test_completed_video_mutation_refused_before_service(vendor,request_record,video_config,tmp_path,monkeypatch):
    from nav_t2v import videos
    video=tmp_path/'video.mp4';video.write_bytes(b'original')
    state=dict(status='completed',sha256=sha256(video),output=str(video))
    atomic_json(tmp_path/'video_records'/f'{videos.generation_identity(request_record,video_config)}.json',state)
    video.write_bytes(b'modified')
    monkeypatch.setattr(videos,'generate',lambda *a,**k:pytest.fail('must not regenerate'))
    with pytest.raises(ValueError,match='hash_mismatch'):
        safe_generate(request_record,video_config,tmp_path)


def test_interrupted_download_resumes_original_job(vendor,request_record,video_config,tmp_path,monkeypatch):
    from nav_t2v import videos
    key=videos.generation_identity(request_record,video_config)
    output=tmp_path/'videos'/f"{request_record['sample_id']}_{key[:8]}.mp4"
    state=dict(status='downloading',sample_id=request_record['sample_id'],job_id='existing_job',generation_id=key,
               output=str(output),form=videos.form_for(request_record,video_config),attempts=[])
    atomic_json(tmp_path/'video_records'/f'{key}.json',state)
    monkeypatch.setattr(videos.requests,'post',lambda *a,**k:pytest.fail('duplicate POST'))
    attempts=[]
    class Response:
        def __init__(self,fail=False):self.fail=fail
        def json(self):return {'status':'completed'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def iter_content(self,*args):
            yield b'part'
            if self.fail:raise requests.ConnectionError('fixture download interruption')
            yield b'complete'
    def get(url,*args,**kwargs):
        assert '/existing_job' in url
        if url.endswith('/content'):
            attempts.append(url);return Response(fail=len(attempts)==1)
        return Response()
    monkeypatch.setattr(videos,'request_get',get)
    assert videos.generate(request_record,video_config,tmp_path)['status']=='waiting'
    result=videos.generate(request_record,video_config,tmp_path)
    assert result['status']=='completed' and result['job_id']=='existing_job'
    assert output.read_bytes()==b'partcomplete'


def test_handoff_uses_exact_dataset_and_frame_trace(config,tmp_path):
    producer=tmp_path/'producer';producer.mkdir()
    rid=str(uuid.uuid4())
    config['inputs'][0].update(generation_id='fixture_generation',generation={'synthetic_test_only':True})
    manifest=producer/'generation_manifest.json'
    atomic_json(manifest,dict(schema_version='nav-generation-test-fixture',purpose='review',training_eligible=False,
        code_sha256='a'*64,source_archive_sha256='b'*64,code_manifest=[],stage_history=[],
        namespace=config['namespace'],producer_run_id=rid,inputs=config['inputs'],files=[],work_root=str(producer)))
    for name,value in [('code_manifest.json',[]),('history.json',[])]:atomic_json(producer/name,value)
    (producer/'code_bundle.zip').write_bytes(b'fixture not code')
    node='generated_'+sha256(manifest)
    config['upstream']=dict(kind='nav_generation',namespace=config['namespace'],run_id=rid,
        dataset_version=node,manifest_path=str(manifest),manifest_sha256=sha256(manifest))
    w=Workflow(config);w.execute()
    history=read_json(w.run/'stage_history.json')
    assert history[0]['input_dataset']==node
    for index in (0,11,22):
        result=trace(config['root'],w.id,'test_video',index)
        assert result['source_record']['generation_id']=='fixture_generation'
        assert result['source_frame_index']==index and result['training_eligible'] is False
    folder,_,_=load_publication(config['root'],w.id)
    assert sha256(folder/'artifacts/generation_origin/generation_manifest.json')==sha256(manifest)
    bad=copy.deepcopy(config);bad['inputs'][0]['instruction']='changed'
    with pytest.raises(ValueError,match='input_manifest_mismatch'):validate_generation_origin(bad)
    bad=copy.deepcopy(config);bad['upstream']['dataset_version']='fake'
    with pytest.raises(ValueError,match='manifest_hash_mismatch'):validate_generation_origin(bad)


def test_fewer_valid_prompts_cannot_complete_stage(vendor,tmp_path,monkeypatch):
    g=Generation.__new__(Generation);g.work=tmp_path
    (tmp_path/'prompts.jsonl').write_text(json.dumps({'status':'ok'})+'\n')
    monkeypatch.setattr(g,'vendor_stage',lambda _:None)
    with pytest.raises(ValueError,match='six_validated'):g.prompt_stage()


def test_imported_object_stage_is_not_shown_as_fresh_inference():
    from video2data.web.backend.server import generation_stage_labels
    prior=[dict(stage='objects',execution='succeeded',execution_mode='verified_result_import',model_called=False)]
    label=generation_stage_labels(prior)['objects']
    assert label[0]=='沿用物体筛选结果'
    assert '未重新调用' in label[2]
    assert generation_stage_labels([])['objects'][0]=='物体筛选'


def test_source_snapshot_tracks_current_gpu_runtime_module():
    from video2data.nav_generation.pipeline import source_snapshot
    rows, payload = source_snapshot()
    paths = {row["path"] for row in rows}
    assert payload
    assert "video2data/deploy/models/gpu_runtime.py" in paths
    assert "video2data/video_curation/gpu_runtime.py" not in paths

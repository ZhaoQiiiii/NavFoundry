"""生成端接入编排：复用交接代码，把生成结果交给统一视频处理线。

负责物体/任务/Prompt/生成请求的记录、恢复和 generation Manifest。
实际 MiniMax 运行环境由 runtime 管，交接源码由 vendor 加载并保留出处。
原指令与 Prompt 表示生成意图；视频是否满足要求由后面的独立观察和复核判断。
"""
import argparse
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zipfile

from video2data.common.storage.local import atomic_json, atomic_bytes, canonical, digest, sha256, read_json, inventory, check_files, locked
from video2data.common.lineage.client import Outbox, make_event, query_run
from video2data.video_curation.gpu_runtime import qwen_service
from .runtime import minimax_service, idle_gpus, UnresolvedGeneration
from .vendor import load_vendor, command_environment, ARCHIVE_SHA, ARCHIVE_NAME
from . import VERSION

STAGES = {
    "objects": ["物体筛选", "Cap3D 描述与固定候选清单", "本地 Qwen 判断目标与场景适用性", "物体清单、原始响应和剔除原因"],
    "tasks": ["任务规划", "已筛物体与任务配置", "分配前进、左右横移、左右绕行", "6 个固定任务及 seed"],
    "prompts": ["生成 Prompt", "任务、物体与场景", "本地 Qwen 扩写，代码及文本模型复核", "实际 Prompt 与修改记录，不是视频真值"],
    "videos": ["MiniMax 视频生成", "实际 Prompt、seed、模型与 LoRA", "本地生成并校验完整视频", "6 条新视频与不可变生成清单"],
}


def configured_tasks(runtime, taxonomy, objects, overrides):
    """Reuse the colleague planner, with explicit per-task environment approval."""
    from nav_t2v.tasks import build_tasks
    if not overrides:
        return build_tasks(runtime, taxonomy, objects)
    enabled = [k for k, v in taxonomy['tasks'].items() if v['enabled']]
    if set(overrides) - set(enabled):
        raise ValueError('environment_override_unknown_task')
    for weights in overrides.values():
        if not weights or set(weights) - {'indoor', 'outdoor'} or any(type(x) not in (int, float) or x < 0 for x in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError('invalid_environment_override')
    buckets=[]; counts=[]
    for index, key in enumerate(enabled):
        scoped=copy.deepcopy(taxonomy)
        scoped['sampling'].update(total_samples=2, seed=taxonomy['sampling']['seed']+index*2,
            environments=overrides.get(key, taxonomy['sampling']['environments']))
        for name, value in scoped['tasks'].items(): value['enabled']=name==key
        rows, distribution=build_tasks(runtime, scoped, objects)
        buckets.append(rows)
        counts.extend(r for r in distribution if r['enabled'])
    return [bucket[i] for i in range(2) for bucket in buckets], counts


def source_snapshot():
    root = Path(__file__).resolve().parents[2]
    own = Path(__file__).resolve().parent
    paths = sorted(own.glob("*.py")) + [own / "vendor" / ARCHIVE_NAME]
    paths += sorted((root/'video2data/common/lineage').glob('*.py')) + sorted((root/'video2data/common/storage').glob('*.py'))
    paths += [root/'video2data/video_curation/gpu_runtime.py']
    rows = [{"path":p.relative_to(root).as_posix(),"sha256":sha256(p)} for p in paths]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for p,r in zip(paths,rows):
            z.writestr(zipfile.ZipInfo(r["path"],(2020,1,1,0,0,0)),p.read_bytes())
    return rows,buf.getvalue()


def safe_generate(record, config, run):
    from nav_t2v.videos import generate, generation_identity
    from nav_t2v.report import probe
    path = run / "video_records" / (generation_identity(record,config)+".json")
    if path.exists():
        old=read_json(path)
        if old.get("sha256") and sha256(old["output"]) != old["sha256"]:
            raise ValueError("completed_video_hash_mismatch_requires_new_run")
    state=generate(record,config,run,retry_failed=False)
    if state["status"] != "completed":
        if state['status'] in {'waiting','submitted','running','downloading','submit_unknown'}:
            raise UnresolvedGeneration('video_'+state['status'])
        raise ValueError("video_"+state["status"])
    quality=probe(Path(state["output"]),config,record["spec"]["num_frames"])
    state.update(sha256=sha256(state["output"]),file_check=quality)
    atomic_json(path,state)
    if not quality["valid"]:
        raise ValueError("generated_video_integrity_failed")
    metrics=state.get('runtime_metrics',[])
    if not metrics or any(m.get('actual_model_calls')!=8 or m.get('requested_sigma_points')!=9 or m.get('num_frames')!=record['spec']['num_frames'] for m in metrics):
        raise ValueError('eight_step_runtime_evidence_missing')
    return state


class Generation:
    def __init__(self, config, run_id=None):
        self.c=config; self.root=Path(config["root"])
        if not self.root.is_absolute() or self.root in {Path('/'),Path.home()}:
            raise ValueError("unsafe_generation_root")
        self.id=str(uuid.UUID(run_id)) if run_id else str(uuid.uuid4())
        self.run=self.root/"generation/runs"/self.id
        self.work=self.run/"work"
        self.vendor=load_vendor(config["vendor_cache"])
        self.app=Path(__file__).resolve().parents[2]
        self.code_files,self.archive=source_snapshot();self.code_hash=digest(self.code_files)
        self.box=Outbox(self.run/"outbox",config["lineage_endpoint"])
        self.history=[]

    def state(self, name, rid, previous):
        return dict(run_id=rid,batch_id="navgen-six-v1",namespace=self.c["namespace"],job_name="nav_generation."+name,
            stage=name,input_dataset=previous,code_sha256=self.code_hash,parameters=self.c,
            processing_status="running",training_eligible=False,
            parent_run_id=self.id if name!='workflow' else None,
            **({"parent_job":{"namespace":self.c["namespace"],"name":"nav_generation.workflow"}} if name!='workflow' else {}))

    def emit(self, state, kind, output=None):
        for d in ('pending','sent'):
            for p in (self.box.root/d).glob('*.json'):
                e=read_json(p)
                if e['run']['runId']==state['run_id'] and e['eventType']==kind:return
        self.box.enqueue(make_event(state,kind,output))

    def prepare(self):
        config_path=self.run/'config.json'
        if config_path.exists():
            identity=read_json(self.run/'identity.json')
            if digest(self.c)!=identity['config_sha256'] or self.code_hash!=identity['code_sha256']:
                raise ValueError('changed_config_or_code_requires_new_run')
        else:
            if sha256(self.c['source_csv'])!=self.c['source_csv_sha256']:raise ValueError('source_csv_changed')
            atomic_json(config_path,self.c)
            atomic_json(self.run/'identity.json',dict(config_sha256=digest(self.c),code_sha256=self.code_hash))
            atomic_json(self.run/'code_manifest.json',self.code_files)
            atomic_bytes(self.run/'code_bundle.zip',self.archive)
            atomic_json(self.run/'curation_base_config.json',read_json(self.c['curation_base_config']))
            from nav_t2v.objects import candidates
            items=candidates(self.c['source_csv'],24,42)
            atomic_bytes(self.run/'candidates.jsonl',b''.join(canonical(x)+b'\n' for x in items))
            import yaml
            taxonomy=yaml.safe_load((self.vendor/'configs/tasks.yaml').read_text())
            taxonomy['sampling'].update(total_samples=6,seed=42)
            for key,value in taxonomy['tasks'].items():
                value['enabled']=key in {'going_forward','translation','bypassing_objects'}
                value['weight']=1
            taxonomy['tasks']['translation']['motion_variants']['backward']['weight']=0
            taxonomy['tasks']['bypassing_objects']['duration_seconds']=8
            # The colleague allocator uses insertion order for quotas and seeds.
            atomic_bytes(self.run/'taxonomy.json',(json.dumps(taxonomy,ensure_ascii=False,indent=2)+'\n').encode())
            video=self.c['video'] | {'base_url':f"http://127.0.0.1:{self.c['minimax']['port']}",
                'model':self.c['minimax']['model'],'lora':self.c['minimax']['lora'],
                'runtime_archive_sha256':ARCHIVE_SHA,'generation_identity_version':2,
                'quality_debug_root':self.c['minimax']['quality_debug_root'], 'quality_save_latent':False}
            runtime=dict(run_dir=str(self.work),source_csv=self.c['source_csv'],
                objects=dict(candidate_limit=24,batch_size=6,workers=1,candidates_jsonl=str(self.run/'candidates.jsonl')),
                llm=dict(base_url=self.c['qwen']['endpoint'].rsplit('/chat/completions',1)[0],model=self.c['qwen']['model'],
                    model_revision=self.c['qwen']['revision'],timeout=300,max_tokens=6000,temperature=.6,workers=1,repair_rounds=2,scene_only=True),
                video=video,video_worker_urls=[video['base_url']])
            atomic_json(self.run/'runtime.json',runtime)
        self.work.mkdir(exist_ok=True)
        self.runtime=read_json(self.run/'runtime.json')
        self.history=read_json(self.run/'history.json') if (self.run/'history.json').exists() else []
        self.source_node='cap3d_'+self.c['source_csv_sha256']
        self.emit(self.state('workflow',self.id,self.source_node),'START')
        atomic_json(self.root/'latest_generation.json',dict(run_id=self.id))

    def vendor_stage(self, module):
        args=[self.c['cpu_python'],'-m','nav_t2v.'+module,'--config',str(self.run/'runtime.json'),
              '--tasks-config',str(self.run/'taxonomy.json'),'--run-dir',str(self.work)]
        log=self.run/'logs'/f'{module}.log';log.parent.mkdir(exist_ok=True)
        with log.open('ab') as f:
            p=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=command_environment(self.vendor,self.app))
        if p.returncode:raise ValueError(module+'_process_failed')

    def stage(self,name,previous,fn):
        receipt=self.run/'stages'/(name+'.json')
        if receipt.exists():
            old=read_json(receipt)
            if old['execution']=='succeeded':
                check_files(self.work,old['files'])
                return old['output_dataset']
            if old['execution']=='failed':
                atomic_json(self.run/'attempts'/(old['run_id']+'.json'),old)
                old=None
        else:old=None
        record=old or dict(stage=name,run_id=str(uuid.uuid4()),input_dataset=previous,execution='running')
        if name=='objects' and self.c.get('reuse_objects_from'):
            record.update(execution_mode='verified_result_import',model_called=False,
                          source_run_id=self.c['reuse_objects_from']['run_id'])
        atomic_json(receipt,record)
        state=self.state(name,record['run_id'],previous);self.emit(state,'START')
        print('stage:',name,flush=True)
        try:
            fn()
            files=inventory(self.work)
            # The final generated collection is the exact input to curation.
            if name=='videos':
                manifest=self.freeze()
            else:
                manifest=self.run/'manifests'/(name+'.json')
                atomic_json(manifest,dict(stage=name,files=files,work_root=str(self.work),run_id=self.id))
            node='generated_'+sha256(manifest) if name=='videos' else name+'_'+sha256(manifest)
            state.update(processing_status='succeeded',manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest))
            self.emit(state,'COMPLETE',node)
            record.update(execution='succeeded',output_dataset=node,manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest),files=files)
        except Exception as e:
            state.update(processing_status='failed',error_code='stage_failed');self.emit(state,'FAIL')
            record.update(execution='failed',error=type(e).__name__+':'+str(e)[:300])
            atomic_json(receipt,record);self.box.drain(attempts=1)
            raise
        atomic_json(receipt,record)
        self.history=[x for x in self.history if x['stage']!=name]+[record]
        atomic_json(self.run/'history.json',self.history);self.box.drain(attempts=1)
        return node

    def prompt_stage(self):
        self.vendor_stage('prompts')
        from nav_t2v.records import read_jsonl
        prompts=read_jsonl(self.work/'prompts.jsonl')
        if len(prompts)!=6 or any(r['status']!='ok' for r in prompts):
            raise ValueError('six_validated_prompts_required')

    def task_stage(self):
        from nav_t2v.records import read_jsonl, write_jsonl
        if self.c.get('task_environment_overrides'):
            rows, counts=configured_tasks(self.runtime, read_json(self.run/'taxonomy.json'),
                read_jsonl(self.work/'objects.jsonl'), self.c['task_environment_overrides'])
            write_jsonl(self.work/'tasks.jsonl', rows)
            atomic_json(self.work/'task_distribution.json', counts)
        else:
            self.vendor_stage('tasks')
        rows=read_jsonl(self.work/'tasks.jsonl')
        if len(rows)!=6 or rows[0]['task_id']!='going_forward':raise ValueError('six_task_contract_failed')
        for kind in ('going_forward','translation','bypassing_objects'):
            selected=[r for r in rows if r['task_id']==kind]
            if len(selected)!=2 or any(r['num_frames']!=(192 if kind=='bypassing_objects' else 124) for r in selected):
                raise ValueError('task_quota_or_frames_mismatch')
            if kind!='going_forward' and {r['motion_variant'] for r in selected}!={'left','right'}:
                raise ValueError('left_right_coverage_missing')

    def import_objects(self):
        origin=self.c['reuse_objects_from']
        old=self.root/'generation/runs'/str(uuid.UUID(origin['run_id']))
        receipt=read_json(old/'stages/objects.json')
        if receipt['execution']!='succeeded' or receipt['manifest_sha256']!=origin['manifest_sha256'] or sha256(old/'manifests/objects.json')!=origin['manifest_sha256']:
            raise ValueError('reuse_objects_manifest_changed')
        previous=read_json(old/'config.json')
        if previous['qwen']!=self.c['qwen'] or previous['source_csv_sha256']!=self.c['source_csv_sha256'] or sha256(old/'candidates.jsonl')!=sha256(self.run/'candidates.jsonl'):
            raise ValueError('reuse_objects_input_or_model_changed')
        check_files(old/'work', receipt['files'])
        for entry in receipt['files']:
            path=Path(entry['path'])
            if path.is_absolute() or '..' in path.parts:raise ValueError('unsafe_import_path')
            target=self.work/path;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha256(target)!=entry['sha256']:raise ValueError('import_would_overwrite_changed_result')
            if not target.exists():shutil.copy2(old/'work'/path,target)
        atomic_json(self.work/'object_import.json',dict(source_run_id=origin['run_id'],
            source_stage_run_id=receipt['run_id'],source_dataset=receipt['output_dataset'],
            manifest_sha256=receipt['manifest_sha256'],model_called=False))

    def text(self):
        if (self.run/'stages/prompts.json').exists() and read_json(self.run/'stages/prompts.json')['execution']=='succeeded':
            for n in ('objects','tasks','prompts'):check_files(self.work,read_json(self.run/'stages'/f'{n}.json')['files'])
            return
        imported=None
        if self.c.get('reuse_objects_from'):
            imported=self.stage('objects','objects_'+self.c['reuse_objects_from']['manifest_sha256'],self.import_objects)
        idle_gpus([self.c['qwen'].get('gpu',0)])
        with qwen_service(self.c['qwen'],self.run/'runtime/qwen-generation'):
            node=imported or self.stage('objects',self.source_node,lambda:self.vendor_stage('objects'))
            node=self.stage('tasks',node,self.task_stage)
            self.stage('prompts',node,self.prompt_stage)

    def videos(self):
        from nav_t2v.records import read_jsonl,write_jsonl
        # Freeze actual model hashes before the first generation request, not a placeholder.
        video=self.runtime['video'] | {'model_lock_sha256':sha256(self.c['minimax']['weights_manifest'])}
        frozen=self.run/'video-runtime.json'
        if frozen.exists() and read_json(frozen)!=video:raise ValueError('model_or_video_parameters_changed_requires_new_run')
        atomic_json(frozen,video)
        prompts=read_jsonl(self.work/'prompts.jsonl')
        if len(prompts)!=6 or any(r['status']!='ok' for r in prompts):raise ValueError('six_validated_prompts_required')
        def execute():
            rows=[]
            with minimax_service(self.c['minimax'],self.vendor,self.app,self.run/'runtime/minimax'):
                for i,p in enumerate(prompts):
                    row=safe_generate(p,video,self.work)
                    rows.append(row);write_jsonl(self.work/'videos.jsonl',rows)
                    print('generated',i+1,'/ 6',p['sample_id'],flush=True)
                    if i==0:
                        atomic_json(self.run/'first_sample_check.json',dict(sample_id=p['sample_id'],sha256=row['sha256'],file_check=row['file_check'],job_id=row['job_id']))
        node=self.stage('videos',read_json(self.run/'stages/prompts.json')['output_dataset'],execute)
        state=self.state('workflow',self.id,self.source_node)
        manifest=self.run/'generation_manifest.json'
        state.update(processing_status='succeeded',manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest))
        self.emit(state,'COMPLETE',node);self.box.drain(attempts=1)

    def freeze(self):
        from nav_t2v.records import read_jsonl
        prompts={p['sample_id']:p for p in read_jsonl(self.work/'prompts.jsonl')}
        videos=read_jsonl(self.work/'videos.jsonl')
        inputs=[]
        for v in videos:
            p=prompts[v['sample_id']]
            if v['status']!='completed' or sha256(v['output'])!=v['sha256']:raise ValueError('video_handoff_not_verified')
            provenance=dict(execution='succeeded',producer=VERSION,producer_run_id=self.id,
                object=p['spec']['object'],task=p['spec'],prompt_record=p,video_record=v,
                intended_motion=p['spec']['motion_description'],motion_ground_truth=None,
                code_sha256=self.code_hash,source_archive_sha256=ARCHIVE_SHA,
                model_weights=read_json(self.c['minimax']['weights_manifest']),
                runtime=read_json(self.run/'runtime/minimax/service.json'),
                source_csv_sha256=self.c['source_csv_sha256'],source_csv_uri=Path(self.c['source_csv']).as_uri())
            path=self.work/'provenance'/(v['generation_id']+'.json')
            atomic_json(path,provenance)
            inputs.append(dict(sample_id=v['sample_id'],kind='generated',path=v['output'],sha256=v['sha256'],
                instruction=p['result']['instruction_zh'],video_prompt=p['video_prompt'],generation_id=v['generation_id'],
                generation=provenance,rights_status='internal_review_only',
                sidecars=[dict(role='generation_record',path=str(path),sha256=sha256(path))]))
        if len(inputs)!=6:raise ValueError('six_outputs_required')
        payload=dict(schema_version=VERSION,producer_run_id=self.id,namespace=self.c['namespace'],
            inputs=sorted(inputs,key=lambda r:r['sample_id']),code_sha256=self.code_hash,
            stage_history=self.history,training_eligible=False,purpose='review',
            source_archive_sha256=ARCHIVE_SHA,code_manifest=self.code_files,files=inventory(self.work),work_root=str(self.work))
        path=self.run/'generation_manifest.json'
        from video2data.common.contracts.manifest import validate_manifest
        validate_manifest('generation',payload)
        if path.exists() and read_json(path)!=payload:raise ValueError('generation_manifest_is_immutable')
        atomic_json(path,payload)
        return path

    def curate(self):
        from video2data.video_curation.workflow import Workflow
        manifest=self.run/'generation_manifest.json';payload=read_json(manifest)
        check_files(self.work,payload['files'])
        config=copy.deepcopy(read_json(self.run/'curation_base_config.json'))
        config.update(root=str(self.root/'curation'),namespace=self.c['namespace'],inputs=payload['inputs'],gpu_enabled=True,
            upstream=dict(kind='nav_generation',run_id=self.id,namespace=self.c['namespace'],
                dataset_version='generated_'+sha256(manifest),manifest_path=str(manifest),manifest_sha256=sha256(manifest)))
        receipt=self.run/'curation.json'
        rid=read_json(receipt)['run_id'] if receipt.exists() else str(uuid.uuid4())
        atomic_json(receipt,dict(run_id=rid));atomic_json(self.run/'curation-config.json',config)
        result=Workflow(config,rid).execute()
        atomic_json(self.run/'curation-result.json',result)
        return result

    def verify(self):
        manifest=self.run/'generation_manifest.json';payload=read_json(manifest)
        check_files(self.work,payload['files'])
        outcomes=[]
        for h in read_json(self.run/'history.json'):
            got=query_run(self.c['lineage_endpoint'],h['run_id'])
            names=lambda k:[x['datasetVersionId']['name'] for x in got[k]]
            outcomes.append(got['state']=='COMPLETED' and h['input_dataset'] in names('inputDatasetVersions') and h['output_dataset'] in names('outputDatasetVersions'))
        from video2data.video_curation.workflow import verify,trace
        rid=read_json(self.run/'curation.json')['run_id'];report=verify(self.root/'curation',rid,live=True)
        linked=True
        history=read_json(self.root/'curation/runs'/rid/'stage_history.json')
        linked=history[0]['input_dataset']=='generated_'+sha256(manifest)
        for r in payload['inputs']:
            for index in (0,r['generation']['task']['num_frames']//2,r['generation']['task']['num_frames']-1):
                t=trace(self.root/'curation',rid,r['sample_id'],index)
                linked &= t['source_record']['generation_id']==r['generation_id'] and t['source_sha256']==r['sha256']
        pending=len(list((self.box.root/'pending').glob('*.json')))
        runtime_ok=True
        for row in payload['inputs']:
            record=row['generation']['video_record']
            paths=sorted(Path(record['quality_debug_dir']).glob('rank_*.json'))
            metrics=[read_json(p) for p in paths]
            runtime_ok &= len(metrics)==2 and metrics==record['runtime_metrics'] and all(
                m.get('actual_model_calls')==8 and m.get('requested_sigma_points')==9 and m.get('num_frames')==row['generation']['task']['num_frames'] for m in metrics)
        result=dict(generation_run_id=self.id,curation_run_id=rid,generation_count=len(payload['inputs']),
            generation_lineage=all(outcomes) and len(outcomes)==4 and pending==0,
            connected_lineage=linked,actual_eight_steps=runtime_ok,curation=report,pending_events=pending,training_eligible=False,
            complete=linked and len(outcomes)==4 and all(outcomes) and runtime_ok and pending==0 and report['full_plan_complete'])
        atomic_json(self.run/'verification.json',result)
        return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','text','generate','curate','run','resume','verify','replay-lineage'])
    p.add_argument('--config',required=True);p.add_argument('--run-id')
    args=p.parse_args();config=read_json(args.config)
    rid=args.run_id
    if rid is None and args.action not in {'prepare','run'}:
        rid=read_json(Path(config['root'])/'latest_generation.json')['run_id']
    worker=Generation(config,rid)
    with locked(worker.run/'run.lock'):
        worker.prepare()
        if args.action in {'text','run','resume'}:worker.text()
        if args.action in {'generate','run','resume'}:worker.videos()
        if args.action in {'curate','run','resume'}:worker.curate()
        if args.action in {'verify','run','resume'}:print(json.dumps(worker.verify(),ensure_ascii=False,indent=2))
        if args.action=='replay-lineage':worker.box.drain(attempts=1)
        print(json.dumps(dict(run_id=worker.id,action=args.action),ensure_ascii=False))


if __name__=='__main__':main()

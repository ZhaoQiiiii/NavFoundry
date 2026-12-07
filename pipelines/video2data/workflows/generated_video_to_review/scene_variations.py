"""普通环境质量对照：H3底片 → ref2av变化预览 → 取首帧 → i2av → 独立Caption。

保留每一步的真实任务号及回执。成功结果按哈希复用，未知提交不重复发送。
这里不调用图像生成工具，也不继承轨迹、目标框或训练准入。
"""
import argparse
import getpass
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from video2data.common.storage.local import atomic_json, read_json, sha256, locked
from video2data.common.inference import SharedModelClient
from video2data.nav_generation.maas_v2v import MotionLab, validate_seed
from video2data.tasks.annotation.vlm_caption.scene_caption import caption_video
from .r2v_quality import run as run_final, probe


def extract_frame(video, output, at=0):
    if not Path(output).exists():
        subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-ss',str(at),'-i',str(video),
            '-frames:v','1','-update','1',str(output)],check=True)


def video_job(client, folder, parameters, images=None):
    """服务端有已知任务号就只查原任务，不启动第二份。"""
    if 'seed' in parameters: validate_seed(parameters['seed'])
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    p = folder/'record.json'; record = read_json(p) if p.exists() else {'status':'prepared'}
    if record.get('parameters') and record['parameters'] != parameters:
        raise ValueError('stage_parameters_changed_create_new_stage')
    for previous in record.get('input_files', []):
        if sha256(Path(previous['path'])) != previous['sha256']:
            raise ValueError('stage_reference_changed')
    if record['status']=='complete':
        if sha256(folder/'output.mp4') != record['output_sha256']: raise ValueError('stage_output_changed')
        return record
    if record['status'] in {'failed','submission_unknown'}: raise RuntimeError('stage_not_safe_to_resubmit')
    if not record.get('job_id'):
        until = time.monotonic()+600
        while client.json('/api/health?model='+parameters['model']).get('busy'):
            if time.monotonic()>until: raise TimeoutError('shared_service_busy')
            time.sleep(2)
        if images and not record.get('input_assets'):
            record['input_assets']=[client.upload_image(x)['id'] for x in images]
            record['input_files']=[{'path':str(x),'sha256':sha256(x)} for x in images]
            atomic_json(p,record)
        record.update(status='submission_unknown',started_at=time.time(),parameters=parameters)
        atomic_json(p,record)
        answer = client.generate_references(record['input_assets'],**parameters) if images else client.generate_text(**parameters)
        atomic_json(folder/'submit_receipt.json',answer)
        record.update(job_id=answer['id'],status=answer['status']); atomic_json(p,record)
    deadline=time.monotonic()+1800
    while True:
        answer=client.job(record['job_id']); atomic_json(folder/'server_result.json',answer)
        record.update(status=answer['status'],last_checked_at=time.time()); atomic_json(p,record)
        if answer['status']=='failed': raise RuntimeError('stage_generation_failed')
        if answer['status']=='complete':
            expected='ref2av' if images else 't2av'
            if answer['parameters'].get('task')!=expected: raise ValueError('wrong_stage_task')
            for k,v in parameters.items():
                if answer['parameters'].get(k)!=v: raise ValueError('stage_parameter_mismatch:'+k)
            client.download(answer['video'],folder/'output.mp4')
            record.update(status='complete',completed_at=time.time(),output_sha256=sha256(folder/'output.mp4'),
                output_probe=probe(folder/'output.mp4'),result=answer.get('result'),
                elapsed_seconds=time.time()-record['started_at'])
            atomic_json(p,record); return record
        if time.monotonic()>deadline: raise TimeoutError('known_stage_job_still_running')
        time.sleep(1)


def run(profile_path):
    profile=read_json(profile_path); top=Path(profile['root']).resolve(); top.mkdir(parents=True,exist_ok=True)
    state=top/'controller.json'; root=top/'run'; root.mkdir(exist_ok=True)
    with locked(top/'.controller.lock'):
        account=os.environ.get('R2V_MAAS_USER') or input('MaaS account: ')
        password=os.environ.get('R2V_MAAS_PASSWORD') or getpass.getpass('MaaS password: ')
        client=MotionLab(**profile['service'],username=account,password=password); client.login()
        gateway=SharedModelClient(profile['caption']); gateway.session.verify=profile['caption_ca_file']
        futures=[]; pool=ThreadPoolExecutor(max_workers=2)
        try:
            atomic_json(state,{'status':'preparing_base_clips','pid':os.getpid(),'started_at':time.time()})
            cases=[]
            for source in profile['sources']:
                folder=top/'bases'/source['id']
                video_job(client,folder,{**profile['generation'],'num_frames':73,'seed':source['seed'],'prompt':source['prompt']})
                extract_frame(folder/'output.mp4',folder/'first.png')
                extract_frame(folder/'output.mp4',folder/'middle.png',1.5)
            for i,variation in enumerate(profile['variations']):
                source=next(s for s in profile['sources'] if s['id']==variation['source_id'])
                base=top/'bases'/source['id']; edit=top/'edits'/variation['id']; edit.mkdir(parents=True,exist_ok=True)
                video=base/'output.mp4'; first=base/'first.png'; edited=edit/'first.png'
                cases.append({**variation,'generation_mode':'i2av','reference':str(video),
                    'conditioning_image':str(edited),'source_before_edit':str(first),
                    'source_before_edit_sha256':sha256(first),'source_frame_index':0,'original_source_pts_s':0,
                    'source_record':{'path':str(video),'source_sha256':sha256(video),'reference_sha256':sha256(video),
                        'note':'MiniMax文生的普通环境底片；不来自原军事/游戏目标素材；没有轨迹或目标框。'},
                    'source_label':source['label'],'repeat_of':None,
                    'image_edit':{'method':'MiniMax-H3 ref2av preview then first-frame extraction',
                        'prompt':variation['edit_prompt'],'preview':str(edit/'output.mp4'),
                        'server_receipt':str(edit/'server_result.json')},
                    **profile['generation'],'seed':profile['generation']['seed']+i,
                    'prompt':profile['continuation_prompt'],'prompt_zh':'保持改后首帧的场景、材质和天气，固定相机，只有自然环境的轻微运动。'})
            config={k:profile[k] for k in ['service','purpose','limits','title','model_note','comparison_note']}
            config.update(root=str(root),cases=cases,poll_seconds=1,max_job_wait_seconds=1800)
            plan_path=top/'experiment.json'
            if plan_path.exists() and read_json(plan_path)!=config: raise ValueError('frozen_scene_plan_changed')
            atomic_json(plan_path,config); atomic_json(root/'plan.json',config)
            from video2data.web.backend.r2v_quality import publish
            publish(root,profile['public_output'])
            snapshot=root/'code_snapshot'; snapshot.mkdir(exist_ok=True)
            import inspect
            from . import r2v_quality
            from video2data.tasks.evaluation.dataset_statistics import r2v_quality as evaluation
            from video2data.tasks.annotation.vlm_caption import scene_caption
            for name,module in [('workflow',r2v_quality),('evaluation',evaluation),('scene_caption',scene_caption)]:
                target=snapshot/(name+'.py'); source=Path(inspect.getfile(module))
                if not target.exists():target.write_bytes(source.read_bytes())
            for case in cases:
                atomic_json(state,{'status':'running','pid':os.getpid(),'case':case['id'],
                    'completed_videos':sum((root/'cases'/c['id']/'output.mp4').exists() for c in cases),
                    'completed_captions':sum((root/'cases'/c['id']/'caption/caption.json').exists() for c in cases)})
                edit=top/'edits'/case['id']; base=top/'bases'/case['source_id']
                video_job(client,edit,{**profile['generation'],'num_frames':22,'seed':case['seed'],
                    'prompt':case['edit_prompt']},images=[base/'first.png',base/'middle.png'])
                extract_frame(edit/'output.mp4',edit/'first.png')
                # 原工作流只负责最终i2av，仍复用它的身份校验、收据和恢复规则。
                run_final(plan_path,{case['id']})
                output=root/'cases'/case['id']/'output.mp4'
                futures.append((case['id'],pool.submit(caption_video,output,output.parent/'caption',gateway)))
                publish(root,profile['public_output'])
            failures=[]
            for cid,future in futures:
                try:future.result()
                except Exception as exc:failures.append({'case_id':cid,'error':type(exc).__name__+': '+str(exc)[:160]})
            atomic_json(root/'caption_receipts.json',gateway.receipts)
            publish(root,profile['public_output'])
            atomic_json(state,{'status':'generation_and_caption_returned' if not failures else 'caption_needs_attention',
                'completed_videos':sum((root/'cases'/c['id']/'output.mp4').exists() for c in cases),
                'completed_captions':sum((root/'cases'/c['id']/'caption/caption.json').exists() for c in cases),
                'total':len(cases),'caption_failures':failures,'updated_at':time.time()})
        except Exception as exc:
            atomic_json(state,{'status':'needs_attention','error':type(exc).__name__+': '+str(exc)[:160],
                'updated_at':time.time()}); raise
        finally:pool.shutdown(wait=True)


def _direct_plan(profile, top):
    """将完整 ref2av 成片与本地效果交给既有复核流程，不再二次 i2av。"""
    cases = []
    for number, variation in enumerate(profile['variations']):
        source = next(s for s in profile['sources'] if s['id'] == variation['source_id'])
        base = top / 'bases' / source['id']
        video = base / 'output.mp4'
        local = variation['category'] == 'imaging'
        cases.append({**variation, **profile['generation'],
            'seed': profile['generation']['seed'] + number,
            'generation_mode': 'postprocess' if local else 'ref2av',
            'reference': str(video), 'reference_images': [] if local else
                [str(base/'first.png'), str(base/'middle.png')],
            'source_record': {'path':str(video), 'source_sha256':sha256(video),
                'reference_sha256':sha256(video), 'note':source['note']},
            'source_label':source['label'], 'repeat_of':None,
            'prompt':variation['prompt'], 'prompt_zh':variation['prompt_zh'],
            'edit_prompt_zh':variation['prompt_zh']})
    return {k:profile[k] for k in ['service','purpose','limits','title','model_note','comparison_note']} | {
        'root':str(top/'run'), 'namespace':profile.get('namespace','GameArt50'),
        'output_mode':'direct_reference', 'require_caption':True,
        'poll_seconds':1, 'max_job_wait_seconds':1800, 'cases':cases}


def caption_with_history(video, folder, gateway):
    """失败请求单独保留；仅将成功回答发布为当前 Caption，不重跑视频。"""
    folder = Path(folder)
    canonical = folder / 'caption'
    if (canonical/'caption.json').exists():
        return caption_video(video, canonical, gateway, purpose='game_art')
    existing = sorted(folder.glob('caption_attempt_*'))
    failures = []
    # 每次启动最多补两次；已经返回成功但发布中断时先复用。
    for attempt in existing:
        if (attempt/'caption.json').exists():
            result = caption_video(video, attempt, gateway, purpose='game_art')
            canonical.mkdir(exist_ok=True)
            for item in attempt.iterdir():
                if item.is_file(): shutil.copy2(item, canonical/item.name)
            return result
    for number in range(len(existing)+1, len(existing)+3):
        attempt = folder / f'caption_attempt_{number:03d}'
        try:
            result = caption_video(video, attempt, gateway, purpose='game_art')
            canonical.mkdir(exist_ok=True)
            for item in attempt.iterdir():
                if item.is_file(): shutil.copy2(item, canonical/item.name)
            atomic_json(folder/'caption_status.json', {'status':'complete', 'attempt':attempt.name,
                                                       'previous_failures':failures})
            return result
        except Exception as exc:
            failure = {'attempt':attempt.name, 'error':type(exc).__name__+': '+str(exc)[:250]}
            failures.append(failure)
            atomic_json(attempt/'failure.json', failure)
            time.sleep(2)
    atomic_json(folder/'caption_status.json', {'status':'failed', 'failures':failures})
    raise RuntimeError('caption_failed_video_preserved')


def run_direct(profile_path, stage='all', selected=None):
    """独立游戏美术素材：底片 → 两张参考帧 → 完整视频或本地效果 → Caption。

    单步入口共享冻结计划与任务收据。参考图提供主体外观，不声明原动作被保留。
    """
    from video2data.common.storage.local import digest
    from video2data.web.backend.r2v_quality import publish
    from .r2v_quality import index
    from video2data.tasks.evaluation.dataset_statistics import r2v_quality as evaluation
    import inspect

    profile = read_json(profile_path)
    top = Path(profile['root']).resolve(); top.mkdir(parents=True,exist_ok=True)
    root = top/'run'; root.mkdir(exist_ok=True)
    frozen_profile = top/'profile_frozen.json'
    if frozen_profile.exists() and digest(read_json(frozen_profile)) != digest(profile):
        raise ValueError('game_art_profile_changed_create_new_batch')
    atomic_json(frozen_profile,profile)
    state = top/'controller.json'
    with locked(top/'.controller.lock'):
        client = None
        if stage in {'bases','generate','all'}:
            account = os.environ.get('R2V_MAAS_USER') or input('MaaS account: ')
            password = os.environ.get('R2V_MAAS_PASSWORD') or getpass.getpass('MaaS password: ')
            client = MotionLab(**profile['service'],username=account,password=password); client.login()
            atomic_json(top/'model_catalog.json',client.json('/api/models'))
        try:
            atomic_json(state,{'status':'running','stage':stage,'pid':os.getpid(),'started_at':time.time()})
            if stage in {'bases','all'}:
                for source in profile['sources']:
                    folder = top/'bases'/source['id']
                    video_job(client,folder,{**profile['generation'],'seed':source['seed'],'prompt':source['prompt']})
                    extract_frame(folder/'output.mp4',folder/'first.png')
                    extract_frame(folder/'output.mp4',folder/'middle.png',1.5)
            if not all((top/'bases'/s['id']/'output.mp4').exists() for s in profile['sources']):
                raise ValueError('game_art_bases_not_ready_run_bases_first')
            plan = _direct_plan(profile,top); plan_path = top/'experiment.json'
            if plan_path.exists() and digest(read_json(plan_path)) != digest(plan):
                raise ValueError('game_art_plan_changed')
            atomic_json(plan_path,plan); atomic_json(root/'plan.json',plan)
            snapshot = root/'code_snapshot'; snapshot.mkdir(exist_ok=True)
            from . import r2v_quality
            from video2data.tasks.processing.standardize import video_effect
            from video2data.tasks.annotation.vlm_caption import scene_caption
            for name,module in [('scene_workflow',__import__(__name__,fromlist=['x'])),
                ('workflow',r2v_quality),('evaluation',evaluation),('video_effect',video_effect),
                ('scene_caption',scene_caption)]:
                destination=snapshot/(name+'.py'); content=Path(inspect.getfile(module)).read_bytes()
                if destination.exists() and destination.read_bytes()!=content:
                    raise ValueError('executed_code_changed_use_new_batch:'+name)
                if not destination.exists(): destination.write_bytes(content)
            index(root,plan); publish(root,profile['public_output'])
            gateway = None
            if stage in {'all','caption'}:
                gateway=SharedModelClient(profile['caption']); gateway.session.verify=profile['caption_ca_file']
            futures=[]; failures=[]
            with ThreadPoolExecutor(max_workers=2) as pool:
                for case in plan['cases']:
                    if selected and case['id'] not in selected: continue
                    folder=root/'cases'/case['id']
                    if stage in {'all','generate'}:
                        atomic_json(state,{'status':'running','stage':'generate','case':case['id'],
                                          'pid':os.getpid(),'updated_at':time.time()})
                        run_final(plan_path,{case['id']},client=client)
                        publish(root,profile['public_output'])
                    if stage in {'all','caption'} and (folder/'output.mp4').exists():
                        futures.append((case['id'],pool.submit(caption_with_history,folder/'output.mp4',folder,gateway)))
                for cid,future in futures:
                    try: future.result()
                    except Exception as exc: failures.append({'case_id':cid,'error':str(exc)})
                    publish(root,profile['public_output'])
            if gateway: atomic_json(root/f'caption_receipts_{time.time_ns()}.json',gateway.receipts)
            result=index(root,plan); publish(root,profile['public_output'])
            atomic_json(state,{'status':'stage_complete' if not failures else 'needs_attention',
                'stage':stage,'completed_videos':result['counts'].get('complete',0),'total':len(plan['cases']),
                'completed_captions':sum((root/'cases'/c['id']/'caption/caption.json').exists() for c in plan['cases']),
                'caption_failures':failures,'updated_at':time.time()})
            if failures: raise RuntimeError('caption_failures_preserved')
        except Exception as exc:
            atomic_json(state,{'status':'needs_attention','stage':stage,'error':type(exc).__name__+': '+str(exc)[:250],
                              'updated_at':time.time()})
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--profile',required=True)
    p.add_argument('--stage',choices=['all','bases','generate','caption','publish'],default='all')
    p.add_argument('--case',action='append')
    args=p.parse_args()
    if read_json(args.profile).get('output_mode')=='direct_reference':
        run_direct(args.profile,args.stage,set(args.case or []))
    else:
        if args.stage!='all' or args.case: raise ValueError('legacy_scene_profile_uses_full_workflow')
        run(args.profile)

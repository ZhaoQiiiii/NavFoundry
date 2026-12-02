"""同一参考视频的画面生成质量对照。运行结果不授予训练准入。

run/resume 在本批锁下执行，已获得任务 ID 时只查询，不重复生成。
提交后断线不能确定服务端是否收到了请求，保留 submission_unknown
供查证；绝不为了续跑自动再提交一次收费任务。
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

from common.storage.local import atomic_json, digest, read_json, sha256, locked
from drone_pipeline.nav_generation.maas_v2v import MotionLab, MaasError, validate_seed, reference_parameter_adjustments


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames',
        '-of', 'json', str(path)], text=True))


def index(root, config):
    rows = []
    for case in config['cases']:
        path = root / 'cases' / case['id'] / 'record.json'
        record = read_json(path) if path.exists() else {'status': 'not_started'}
        rows.append({'case': case, **record})
    result = {'schema': 'r2v-quality-v1', 'updated_at': time.time(),
              'purpose': config['purpose'], 'total': len(rows),
              'counts': dict(Counter(x['status'] for x in rows)),
              'training_eligible': False, 'rows': rows}
    atomic_json(root / 'index.json', result)
    return result


def run(config_path, selected=None, client=None, on_update=None):
    config = read_json(config_path)
    root = Path(config['root']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / 'plan.json'
    if frozen.exists() and digest(read_json(frozen)) != digest(config):
        raise ValueError('plan_changed_create_a_new_run')
    atomic_json(frozen, config)
    service = config['service']
    remote_needed = any(c.get('generation_mode') != 'postprocess' and
                        (not selected or c['id'] in selected) for c in config['cases'])
    if remote_needed:
        if client is None:
            username = os.environ.get('R2V_MAAS_USER') or input('MaaS account: ')
            password = os.environ.get('R2V_MAAS_PASSWORD') or getpass.getpass('MaaS password: ')
            client = MotionLab(service['origin'], service['login_origin'], service['preview_port'],
                               service['ca_file'], username, password)
            client.login()
        atomic_json(root/'model_catalog.json', client.json('/api/models'))
    with locked(root / '.batch.lock'):
        from drone_pipeline.tasks.evaluation.dataset_statistics.r2v_quality import selected_cases
        active_cases, selection_change = selected_cases(root, config)
        atomic_json(root/'execution.json', {'status': 'running', 'pid': os.getpid(),
                    'started_at': time.time(), 'concurrency': 1, 'plan_sha256': digest(config)})
        for case in active_cases:
            if selected and case['id'] not in selected:
                continue
            validate_seed(case['seed'])
            folder = root / 'cases' / case['id']
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/'record.json'
            source = Path(case['reference'])
            mode = case.get('generation_mode', 'regenerate')
            image_mode = mode == 'i2av'
            reference_mode = mode == 'ref2av'
            reference_images = [Path(p) for p in case.get('reference_images', [])] if reference_mode else []
            if reference_mode and not 2 <= len(reference_images) <= 9:
                raise ValueError('reference_generation_requires_2_to_9_images')
            image_path = Path(case['conditioning_image']) if image_mode else None
            image_hash = sha256(image_path) if image_mode else None
            identity = {'case': case, 'source_sha256': sha256(source),
                               'service': service,
                               'adapter_sha256': sha256(Path(__file__).parents[2]/'nav_generation/maas_v2v.py')}
            if image_mode:
                identity['conditioning_image_sha256'] = image_hash
            if reference_mode:
                identity['reference_image_sha256'] = [sha256(p) for p in reference_images]
            if mode == 'postprocess':
                from drone_pipeline.tasks.processing.standardize import video_effect
                identity['effect_operator_sha256'] = sha256(Path(video_effect.__file__))
            expected = digest(identity)
            parameter_keys = ('prompt','width','height','fps','seed') + (('model','num_frames','steps') if image_mode or reference_mode else ())
            record = read_json(path) if path.exists() else {
                'status': 'prepared', 'input_sha256': sha256(source), 'identity_sha256': expected,
                'started_at': time.time(), 'source_record': case['source_record'],
                'requested_parameters': {k:case[k] for k in parameter_keys},
                'original_pose_labels_transferred': False, 'training_eligible': False}
            if image_mode:
                record.update(conditioning_image_sha256=image_hash,
                              actual_input_kind='single_image', original_motion_supplied=False)
            if reference_mode:
                record.update(reference_image_sha256=identity['reference_image_sha256'],
                              actual_input_kind='reference_images', original_motion_supplied=False)
            if record['identity_sha256'] != expected:
                raise ValueError('case_identity_changed_do_not_reuse_result')
            if record['status'] == 'complete' and record.get('output_sha256'):
                if sha256(folder/'output.mp4') != record['output_sha256']:
                    raise ValueError('completed_output_hash_changed')
                continue
            if record['status'] in {'failed', 'submission_unknown'}:
                continue
            try:
                if mode == 'postprocess':
                    from drone_pipeline.tasks.processing.standardize.video_effect import apply_video_effect
                    effect = apply_video_effect(source, folder, case['effect'], case['seed'])
                    record.update(status='complete', job_id='local_' + effect['identity_sha256'][:24],
                        actual_input_kind='video_postprocess', original_motion_supplied=True,
                        actual_parameters=effect['parameters'], output_sha256=effect['output_sha256'],
                        output_probe=effect['output_probe'], completed_at=effect['completed_at'],
                        elapsed_seconds=effect['elapsed_seconds'],
                        service_result={'model':'FFmpeg', 'task':'postprocess',
                                        'processing_time_s':effect['elapsed_seconds']})
                    atomic_json(folder/'server_result.json', {'id':record['job_id'], 'status':'complete',
                        'parameters':effect['parameters'], 'local_processing':True,
                        'ffmpeg_version':effect['ffmpeg_version'], 'source_sha256':effect['source_sha256']})
                    atomic_json(path, record)
                    index(root, config)
                    if on_update: on_update()
                    continue
                if reference_mode and not record.get('input_assets'):
                    stamp = time.monotonic()
                    uploads = [client.upload_image(p) for p in reference_images]
                    record.update(input_assets=[u['id'] for u in uploads],
                                  upload_seconds=time.monotonic()-stamp, status='uploaded')
                    atomic_json(folder/'upload_receipt.json', uploads)
                    atomic_json(path, record)
                if not reference_mode and not record.get('input_asset'):
                    stamp = time.monotonic()
                    uploaded = client.upload_image(image_path) if image_mode else client.upload_video(source)
                    record.update(input_asset=uploaded['id'], upload_seconds=time.monotonic()-stamp,
                                  status='uploaded')
                    atomic_json(folder/'upload_receipt.json', uploaded)
                    atomic_json(path, record)
                if not record.get('job_id'):
                    # Persist intent before the POST. Crash/timeout after acceptance
                    # must never turn into an automatic duplicate generation.
                    record.update(status='submission_unknown', submitted_at=time.time())
                    atomic_json(path, record)
                    if reference_mode:
                        answer = client.generate_references(record['input_assets'], **record['requested_parameters'])
                    else:
                        submit = client.generate_image if image_mode else client.enhance
                        answer = submit(record['input_asset'], **record['requested_parameters'])
                    if not answer.get('id'):
                        raise RuntimeError('submission_returned_no_job_id')
                    record.update(job_id=answer['id'], status=answer.get('status','queued'))
                    atomic_json(folder/'submit_receipt.json', answer)
                    atomic_json(path, record)
                index(root, config)
                if on_update: on_update()
                print(json.dumps({'case':case['id'],'status':record['status'],'job_id':record['job_id']}),flush=True)
                poll_start = time.monotonic()
                while True:
                    answer = client.job(record['job_id'])
                    atomic_json(folder/'server_result.json', answer)
                    record.update(status='validating' if answer['status']=='complete' else answer['status'], last_checked_at=time.time(),
                                  service_error=answer.get('error'),
                                  actual_parameters=answer.get('parameters'),
                                  service_timing={k:answer.get(k) for k in ['request_seconds','total_seconds']},
                                  service_result=answer.get('result'))
                    if answer['status'] == 'complete':
                        if image_mode and (answer.get('parameters',{}).get('task') != 'i2av' or
                                           answer.get('parameters',{}).get('model') != case['model']):
                            raise RuntimeError('returned_image_task_or_model_mismatch')
                        if reference_mode:
                            if answer.get('parameters',{}).get('task') != 'ref2av':
                                raise RuntimeError('returned_reference_task_mismatch')
                            record['parameter_adjustments'] = reference_parameter_adjustments(
                                record['requested_parameters'], answer.get('parameters',{}))
                            if answer.get('input_assets') != record['input_assets']:
                                raise RuntimeError('returned_reference_assets_mismatch')
                        if not answer.get('video'):
                            raise RuntimeError('complete_job_has_no_video')
                        record['status'] = 'downloading'
                        atomic_json(path, record)
                        client.download(answer['video'], folder/'output.mp4')
                        facts = probe(folder/'output.mp4')
                        if not any(s.get('codec_type')=='video' and int(s.get('nb_read_frames','0'))>0 for s in facts['streams']):
                            raise RuntimeError('generated_video_has_no_decodable_frames')
                        record.update(status='complete', output_sha256=sha256(folder/'output.mp4'), output_probe=facts,
                                      completed_at=time.time(), elapsed_seconds=time.time()-record['started_at'])
                    atomic_json(path, record)
                    index(root, config)
                    if on_update: on_update()
                    if answer['status'] in {'complete','failed'}:
                        print(json.dumps({'case':case['id'],'status':record['status'],
                                          'elapsed_seconds':record.get('elapsed_seconds'),
                                          'error':record.get('service_error')},ensure_ascii=False),flush=True)
                        break
                    if time.monotonic()-poll_start > config.get('max_job_wait_seconds',3600):
                        raise TimeoutError('job_still_running_resume_by_job_id')
                    time.sleep(config.get('poll_seconds',10))
            except Exception as exc:
                # A definite rejected POST is failed. An uncertain submission
                # stays unknown and a known server job remains resumable.
                if isinstance(exc, MaasError) and 400 <= exc.status < 500 and not record.get('job_id'):
                    record['status'] = 'failed'
                elif record['status'] != 'submission_unknown' and not record.get('job_id'):
                    record['status'] = 'failed'
                record['client_error'] = type(exc).__name__ + ': ' + str(exc)[:700]
                atomic_json(path, record)
                index(root, config)
                if on_update: on_update()
                atomic_json(root/'execution.json', {'status':'needs_attention','case':case['id'],
                    'updated_at':time.time(),'error':record['client_error']})
                raise
        result = index(root, config)
        terminal = sum(result['counts'].get(k,0) for k in ('complete','failed'))
        atomic_json(root/'execution.json', {'status':'returned' if terminal==len(config['cases']) else
                    'selected_returned' if terminal==len(active_cases) else 'partial',
                    'updated_at':time.time(),'counts':result['counts'],'total':len(config['cases']),
                    'not_executed_case_ids':selection_change.get('not_submitted_case_ids',[])})


def automate(config_path, public, selected=None):
    """一次启动生成/后处理、基础质检与发布。视觉验收继续单列。"""
    import inspect
    import shutil
    from web.backend.r2v_quality import publish
    from drone_pipeline.tasks.evaluation.dataset_statistics.r2v_quality import assess
    from drone_pipeline.tasks.processing.standardize import video_effect
    config=read_json(config_path);root=Path(config['root']);root.mkdir(parents=True,exist_ok=True)
    snapshot=root/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for source in [Path(__file__),Path(inspect.getfile(MotionLab)),Path(inspect.getfile(video_effect))]:
        target=snapshot/source.name
        if target.exists() and sha256(target)!=sha256(source):raise ValueError('automation_code_changed_use_new_batch')
        if not target.exists():shutil.copy2(source,target)
    def refresh():publish(root,public)
    try:
        run(config_path,selected,on_update=refresh)
        assess(root)
    finally:
        refresh()
    result=index(root,config)
    atomic_json(root/'automation_result.json',{'status':'returned' if result['counts'].get('complete',0)==result['total'] else 'incomplete',
        'counts':result['counts'],'total':result['total'],'visual_acceptance':'pending_review','training_eligible':False})
    if result['counts'].get('complete',0)!=result['total']:raise RuntimeError('automation_incomplete_check_records')
    return result


def main():
    parser = argparse.ArgumentParser(description='R2V画面质量对照：真实任务、原始收据、可恢复')
    parser.add_argument('action', choices=['run','resume','status','auto'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--case',action='append')
    parser.add_argument('--public')
    args = parser.parse_args()
    if args.action == 'status':
        config=read_json(args.config)
        result=index(Path(config['root']),config)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))
    elif args.action=='auto':
        if not args.public:parser.error('--public is required for auto')
        automate(args.config,args.public,set(args.case or []))
    else:
        run(args.config,set(args.case or []))


if __name__ == '__main__':
    main()

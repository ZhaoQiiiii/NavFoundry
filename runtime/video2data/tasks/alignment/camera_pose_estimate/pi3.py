"""Pi3/Pi3X 适配：把每个连续分析范围送入已配置的轨迹服务。

职责是校验模型配置、提交原视频范围、规范返回值并恢复源帧对应。
服务进程与 GPU 管理由 deploy/models/pi3_runtime.py 负责，模型算法不是在本文件重写。
已有来源轨迹的样本按适用性处理；不能用示意点补齐失败的估计。
"""
import io
import os
import time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import requests
from scipy.spatial.transform import Rotation
from video2data.common.storage.local import atomic_bytes, atomic_json, sha256
from .shared import units, unit_id, unit_reference, inference_video, segment_cache, restore_part, save_part

AXES=np.array([[0,0,1],[-1,0,0],[0,-1,0]],dtype=float)

def validate_config(model):
    url=urlsplit(model['endpoint'])
    if url.scheme!='http' or url.hostname not in {'127.0.0.1','localhost','::1'} or url.username or url.password or url.query or url.fragment:
        raise ValueError('pi3_requires_explicit_loopback_service')
    if model.get('protocol') not in {'demo_worker','pi3x_reconstruct'}:
        raise ValueError('pi3_protocol_unknown')
    if not model.get('revision') or not model.get('weights_manifest'):
        raise ValueError('pi3_version_and_weights_lock_required')
    if model['protocol']=='demo_worker' and model.get('scale_source','none')!='none':
        raise ValueError('pi3_uncalibrated_scale_source')
    return model

def normalize(payload, protocol, frame_count):
    """Never infer evenly spaced indexes from an output count."""
    intrinsics=None
    if protocol=='demo_worker':
        if payload.get('status')!='ok':raise ValueError('pi3_worker_response_failed')
        result=payload['result']
        if result.get('scale_source') not in {'none','native'}:raise ValueError('pi3_unexpected_scale_source')
        traj=result['trajectory_native']
        if traj.get('coord_frame')!='relative_to_first_frame_forward_left_up':raise ValueError('pi3_coordinate_unknown')
        records=traj['poses']
        indexes=np.asarray([r['frame_index'] for r in records])
        c2w=np.tile(np.eye(4),(len(records),1,1))
        for i,row in enumerate(records):
            e=row['euler_angles'];p=row['position']
            flu=Rotation.from_euler('ZYX',[e['yaw'],e['pitch'],e['roll']],degrees=True).as_matrix()
            c2w[i,:3,:3]=AXES.T@flu@AXES
            c2w[i,:3,3]=AXES.T@np.array([p['x'],p['y'],p['z']])
        scale=dict(source='none',policy='native_scale_no_multiplier')
    else:
        if payload.get('coordinate_convention')!='OpenCV camera-to-world':raise ValueError('pi3_coordinate_unknown')
        c2w=np.asarray(payload['camera_poses'],dtype=float)
        if 'frame_indices' not in payload:raise ValueError('pi3_explicit_frame_indices_required')
        indexes=np.asarray(payload['frame_indices'])
        if payload.get('intrinsics') is not None:intrinsics=np.asarray(payload['intrinsics'],dtype=float)
        scale=dict(metric_scale=payload.get('metric_scale'),policy='server_native_no_second_multiplier')
    n=len(indexes)
    if not n or c2w.shape!=(n,4,4) or not np.isfinite(c2w).all():raise ValueError('pi3_pose_shape_invalid')
    if not np.issubdtype(indexes.dtype,np.integer) or (indexes<0).any() or (indexes>=frame_count).any() or (np.diff(indexes)<=0).any():raise ValueError('pi3_frame_index_invalid')
    r=c2w[:,:3,:3]
    if not np.allclose(r@r.transpose(0,2,1),np.eye(3),atol=.005) or not np.allclose(np.linalg.det(r),1,atol=.005) or not np.allclose(c2w[:,3],[0,0,0,1]):raise ValueError('pi3_pose_matrix_invalid')
    if intrinsics is not None and (intrinsics.shape!=(n,4) or not np.isfinite(intrinsics).all() or (intrinsics[:,:2]<=0).any()):raise ValueError('pi3_intrinsics_invalid')
    return c2w,indexes,intrinsics,scale

def pi3_pose(source, segments, qc, segment_dir, folder, config):
    if source['kind']=='spatialvid':return dict(execution='not_applicable',reason='preserve_source_pose',model_called=False)
    if not qc.get('readable'):return dict(execution='blocked',reason='video_not_readable',model_called=False)
    if not config['gpu_enabled']:return dict(execution='blocked',reason='gpu_deferred_by_user',model_called=False,shots=[])
    model=validate_config(config['pi3'])
    shots=[];session=requests.Session();session.trust_env=False
    for window in units(segments):
        key=unit_id(window);out=Path(folder)/key;out.mkdir(parents=True,exist_ok=True)
        cache=segment_cache(folder,source,window,model,'pi3')
        saved=restore_part(cache,out)
        if saved is not None:shots.append(saved);continue
        called=False;started=time.monotonic()
        try:
            with inference_video(source,window,qc,segment_dir,out) as video:
                headers={}
                if model.get('api_key_env'):
                    token=os.environ.get(model['api_key_env'])
                    if not token:raise ValueError('pi3_api_key_environment_missing')
                    headers['Authorization']='Bearer '+token
                request=dict(source_sha256=source['sha256'],input_sha256=sha256(video),source_frame_range=[window['start_frame'],window['end_frame_exclusive']],protocol=model['protocol'],model=model)
                atomic_json(out/'request.json',request)
                called=True
                if model['protocol']=='demo_worker':
                    response=session.post(model['endpoint'],json=dict(video_path=str(video),job_stem=key,scale_source='none'),headers=headers,timeout=model.get('timeout_seconds',300),allow_redirects=False)
                else:
                    if model.get('transport') == 'local_path':
                        response=session.post(model['endpoint'],json={'video_path':str(video.resolve())},headers=headers,timeout=model.get('timeout_seconds',300),allow_redirects=False)
                    else:
                        with video.open('rb') as media:
                            response=session.post(model['endpoint'],files={'video':(video.name,media,'video/mp4')},headers=headers,timeout=model.get('timeout_seconds',300),allow_redirects=False)
                if response.status_code!=200:raise ValueError('pi3_http_request_failed')
                raw=response.json();atomic_json(out/'response.json',raw)
                if model.get('managed_service') and model['protocol']=='pi3x_reconstruct':
                    if raw.get('model')!='Pi3X' or raw.get('revision')!=model['revision']:
                        raise ValueError('pi3x_runtime_identity_mismatch')
                    if model.get('sampling_policy') and raw.get('sampling',{}).get('policy')!=model['sampling_policy']:
                        raise ValueError('pi3x_sampling_policy_mismatch')
                    if model.get('sampling_policy')=='dense_v1':
                        observed=raw.get('sampling',{})
                        if observed.get('selected_frames')!=min(observed.get('decoded_frames',0),model['max_frames']):
                            raise ValueError('pi3x_sampling_count_mismatch')
            c2w,indexes,intr,scale=normalize(raw,model['protocol'],window['end_frame_exclusive']-window['start_frame'])
            source_indexes=indexes+window['start_frame']
            rows=[dict(source_frame_index=int(i),source_pts_seconds=qc['pts'][i],c2w=p.tolist(),position=p[:3,3].tolist(),intrinsics=None if intr is None else intr[k].tolist()) for k,(i,p) in enumerate(zip(source_indexes,c2w))]
            buff=io.BytesIO();np.savez_compressed(buff,c2w=c2w,source_frame_index=source_indexes,source_pts=np.asarray(qc['pts'])[source_indexes],**({} if intr is None else {'intrinsics':intr}))
            atomic_bytes(out/'camera_poses.npz',buff.getvalue())
            result=dict(**unit_reference(window),execution='succeeded',model_called=True,backend=config['trajectory']['backend'],rows=rows,model=model,pose_format='c2w_4x4',camera_axes='OpenCV_right_down_forward',intrinsics_available=intr is not None,scale=scale,metric_ground_truth=False,action_ground_truth=False,start_frame=window['start_frame'],end_frame_exclusive=window['end_frame_exclusive'],extrapolation=False)
            atomic_json(out/'camera_poses.json',result)
            result['inference_seconds']=raw.get('inference_seconds')
            result['sampling']=raw.get('sampling')
            result['seconds']=time.monotonic()-started
            atomic_json(out/'camera_poses.json',result)
            atomic_json(out/'invocation.json',dict(model=model,seconds=result['seconds'],source_sha256=source['sha256'],request_sha256=sha256(out/'request.json'),response_sha256=sha256(out/'response.json')))
            save_part(cache,out,result)
        except (requests.RequestException,ValueError,KeyError,OSError) as error:
            reason=str(error) if isinstance(error,ValueError) and str(error).replace('_','').isalpha() else type(error).__name__
            result=dict(**unit_reference(window),execution='failed',model_called=called,reason=reason,backend=config['trajectory']['backend'])
        shots.append(result)
    success=sum(s['execution']=='succeeded' for s in shots)
    return dict(execution='succeeded' if shots and success==len(shots) else 'failed',status='needs_review',backend=config['trajectory']['backend'],model_called=any(s.get('model_called') for s in shots),model=model,shots=shots,attempted_segments=len(shots),successful_segments=success,unit_kind='analysis_window',note='independent_window_coordinate_frames_not_stitched')

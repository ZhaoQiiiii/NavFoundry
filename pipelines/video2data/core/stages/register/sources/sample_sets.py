"""不同来源的样本准备器；输出统一 inputs 清单，后续处理线不用感知下载细节。

SpatialVID 复用或有界读取已授权数据；internal 登记现有视频，不重新生成；
AU-AIR 标注图片不再拼成视频；TartanAir 默认暂停图片接入。
显式启用 TartanAir 时按同一相机的完整连续轨迹读取，保存官方 10 Hz 时间依据。
检查 MP4 的播放帧率不是原始采集时间，样本数也不等于独立航次。
此模块不自动接受数据许可，不把下载成功等同于训练授权。
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from video2data.core.shared.storage.local import atomic_json, sha256


def source(path, dataset, origin, sidecars=(), **extra):
    h=sha256(path)
    return dict(sample_id=dataset.lower().replace('-','_')+'_'+h[:16],kind=dataset,
        dataset=dataset,path=str(path),sha256=h,origin_uri=origin,
        rights_status='review_only_no_training_admission',sidecars=list(sidecars),**extra)


def sequence(root, dataset, group, files, native, fps=10):
    """把有序原图变成便于检查的 MP4，并保留原图清单和原时间说明。
    fps 只控制检查播放速度，不能据此算真实相机速度。
    """
    target=root/group;target.mkdir(parents=True,exist_ok=True)
    # A persisted per-frame list retains original dataset frames and source timing.
    native_path=target/'native_frames.json';atomic_json(native_path,native)
    images=target/'ordered';images.mkdir(exist_ok=True)
    for i,path in enumerate(files):
        link=images/(f'{i:06d}'+Path(path).suffix)
        if not link.exists():link.symlink_to(Path(path).resolve())
    out=target/'review.mp4'
    if not out.exists():
        suffix=Path(files[0]).suffix
        subprocess.run(['ffmpeg','-v','error','-threads','2','-framerate',str(fps),'-i',str(images/('%06d'+suffix)),
            '-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    return source(out,dataset,native['origin'],[dict(path=str(native_path),sha256=sha256(native_path),role='native_frames')],
        source_episode=native['episode'],source_frame_range=native['frame_range'],
        source_kind='native_image_sequence_rendered_for_review',presentation_fps=fps,
        native_sequence_policy=native.get('sequence_policy','legacy_fixed_image_count'),
        source_fps=native.get('source_fps'),
        timing_scope='Relative time from documented 10 Hz RGB cadence; not absolute capture time' if native.get('source_fps') else 'MP4 PTS is presentation time; native frame/timestamp metadata remains in sidecar')


def spatial(args):
    from huggingface_hub import get_token
    from . import spatial_archive as a, spatial_http as h
    cached=json.loads(Path(args.candidate_cache).read_text())
    candidates={k:v for k,v in cached['candidates'].items() if a.candidate_valid(v)}
    old=json.loads(Path(args.reuse_manifest).read_text())
    inputs=list(old['inputs']);selected=set(old['selected_ids']);commit=cached['source_commit']
    if len(selected)>args.count: selected=set(sorted(selected)[:args.count]);inputs=[r for r in inputs if r['clip_id'] in selected]
    h.TOTAL_CAP=4*1024**3;a.DECOMPRESSED_CAP=6*1024**3
    archive={'path':'videos/group_0001.tar.gz','size':next(r['archive_size'] for r in inputs if r['role']=='video')}
    if len(selected)<args.count:
        client=h.Client({'token':get_token()});client.check_access()
        response,wire,decoded,tar=a.open_prefix(client,commit,archive,h.TOTAL_CAP)
        try:
            for member in tar:
                safe=h.safe_member_path(member.name)
                if member.issym() or member.islnk():raise ValueError('archive_link_rejected')
                clip=safe.stem
                if not member.isfile() or h.role_for(member.name)!='video' or clip in selected or clip not in candidates:continue
                payload=a.read_member(tar,member,h.FILE_CAP)
                inputs.append(a.source_record(args.root,'videos',archive,commit,member,payload,response.headers.get('ETag'),clip))
                inputs.extend(candidates[clip].values());selected.add(clip)
                atomic_json(args.root/'source_receipts.json',dict(inputs=inputs,selected_ids=sorted(selected),source_commit=commit))
                print(json.dumps(dict(dataset='SpatialVID',downloaded_samples=len(selected))),flush=True)
                if len(selected)>=args.count:break
        finally:tar.close();response.close()
    result=[]
    for clip in sorted(selected):
        group={r['role']:r for r in inputs if r['clip_id']==clip};v=group['video']
        for r in group.values():
            if sha256(r['path'])!=r['sha256']:raise ValueError('reused_source_hash_mismatch')
        result.append(source(Path(v['path']),'spatialvid',v['source_url'],
            [dict(path=r['path'],sha256=r['sha256'],role=k,origin_uri=r['source_url']) for k,r in group.items() if k!='video'],
            source_version=commit,reference_caption=json.dumps(json.loads(Path(group['caption']['path']).read_text()),ensure_ascii=False),
            source_episode=clip,source_kind='original_video'))
    return result


def generated(args):
    seen=set();result=[]
    # Register historical outputs; missing generation metadata stays explicitly unknown.
    for p in sorted(Path(args.video_root).rglob('*.mp4')):
        if any(x in p.parts for x in ('venv','node_modules','.git','published','artifacts')):continue
        related=[x for x in p.parent.glob('*.json') if x.is_file() and x.stat().st_size<2_000_000]
        h=sha256(p)
        if h in seen:continue
        seen.add(h)
        metadata=[dict(path=str(x),sha256=sha256(x),role='generation_metadata_'+str(i)) for i,x in enumerate(related[:3])]
        result.append(source(p,'internal_t2v',p.as_uri(),metadata,source_episode=p.stem,
                             source_kind='historical_generated_video_not_regenerated',
                             generation_metadata_status='available' if metadata else 'not_found_no_generation_claim'))
        if len(result)>=args.count:break
    return result


def tartan(args):
    validate_source_policy(args)
    from . import tartan_archive as a
    a.BUDGET=3*1024**3
    client=a.RangeClient();result=[]
    base=a.BASE.split('/ArchVizTinyHouseDay/')[0]
    for environment in args.environments.split(','):
        if not environment.replace('_','').isalnum():raise ValueError('invalid_environment_name')
        a.BASE=base+'/'+environment+'/Data_easy/'
        archive=a.zip_directory(client,'image');groups=defaultdict(list)
        for name in archive['entries']:
            if '/image_lcam_front/' in name and name.endswith('.png'):
                groups[name.split('/image_lcam_front/')[0]].append(name)
        candidates=[]
        # Spread non-overlapping sequences over trajectories before adding later ranges.
        for episode,names in sorted(groups.items()):
            for names in continuous_sequences(names):
                candidates.append((int(Path(names[0]).name.split('_')[0]),episode,names))
        for _,episode,names in sorted(candidates):
            a.EPISODE=episode
            with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
                rows=list(pool.map(lambda name:a.fetch_member(client,archive,name,args.root/'raw'),names))
            native=dict(origin=archive['url'],episode=episode,frame_range=[rows[0]['frame_index'],rows[-1]['frame_index']+1],
                        source_timestamp_status='relative_time_from_documented_10hz',
                        source_fps=10,camera='lcam_front',sequence_policy='whole_contiguous_run_v2',
                        timing_reference='https://tartanair.org/modalities.html',files=rows)
            for row in rows:row['source_relative_seconds']=row['frame_index']/10
            result.append(sequence(args.root,'tartanair_v2',f"seq_{len(result):04d}",[r['path'] for r in rows],native))
            atomic_json(args.root/'inputs.json',dict(inputs=result,download_bytes=client.downloaded_bytes))
            print(json.dumps(dict(dataset='TartanAir',environment=environment,samples=len(result),download_bytes=client.downloaded_bytes)),flush=True)
            if len(result)>=args.count:return result
    return result


def auair(args):
    # AU-AIR 发布的标注图片是抽帧；相邻文件不能当成连续视频帧。
    raise ValueError('auair_annotation_images_are_not_video_use_original_recording')


def continuous_sequences(names, min_frames=150):
    """一条轨迹内按原帧号连续性分组；不按 16/32 张批量凑短视频。

    TartanAir V2 官方 RGB 为 10 Hz。默认至少 15 秒；缺帧断开，短段跳过。
    这里不猜动作边界，也不跨轨迹拼接；后续镜头检测由 processing 完成。
    """
    runs=[];current=[];last=None
    for name in sorted(names):
        index=int(Path(name).name.split('_',1)[0])
        if last is not None and index==last:raise ValueError('duplicate_native_frame_index')
        if last is not None and index!=last+1:
            if len(current)>=min_frames:runs.append(current)
            current=[]
        current.append(name);last=index
    if len(current)>=min_frames:runs.append(current)
    return runs


def validate_source_policy(args):
    # 必须在读取旧缓存之前检查，不能把旧三秒拼接结果直接复用为新方案。
    if args.source=='auair':auair(args)
    if args.source=='tartanair' and not args.allow_native_sequence:
        raise ValueError('tartanair_image_ingest_paused_use_explicit_native_sequence')


def main():
    p=argparse.ArgumentParser();p.add_argument('source',choices=['spatialvid','internal','tartanair','auair','sekai-game']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--count',type=int,default=40);p.add_argument('--candidate-cache');p.add_argument('--reuse-manifest');p.add_argument('--video-root');p.add_argument('--annotation');p.add_argument('--download-workers',type=int,default=4);p.add_argument('--environments',default='ArchVizTinyHouseDay,ArchVizTinyHouseNight,CoalMine')
    p.add_argument('--allow-native-sequence',action='store_true',help='显式启用 TartanAir 连续轨迹接入；默认暂停图片序列')
    args=p.parse_args()
    validate_source_policy(args)
    if not 1<=args.download_workers<=8:raise ValueError('download_workers_must_be_1_to_8')
    if not 1<=args.count<=64:raise ValueError('per_dataset_count_must_be_1_to_64')
    args.root=args.root.resolve();args.root.mkdir(parents=True,exist_ok=True)
    existing=args.root/'inputs.json'
    if existing.exists():
        saved=json.loads(existing.read_text())
        if args.source=='tartanair' and any(x.get('native_sequence_policy')!='whole_contiguous_run_v2' for x in saved['inputs']):
            raise ValueError('old_fixed_image_cache_use_new_root')
        if len(saved['inputs'])==args.count and all(sha256(r['path'])==r['sha256'] for r in saved['inputs']):
            print(json.dumps(dict(status='reused',samples=len(saved['inputs']))));return
    from .sekai import prepare as sekai
    result={'sekai-game':sekai,'spatialvid':spatial,'internal':generated,'tartanair':tartan,'auair':auair}[args.source](args)
    atomic_json(existing,dict(inputs=result,requested=args.count,sample_count=len(result),
        unique_source_episodes=len({r['source_episode'] for r in result}),sample_unit='original_videos_or_native_frame_sequences_as_explicitly_recorded',
        status='complete' if len(result)==args.count else 'incomplete',training_eligible=False))
    if len(result)!=args.count:raise ValueError('source_count_incomplete')


if __name__=='__main__':main()

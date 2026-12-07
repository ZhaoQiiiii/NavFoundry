"""最终交接包：让一段视频、完整 Caption、轨迹和源帧映射成套导出。

从冻结前的 rows 读取真实结果，不调用模型、不在页面拼接描述。
同一分析范围只能对应一个有效 Caption；轨迹只选本范围内实际存在的点。
输出 outputs/index.json 与每段 bundle.json，列出文件路径和 SHA-256。
"""
import json
from pathlib import Path

from video2data.common.storage.local import atomic_json, sha256


def export_bundles(folder, rows, version):
    """逐片段生成可直接交接的四件套，不重新推理。
    Caption 必须来自唯一对应范围；位姿只选同范围和源帧区间内的真实返回点。
    缺失保持缺失，不把相邻镜头的描述或轨迹拼过来。
    """
    index=[]
    for row in rows:
        row['deliverables']=[]
        for segment in row.get('segments',{}).get('segments',[]):
            sid=segment['segment_id'];wid=segment.get('analysis_window_id')
            a,b=segment['start_frame'],segment['end_frame_exclusive']
            annotations=[r for r in row.get('qwen',{}).get('results',[]) if
                (r.get('analysis_window_id')==wid if wid else r.get('segment_id')==sid)]
            valid=[r for r in annotations if r.get('caption_version') and r.get('observation',{}).get('caption')]
            # Never combine captions across shots or manufacture missing paragraphs.
            caption=valid[0]['observation']['caption'] if len(valid)==1 else None
            source_pose=row.get('source_pose',{})
            if source_pose.get('execution')=='succeeded':
                pose=source_pose.get('rows',[]);origin=source_pose.get('origin','source_estimated_pose')
            else:
                shots=[s for s in row.get('vipe',{}).get('shots',[]) if s.get('execution')=='succeeded' and
                    (s.get('analysis_window_id')==wid if wid else s.get('segment_id')==sid)]
                pose=[p for s in shots for p in s.get('rows',[])];origin=row.get('vipe',{}).get('backend','unavailable')
            pose=[p for p in pose if a<=p['source_frame_index']<b]
            common=dict(sample_id=row['sample_id'],segment_id=sid,analysis_window_id=wid,
                dataset_version=version,source_sha256=row['source']['sha256'],source_frame_range=[a,b],
                human_review_status=row['human_review_status'],training_eligible=False)
            prefix='outputs/'+sid
            caption_path=prefix+'/caption.json';trajectory_path=prefix+'/trajectory.json'
            atomic_json(folder/caption_path,dict(common,caption=caption,
                status='model_generated_pending_review' if caption else 'missing_full_caption',
                caption_version=valid[0]['caption_version'] if len(valid)==1 else None,
                model=valid[0].get('model',{}).get('model') if len(valid)==1 else None,
                model_revision=valid[0].get('model',{}).get('revision') if len(valid)==1 else None,
                evidence=valid[0].get('evidence',[]) if len(valid)==1 else [],
                observation=valid[0]['observation'] if len(valid)==1 else None,
                comparison=valid[0].get('comparison') if len(valid)==1 else None,
                visual_audit=valid[0].get('visual_audit') if len(valid)==1 else None,
                physical_screening=valid[0].get('physical_screening') if len(valid)==1 else None,
                visual_audit_artifact_dir=row.get('qwen',{}).get('artifact_dir'),
                reference_requirements=valid[0].get('reference_requirements') if len(valid)==1 else None,
                scope='model_observed_sampled_frames_not_human_confirmation'))
            atomic_json(folder/trajectory_path,dict(common,rows=pose,pose_format='c2w_4x4',
                origin=origin,status='available' if pose else 'unavailable',
                coordinate_units='source_native_unvalidated',interpolated=False,metric_ground_truth=False))
            video=row['segments']['artifact_dir']+'/'+segment['media']
            mapping=row['segments']['artifact_dir']+'/'+segment['mapping']
            files={k:dict(path=p,sha256=sha256(folder/p)) for k,p in
                [('video',video),('caption',caption_path),('trajectory',trajectory_path),('frame_mapping',mapping)]}
            item=dict(common,files=files,caption_status='available' if caption else 'missing',
                trajectory_rows=len(pose),start_reason=segment.get('start_reason'),end_reason=segment.get('end_reason'))
            bundle=prefix+'/bundle.json';atomic_json(folder/bundle,item)
            row['deliverables'].append(dict(segment_id=sid,bundle=bundle,**files))
            index.append(dict(sample_id=row['sample_id'],segment_id=sid,bundle=bundle,
                              caption_status=item['caption_status'],trajectory_rows=len(pose)))
    atomic_json(folder/'outputs/index.json',dict(dataset_version=version,items=index,training_eligible=False))
    return index


def segments_by_sample(sample):
    segments = sample.get("segments") or {}
    if segments.get("execution") != "succeeded":
        return {}
    return {segment["segment_id"]: segment for segment in segments.get("segments", [])}


def mapping_rows(bundle, sample, segment):
    artifact = (sample.get("segments") or {}).get("artifact_dir")
    path = Path(bundle) / artifact / segment["mapping"]
    return {row["source_frame_index"]: row for row in
            (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def map_source_frames(bundle, sample, source_frames):
    """把源帧映射为片段局部帧与 clip PTS；不跨片段、不插值。"""
    segments = segments_by_sample(sample)
    segment = next((item for item in segments.values()
                    if item["start_frame"] <= min(source_frames)
                    and max(source_frames) < item["end_frame_exclusive"]), None)
    if segment is None:
        return None
    mapping = mapping_rows(bundle, sample, segment)
    rows = []
    for frame in source_frames:
        row = mapping.get(frame)
        if row is None:
            return None
        rows.append({"source_frame_index": frame,
                     "local_frame_index": row["segment_frame_index"],
                     "source_pts_seconds": row["source_pts_seconds"],
                     "clip_pts_seconds": row["clip_pts_seconds"]})
    return {"segment": segment, "rows": rows,
            "source_frame_range": [segment["start_frame"], segment["end_frame_exclusive"]]}

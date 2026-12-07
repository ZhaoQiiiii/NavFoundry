"""复核与回查的服务逻辑，页面只是它的展示层。

trace 从已发布清单查原文件、帧号、PTS、参数、模型和阶段 Run；不重新处理视频。
人工意见追加到独立 Review 记录，publish_revision 再冻结新版本。
目前 reviewer 名称是提交信息，不是完整账号认证；测试意见不计真实人工审核。
"""

import json


import re


import uuid


from pathlib import Path

from video2data.common.lineage.client import Outbox, make_event, utc_now
from video2data.common.lineage.naming import dataset_name, job_name

from video2data.common.storage.local import atomic_json, locked, read_json, sha256


from video2data.tasks.alignment.camera_pose_estimate import shared as models


from video2data.tasks.conversion.dataset_export import publish

def load_publication(root,run_id,version=None):
    root=Path(root); run_id=str(uuid.UUID(run_id))
    receipt=read_json(root/"runs"/run_id/"publication.json")
    folder=root/"published"/(version or receipt["dataset_version"])
    if version and not re.fullmatch(r"review_[a-f0-9]{32}",version):
        raise ValueError("invalid_version")
    manifest=read_json(folder/"dataset_manifest.json")
    if manifest["run_id"] != run_id:
        raise ValueError("publication_run_mismatch")
    return folder,manifest,[json.loads(s) for s in (folder/"samples.jsonl").read_text().splitlines()]


def trace(root,run_id,sample_id,index,version=None):
    """按原视频帧号从冻结清单回查来源、范围、处理参数和运行关系。
    不是用帧号直接查 PostgreSQL；文件/帧级映射在 Manifest，阶段关系在 Marquez。
    该帧没有估计位姿时返回空值，不拿邻帧冒充。
    """
    folder,manifest,rows=load_publication(root,run_id,version)
    row=next(r for r in rows if r["sample_id"] == sample_id)
    pts=row["quality"].get("pts",[])
    if not 0 <= index < len(pts):
        raise ValueError("frame_out_of_range")
    segment=next((s for s in row["segments"].get("segments",[]) if s["start_frame"] <= index < s["end_frame_exclusive"]),None)
    return dict(sample_id=sample_id,source_asset_id=row["asset_id"],source_path=row["source"]["path"],
        source_sha256=row["source"]["sha256"],source_frame_index=index,source_pts_seconds=pts[index],
        segment=segment,source_record=row["source"],run_id=run_id,dataset_version=manifest["dataset_version"],
        analysis_window=next((w for w in row.get("analysis",{}).get("windows",[]) if w["start_frame"]<=index<w["end_frame_exclusive"]),None),
        operator_version=manifest["schema_version"],code_sha256=manifest["code_sha256"],
        trajectory_backend='source_pose' if row['source']['kind']=='spatialvid' else row.get('vipe',{}).get('backend','vipe'),
        parameters=read_json(folder/"parameters.json"),
        pose=next((p for p in row.get("source_pose",{}).get("rows",[]) if p["source_frame_index"]==index),None) or
             next((p for s in row.get("vipe",{}).get("shots",[]) for p in s.get("rows",[]) if p["source_frame_index"]==index),None),
        semantic_evidence=[dict(**models.unit_reference(s),execution=s["execution"],model=s.get("model"),
            comparison=s.get("comparison"),screening=s.get("screening"),evidence=s.get("evidence")) for s in row.get("qwen",{}).get("results",[]) if any(e["source_frame_index"]==index for e in s.get("evidence",[]))],
        visual_evidence=[dict(**models.unit_reference(s),phase=p['phase'],model=s.get('model'),
            evidence=next(e for e in p['evidence'] if e['source_frame_index']==index),
            checks=[c for c in p['result']['checks'] if index in c.get('evidence_frames',[])],
            response_path=row['qwen']['artifact_dir']+'/'+models.unit_id(s)+'/'+p['phase']+'_response.json')
            for s in row.get('qwen',{}).get('results',[]) for p in s.get('visual_audit',{}).get('passes',[])
            if any(e['source_frame_index']==index for e in p['evidence'])],
        stage_runs=read_json(folder/"stage_history.json"),processing_origin=row.get("processing_origin"),
        inspection_note=row.get("inspection_note"),training_eligible=False)


def review(root,run_id,sample_id,decision,reviewer,comment="",caption=None,reviewer_type="human",version=None):
    root=Path(root); folder,manifest,rows=load_publication(root,run_id,version)
    if sample_id not in manifest["sample_ids"] or decision not in {"keep","reject","pending"}:
        raise ValueError("invalid_review")
    if reviewer_type not in {"human","test"} or not isinstance(reviewer,str) or not reviewer.strip() or len(reviewer)>128 or not isinstance(comment,str) or len(comment)>4000 or (caption is not None and (not isinstance(caption,str) or len(caption)>4000)):
        raise ValueError("review_identity_or_comment_invalid")
    record=dict(review_id=str(uuid.uuid4()),run_id=run_id,sample_id=sample_id,decision=decision,
        reviewer=reviewer,reviewer_type=reviewer_type,identity_verified=False,comment=comment,
        caption=caption,created_at=utc_now(),dataset_version=manifest["dataset_version"],training_eligible=False)
    path=root/"reviews"/run_id/(record["created_at"].replace(":","-")+"_"+record["review_id"]+".json")
    atomic_json(path,record)
    cfg=read_json(root/"runs"/run_id/"config.json")
    state=dict(run_id=record["review_id"],batch_id="video-curation-v1",namespace=cfg["namespace"],
        job_name=job_name(cfg,'human_review'),stage="review",input_dataset=dataset_name(cfg,manifest["dataset_version"]),
        code_sha256=manifest["code_sha256"],parameters={"decision":decision,"reviewer_type":reviewer_type},
        processing_status="succeeded",training_eligible=False,manifest_uri=path.as_uri(),manifest_sha256=sha256(path))
    box=Outbox(root/"runs"/run_id/"outbox",cfg["lineage_endpoint"])
    box.enqueue(make_event(state,"START"));box.enqueue(make_event(state,"COMPLETE","review_decision_"+record["review_id"]))
    return record


def publish_revision(root,run_id):
    root=Path(root);run=root/"runs"/str(uuid.UUID(run_id))
    with locked(run/"run.lock"):
        old=read_json(run/"publication.json")
        result=publish(root,run_id)
        if result["dataset_version"] != old["dataset_version"]:
            config=read_json(run/"config.json")
            from video2data.workflows.web_video_to_dataset.workflow import Workflow
            worker=Workflow(config,run_id)
            state=worker.state("publish",result["publication_run_id"],old["dataset_version"])
            state.update(processing_status="succeeded",manifest_uri=result["manifest_uri"],manifest_sha256=result["manifest_sha256"])
            worker.emit(state,"START");worker.emit(state,"COMPLETE",result["dataset_version"])
            worker.box.drain(attempts=1)
        return result


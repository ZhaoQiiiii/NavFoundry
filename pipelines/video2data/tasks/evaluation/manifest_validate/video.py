"""独立验收：从产物文件、原始响应和（可选）Marquez 重新取证。

不能照抄 workflow 的 succeeded 标记。分别检查文件/映射/模型调用结构、
确定性发布和指定 Run 的血缘关系；human review 与训练准入仍独立。
结构验收通过不意味着所有 Caption 正确，更不意味着真实任务成功。
"""

import json


import uuid


from pathlib import Path

from video2data.common.lineage.client import query_run, utc_now
from video2data.common.lineage.naming import dataset_name

from video2data.common.storage.local import canonical, check_files, digest, read_json, safe_child, sha256


from video2data.common.io import video as media
from video2data.tasks.alignment.camera_pose_estimate import shared as models
from video2data.tasks.annotation.vlm_caption import parse_annotation


from video2data.publication import load_publication, trace
from video2data.tasks.processing.filter.media_quality_filter.scene_refinement import (
    SCENE_REFINEMENT_VERSION,
    effective_quality,
)
from video2data.workflows.web_video_to_dataset.stages import LEGACY_STAGES


def validate_quality_refinement(row):
    """Recompute scene-aware quality and reject a tampered refinement or verdict.

    Only the current rule version is re-derivable. A stored other version is a
    legacy frozen record: this verifier cannot reproduce its rule set, so it
    does not compare it against current rules.
    """
    analysis = row.get("analysis") or {}
    refinement = analysis.get("quality_refinement")
    if refinement is None:
        return
    if refinement.get("version") != SCENE_REFINEMENT_VERSION:
        return
    effective = effective_quality(row.get("quality") or {}, analysis)
    if refinement != effective.get("quality_refinement"):
        raise ValueError("quality_refinement_mismatch")
    info = row.get("quality_info")
    if isinstance(info, dict):
        if info.get("status") != effective.get("status"):
            raise ValueError("quality_refinement_mismatch")
        if info.get("anomalies") != effective.get("anomalies"):
            raise ValueError("quality_refinement_mismatch")


def validate_segmentation_coverage(frames, segments, skipped_ranges, analysis_windows):
    """Materialized and explicitly skipped ranges must exactly cover the source."""
    windows = {window.get("window_id"): window for window in analysis_windows or []}
    materialized = []
    for segment in segments or []:
        start = segment.get("start_frame")
        end = segment.get("end_frame_exclusive")
        if type(start) is not int or type(end) is not int or end <= start:
            raise ValueError("segmentation_coverage_mismatch")
        materialized.extend(range(start, end))
    skipped = []
    for item in skipped_ranges or []:
        start = item.get("start_frame")
        end = item.get("end_frame_exclusive")
        if item.get("reason") != "too_short":
            raise ValueError("segmentation_coverage_mismatch")
        if type(start) is not int or type(end) is not int or end - start != 1:
            raise ValueError("segmentation_coverage_mismatch")
        window = windows.get(item.get("analysis_window_id"))
        if not window or (window.get("start_frame"),
                          window.get("end_frame_exclusive")) != (start, end):
            raise ValueError("segmentation_coverage_mismatch")
        skipped.extend(range(start, end))
    if sorted(materialized + skipped) != list(range(frames)):
        raise ValueError("segmentation_coverage_mismatch")


def verify(root,run_id,live=False,version=None):
    root=Path(root); run=root/"runs"/str(uuid.UUID(run_id))
    folder,manifest,rows=load_publication(root,run_id,version)
    from video2data.common.contracts.manifest import validate_manifest
    for contract in ('asset','episode','segment','dataset'):
        validate_manifest(contract,read_json(folder/(contract+'_manifest.json')))
    check_files(folder,manifest["files"])
    if (folder / "catalog_manifest.json").exists():
        from video2data.framework.catalog import validate_catalog
        validate_catalog(read_json(folder / "catalog_manifest.json"))
    if sha256(folder/"samples.jsonl") != manifest["sample_manifest_sha256"]:
        raise ValueError("sample_manifest_hash_mismatch")
    checked_frames=0
    for row in rows:
        if row["register"]["execution"] == "succeeded" and sha256(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError("source_changed")
        validate_quality_refinement(row)
        frames=row["quality"].get("frame_count",0)
        if row["quality"].get("readable"):
            for i in sorted(set([0,frames//2,frames-1])):
                trace(root,run_id,row["sample_id"],i,version); checked_frames+=1
            for s in row["segments"].get("segments",[]):
                mapping=safe_child(folder,row["segments"]["artifact_dir"]+"/"+s["mapping"])
                mapped=[json.loads(line) for line in mapping.read_text().splitlines()]
                _, clip_pts = media.probe(safe_child(folder,row["segments"]["artifact_dir"]+"/"+s["media"]))
                if len(clip_pts) != len(mapped):
                    raise ValueError("independent_clip_frame_count_mismatch")
                indexes=list(range(s["start_frame"],s["end_frame_exclusive"]))
                if [v["source_frame_index"] for v in mapped] != indexes:
                    raise ValueError("segment_mapping_mismatch")
                if any(v["source_pts_seconds"] != row["quality"]["pts"][v["source_frame_index"]] for v in mapped):
                    raise ValueError("segment_pts_mismatch")
                if "analysis" in row:
                    windows = {w["window_id"]:w for w in row["analysis"].get("windows",[])}
                    window = windows.get(s.get("analysis_window_id"))
                    if not window or (s["start_frame"],s["end_frame_exclusive"]) != (window["start_frame"],window["end_frame_exclusive"]):
                        raise ValueError("segment_analysis_mapping_mismatch")
                    annotation_snapshot=read_json(safe_child(folder,row["segments"]["artifact_dir"]+"/"+row["segments"]["annotation_snapshot"]))
                    if row["segments"].get("annotation_sha256") != digest(annotation_snapshot):
                        raise ValueError("segment_annotation_snapshot_mismatch")
                    if not row.get("processing_origin"):
                        caption = row.get("caption")
                        if caption is None:
                            if "qwen" in row:
                                raise ValueError("legacy_stage_key_removed")
                            raise ValueError("segment_annotation_source_mismatch")
                        if digest(annotation_snapshot) != digest(caption):
                            raise ValueError("segment_annotation_source_mismatch")
                    references = s.get("annotation_references",[])
                    expected = [r for r in annotation_snapshot.get("results",[]) if r.get("analysis_window_id")==window["window_id"]]
                    if len(references)!=len(expected) or any(ref["evidence_frames"] != [e["source_frame_index"] for e in ann.get("evidence",[])] for ref,ann in zip(references,expected)):
                        raise ValueError("segment_annotation_reference_mismatch")
            if row["segments"]["execution"] == "succeeded":
                validate_segmentation_coverage(
                    frames, row["segments"].get("segments") or [],
                    row["segments"].get("skipped_ranges") or [],
                    (row.get("analysis") or {}).get("windows") or [])
    history=read_json(run/"stage_history.json")
    config=read_json(run/"config.json")
    order=[stage["stage"] for stage in history]
    new_order=any("analysis" in row for row in rows) and config.get("execution_mode")!="derived_semantic_rescreen"
    if new_order:
        if order != list(LEGACY_STAGES):
            raise ValueError("workflow_stage_order_mismatch")
        if any(b["input_dataset"]!=a["output_dataset"] for a,b in zip(history,history[1:])):
            raise ValueError("workflow_lineage_order_mismatch")
    pending=len(list((run/"outbox/pending").glob("*.json")))
    lineage={"status":"not_checked"}
    if live:
        try:
            outcomes=[]
            for stage in history:
                if not stage.get("run_id"):
                    continue
                got=query_run(config["lineage_endpoint"],stage["run_id"])
                names=lambda key:[x["datasetVersionId"]["name"] for x in got[key]]
                outcomes.append(got["state"]=="COMPLETED" and dataset_name(config,stage["input_dataset"]) in names("inputDatasetVersions") and dataset_name(config,stage["output_dataset"]) in names("outputDatasetVersions"))
            parent=query_run(config["lineage_endpoint"],run_id)
            ok=all(outcomes) and bool(outcomes) and parent["state"]=="COMPLETED" and pending==0
            lineage={"status":"passed" if ok else "failed","checked_stage_runs":len(outcomes)}
        except Exception:
            lineage={"status":"unavailable"}
    payload=b"".join(canonical(r)+b"\n" for r in sorted(rows,key=lambda x:x["sample_id"]))
    deterministic=payload==(folder/"samples.jsonl").read_bytes()
    blocked=[name for name in ("vipe","caption") if any(r.get(name,{}).get("execution")=="blocked" for r in rows)]
    cpu_ok=all(r["register"]["execution"]=="succeeded" and r["quality"]["execution"]=="succeeded" and
               (not r["quality"].get("readable") or r["segments"]["execution"]=="succeeded") for r in rows)
    model_check = independent_model_check(folder, rows)
    semantic_check=None
    if any("semantic_gate" in r for r in rows):
        from video2data.tasks.evaluation.multimodal_consistency import verify_screening
        semantic_check=verify_screening(folder,rows,config)
    derived=config.get("execution_mode")=="derived_semantic_rescreen"
    if derived:model_check["scope"]="reused_upstream_runtime_artifacts_not_new_model_calls"
    return dict(run_id=run_id,dataset_version=manifest["dataset_version"],sample_count=len(rows),
        file_verification=True,cpu_processing_passed=cpu_ok,deterministic_export=deterministic,
        trace_frames_checked=checked_frames,pending_events=pending,lineage=lineage,
        blocked_stages=blocked,model_verification=model_check,
        semantic_verification=semantic_check,execution_mode=config.get("execution_mode","full_pipeline"),
        execution_order=order,order_validation="align_annotate_segment_v2_passed" if new_order else "historical_order_preserved",
        model_invocations_this_run=0 if derived else None,
        current_operation_complete=deterministic and (semantic_check or {}).get("passed",True) and lineage["status"]=="passed",
        full_plan_complete=not derived and cpu_ok and deterministic and not blocked and model_check["passed"] and lineage["status"]=="passed",
        training_eligible=False,checked_at=utc_now())


def independent_vipe_check(folder, rows):
    """Re-read ViPE pose artifacts for the managed sequence chain.

    The adapter's ``model_called`` flag is not evidence by itself: every
    expected analysis unit needs a matching invocation, a readable pose and
    intrinsics pair, and a source-frame mapping that agrees with the receipt.
    """
    import numpy as np
    vipe_expected = vipe_attempted = vipe_valid = 0
    errors = []
    for row in rows:
        if not (row.get("quality") or {}).get("readable"):
            continue
        units = models.units(row.get("analysis", row.get("segments")))
        vipe_expected += len(units)
        for shot in (row.get("vipe") or {}).get("shots", []):
            base = folder / row["vipe"]["artifact_dir"] / models.unit_id(shot)
            if (base / "invocation.json").exists() and shot.get("model_called"):
                vipe_attempted += 1
            if shot.get("execution") != "succeeded":
                continue
            try:
                unit = next(item for item in units
                            if models.unit_id(item) == models.unit_id(shot))
                stem = (shot["output_stem"] if "output_stem" in shot
                        else Path(unit["media"]).stem)
                pose = np.load(base / "pose" / (stem + ".npz"),
                               allow_pickle=False)
                intr = np.load(base / "intrinsics" / (stem + ".npz"),
                               allow_pickle=False)
                if not np.array_equal(pose["inds"], intr["inds"]):
                    raise ValueError("independent_pose_index_mismatch")
                models.validate_pose(
                    pose["data"], intr["data"], pose["inds"],
                    unit["end_frame_exclusive"] - unit["start_frame"])
                if [item["source_frame_index"] for item in shot["rows"]] != (
                        pose["inds"] + unit["start_frame"]).tolist():
                    raise ValueError(
                        "independent_pose_source_mapping_mismatch")
                vipe_valid += 1
            except (KeyError, OSError, StopIteration, TypeError,
                    ValueError) as error:
                errors.append(f"{row.get('sample_id')}: {error}")
    passed = (vipe_expected > 0 and vipe_attempted == vipe_expected
              and vipe_valid == vipe_expected)
    return dict(vipe_expected=vipe_expected, vipe_attempted=vipe_attempted,
                vipe_valid=vipe_valid, passed=passed, errors=errors,
                scope="runtime_and_structure_not_semantic_accuracy")


def independent_model_check(folder, rows):
    """Re-read model artifacts; an adapter's model_called flag is not evidence."""
    import numpy as np
    qwen_expected=qwen_called=qwen_parsed=vipe_expected=vipe_attempted=vipe_valid=0
    for row in rows:
        if not row["quality"].get("readable"): continue
        segments=models.units(row.get("analysis",row["segments"]))
        qwen_expected += len(segments)
        for record in row.get("caption",{}).get("results",[]):
            base=folder/row["caption"]["artifact_dir"]/models.unit_id(record)
            if not (base/"responses.json").exists(): continue
            calls=read_json(base/"responses.json")
            # Require actual responses matching the frozen requested model identity.
            requested = read_json(base/"request.json")["model"]["model"]
            if calls and all(c.get("response",{}).get("model")==requested for c in calls):
                qwen_called+=1
            if record["execution"]=="succeeded":
                ids=[e["source_frame_index"] for e in record["evidence"]]
                observed=parse_annotation(read_json(base/"observation_response.json")["raw"],ids,
                    require_caption=bool(record.get('caption_version')))
                if record.get('caption_version') and observed.get('caption')!=record.get('observation',{}).get('caption'):
                    raise ValueError('published_caption_differs_from_model_response')
                if (base/"comparison_response.json").exists():
                    parse_annotation(read_json(base/"comparison_response.json")["raw"],ids,True)
                qwen_parsed+=1
        vipe_expected += len(segments)
        for shot in row.get("vipe",{}).get("shots",[]):
            base=folder/row["vipe"]["artifact_dir"]/models.unit_id(shot)
            if (base/"invocation.json").exists() and shot.get("model_called"):
                vipe_attempted+=1
            if shot["execution"]!="succeeded": continue
            seg=next(s for s in segments if models.unit_id(s)==models.unit_id(shot))
            stem=shot["output_stem"] if "output_stem" in shot else Path(seg["media"]).stem
            pose=np.load(base/"pose"/(stem+".npz"),allow_pickle=False)
            intr=np.load(base/"intrinsics"/(stem+".npz"),allow_pickle=False)
            if not np.array_equal(pose["inds"],intr["inds"]):raise ValueError("independent_pose_index_mismatch")
            models.validate_pose(pose["data"],intr["data"],pose["inds"],seg["end_frame_exclusive"]-seg["start_frame"])
            if [p["source_frame_index"] for p in shot["rows"]] != (pose["inds"]+seg["start_frame"]).tolist():
                raise ValueError("independent_pose_source_mapping_mismatch")
            vipe_valid+=1
    return dict(qwen_expected=qwen_expected,qwen_called=qwen_called,qwen_parsed=qwen_parsed,
        vipe_expected=vipe_expected,vipe_attempted=vipe_attempted,vipe_valid=vipe_valid,
        trajectory_expected=vipe_expected,trajectory_attempted=vipe_attempted,trajectory_valid=vipe_valid,
        trajectory_backends=['vipe'],
        passed=qwen_expected>0 and qwen_called==qwen_expected and qwen_parsed==qwen_expected and vipe_attempted==vipe_expected and (vipe_expected==0 or vipe_valid>0),
        scope="runtime_and_structure_not_semantic_accuracy")


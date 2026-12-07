"""标注后切分：把前面已确定的分析范围真正导出为视频文件。

虽然保留了 fixed_clip 的历史目录名，当前工作流传入的范围可以来自镜头检测。
输入：源视频、范围、标注、轨迹状态；输出：Segment MP4、逐帧映射、标注引用。
这里不重新判断镜头或调用模型；事件/原子动作切分尚未实现。
"""



from video2data.common.storage.local import atomic_json, atomic_bytes, canonical, digest


from video2data.common.io.video import extract_clip
from video2data.tasks.processing.filter.media_quality_filter import DEFAULTS
from video2data.tasks.processing.prepare_analysis import prepare_analysis
from video2data.tasks.segmentation.clip_policy import review_range_rejection
from video2data.common.utils.timing import timed, span


def pose_status_for_window(pose, window_id):
    """Return the pose execution for one window; legacy poses have no shots list."""
    shots = pose.get("shots")
    if not isinstance(shots, list):
        return pose.get("execution", "not_executed")
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        if (shot.get("analysis_window_id") == window_id
                or shot.get("window_id") == window_id):
            return shot.get("execution") or "not_executed"
    return "not_executed"


@timed('segments.materialize')
def segmentation(source, qc, folder, config, analysis=None, annotations=None, pose=None):
    """在标注之后导出实际 MP4，并写“片段帧 → 源帧 → 源 PTS”映射。
    当前工作流复用已完成的 analysis；四参数旧调用保留独立划范围的兼容行为。
    Segment ID 同时包含来源、范围、配置与标注摘要，变化后产生不同结果身份。
    """
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable", segments=[])
    if analysis is None:
        analysis = prepare_analysis(source, qc, folder, config)
    if analysis.get("execution") != "succeeded":
        return dict(execution="blocked", reason="analysis_preparation_failed", segments=[])
    cfg = DEFAULTS | config
    annotations = annotations or {"execution": "not_executed", "results": []}
    pose = pose or {"execution": "not_executed"}
    result, skipped_ranges = [], []
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "annotation_snapshot.json", annotations)
    for window in analysis["windows"]:
        a, b, shot = window["start_frame"], window["end_frame_exclusive"], window["shot_start"]
        wid = window["window_id"]
        rejection = review_range_rejection(a, b)
        if rejection:
            skipped_ranges.append({"analysis_window_id": wid, "start_frame": a,
                                   "end_frame_exclusive": b, "reason": rejection})
            continue
        references = [dict(analysis_window_id=wid, execution=r["execution"],
                           source_frame_range=[a, b],
                           evidence_frames=[e["source_frame_index"] for e in r.get("evidence", [])],
                           effective_decision=r.get("screening", {}).get("effective_decision"))
                      for r in annotations.get("results", []) if r.get("analysis_window_id") == wid]
        sid = "segment_" + digest([source["sha256"], a, b, cfg, digest(annotations)])[:24]
        output = folder / (sid + ".mp4")
        out_pts = extract_clip(source["path"], output, a, b)
        with span('segments.frame_mapping_write'):
            mapping = [{"segment_frame_index": i-a, "source_frame_index": i,
                        "source_pts_seconds": qc["pts"][i], "clip_pts_seconds": out_pts[i-a],
                        "source_asset_id": "asset_"+source["sha256"]} for i in range(a, b)]
            atomic_bytes(folder / (sid+".jsonl"), b"".join(canonical(r)+b"\n" for r in mapping))
        result.append(dict(segment_id=sid, start_frame=a, end_frame_exclusive=b,
            start_pts=qc["pts"][a], end_pts=qc["pts"][b-1], shot_start=shot,
            kind="review_clip_not_task_action", media=output.name, mapping=sid+".jsonl",
            analysis_window_id=wid, annotation_references=references,
            start_reason=window.get('start_reason'),end_reason=window.get('end_reason'),
            annotation_status=annotations["execution"],
            pose_status=pose_status_for_window(pose, wid),
            training_eligible=False))
    return dict(execution="succeeded", segments=result, skipped_ranges=skipped_ranges,
                scene_candidates=analysis["scene_candidates"],
                boundary_policy=analysis["boundary_policy"], detector=analysis["detector"], thresholds=cfg,
                materialization_stage="after_alignment_and_annotation",
                annotation_status=annotations["execution"], annotation_sha256=digest(annotations),
                annotation_snapshot="annotation_snapshot.json")


"""镜头检测与分析范围划分：只确定后续模型看哪段，不生成切片。

输入：原视频、质检得到的源 PTS/时间断点、检测阈值；
输出：windows 起止帧、候选边界、边界前后图片、检测分数 CSV。
新批次用 AdaptiveDetector 查局部突变，ThresholdDetector 查暗场淡入淡出。
时间断点/镜头候选先隔开，过长镜头再按时长限制分范围；不是固定每 N 帧切一次。
这些是视觉变化候选，不是动作事件标签；正式 MP4 在对齐、标注之后导出。
"""



from pathlib import Path

from video2data.core.shared.storage.local import atomic_json, digest


from video2data.core.shared.contracts.scene_refinement import (
    effective_quality,
)
from video2data.core.shared.utils.timing import timed, span

DEFAULTS = dict(scene_threshold=27.0, max_seconds=10.0,
                segmentation_strategy="hybrid", scene_detector="content",
                scene_min_frames=15, adaptive_threshold=3.0,
                adaptive_window_width=2, adaptive_min_content=15.0,
                fade_threshold=12.0)
MIN_WINDOW_FRAMES = 2


def leading_dark_end(anomalies, frame_count):
    """Return the first frame after dark spans touching the video start."""
    start = 0
    spans = sorted(
        (span for span in (anomalies or {}).get("dark") or []
         if isinstance(span, dict)
         and type(span.get("start_frame")) is int
         and type(span.get("end_frame")) is int),
        key=lambda span: span["start_frame"])
    for span in spans:
        if span["start_frame"] <= start <= span["end_frame"]:
            start = span["end_frame"] + 1
        elif span["start_frame"] > start:
            break
    return min(max(start, 0), frame_count)


@timed('analysis.partition_ranges')
def partition(pts, cuts, max_seconds, start=0, end=None):
    """按源时间轴生成半开区间 [start, end)，最后一帧不包含 end。
    先尊重 cuts 的硬边界，再给长镜头加时长上限，末尾不足一窗也保留。
    返回的第三项 shot_start 用于避免跨镜头拼接轨迹。
    """
    if max_seconds <= 0:
        raise ValueError("invalid_max_seconds")
    end = len(pts) if end is None else end
    start, end = max(0, start), min(len(pts), end)
    result = []
    bounds = sorted(set([start, end] + [int(x) for x in cuts if start < int(x) < end]))
    for a, b in zip(bounds, bounds[1:]):
        window_start = a
        for index in range(a+1, b):
            if pts[index]-pts[window_start] >= max_seconds:
                result.append((window_start, index, a))
                window_start = index
        if window_start < b:
            result.append((window_start, b, a))
    return result


@timed('analysis.prepare_indices')
def prepare_analysis(source, qc, folder, config):
    """检测视觉变化并记录模型输入范围，只写索引和检查证据。
    fixed 模式只记录镜头候选；hybrid/scene 会把候选作为范围边界。
    时间断点始终隔开，max_seconds 是长镜头的上限，不是固定帧数。
    淡入淡出检测在低照场景可能误报，候选图片和分数留给人工抽查。
    """
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable", windows=[])
    from scenedetect import detect, ContentDetector, AdaptiveDetector, ThresholdDetector
    cfg = DEFAULTS | config
    strategy=cfg.get('segmentation_strategy','hybrid')
    if strategy not in {'hybrid','fixed','scene'}:raise ValueError('segmentation_strategy_not_implemented')
    detector_name=cfg.get('scene_detector','content')
    if detector_name not in {'content','adaptive','adaptive_fade'}:
        raise ValueError('scene_detector_not_implemented')
    # Keep legacy defaults for old configs. New batch recipes select adaptive_fade.
    min_len=cfg.get('scene_min_frames',15)
    if type(min_len) is not int or min_len < 1:raise ValueError('invalid_scene_min_frames')
    detectors=[('content',ContentDetector(threshold=cfg['scene_threshold'],min_scene_len=min_len))] if detector_name=='content' else [
        ('adaptive',AdaptiveDetector(adaptive_threshold=cfg.get('adaptive_threshold',3.0),
            min_scene_len=min_len,window_width=cfg.get('adaptive_window_width',2),
            min_content_val=cfg.get('adaptive_min_content',15.0)))]
    if detector_name=='adaptive_fade':
        detectors.append(('fade',ThresholdDetector(threshold=cfg.get('fade_threshold',12.0),min_scene_len=min_len)))
    # 算子也可被单独调用，不能依赖工作流提前建目录；分数 CSV 比最终清单更早写入。
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    evidence={}
    with span('analysis.scenedetect'):
        for method,detector in detectors:
            with span('analysis.detector_'+method):
                scenes=detect(source['path'],detector,show_progress=False,stats_file_path=str(folder/(method+'_scores.csv')))
            for start,_ in scenes:
                frame=start.get_frames()
                if 0 < frame < len(qc['pts']):evidence.setdefault(frame,[]).append(method)
    candidates=[dict(frame=f,pts=qc['pts'][f],reason='scene_change_candidate',detectors=methods)
                for f,methods in sorted(evidence.items())]
    cuts = [r["frame"] for r in qc["hard_boundaries"] + (candidates if strategy in {'hybrid','scene'} else [])]
    dark_start = leading_dark_end(qc.get("anomalies"), len(qc["pts"]))
    fade_start = qc.get("leading_transition_end", 0)
    if type(fade_start) is not int or fade_start < 0:
        fade_start = 0
    content_start = max(dark_start, min(fade_start, len(qc["pts"])))
    windows = []
    for a, b, shot in partition(qc["pts"], cuts, cfg["max_seconds"],
                                start=content_start):
        if b - a < MIN_WINDOW_FRAMES:
            continue
        windows.append(dict(window_id="window_" + digest([source["sha256"], a, b, cfg])[:24],
                            start_frame=a, end_frame_exclusive=b, start_pts=qc["pts"][a],
                            end_pts=qc["pts"][b-1], shot_start=shot,
                            kind="model_inference_window_not_dataset_segment"))
    cut_reasons={r['frame']:'timestamp_discontinuity' for r in qc['hard_boundaries']}
    if strategy!='fixed':cut_reasons.update({r['frame']:'scene_change:'+','.join(r['detectors']) for r in candidates})
    for w in windows:
        w['start_reason']=('source_start' if w['start_frame']==0 else
                           'leading_transition_trim' if w['start_frame']==content_start else
                           cut_reasons.get(w['start_frame'],'duration_limit_inside_shot'))
        w['end_reason']='source_end' if w['end_frame_exclusive']==len(qc['pts']) else cut_reasons.get(w['end_frame_exclusive'],'duration_limit_inside_shot')
    # Boundary images are evidence for reviewing the detector, not an event label.
    import cv2
    cap=cv2.VideoCapture(source['path'])
    try:
        for candidate in candidates:
            candidate['evidence_images']=[]
            for frame in (candidate['frame']-1,candidate['frame']):
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read()
                if ok:
                    image=f'boundary_{frame:07d}.jpg'
                    cv2.imwrite(str(folder/image),img)
                    candidate['evidence_images'].append(dict(frame=frame,path=image))
    finally:cap.release()
    result = dict(execution="succeeded", windows=windows, scene_candidates=candidates,
                  boundary_policy="candidate_cuts_conservatively_isolate_no_cross_shot_pose",
                  detector=' + '.join(type(d).__name__ for _,d in detectors), thresholds=cfg,
                  algorithm_scope='visual_shot_changes_and_fades_not_semantic_event_segmentation',
                  score_files=[method+'_scores.csv' for method,_ in detectors],
                  materialized_clips=False)
    refined = effective_quality(qc, result)
    if "quality_refinement" in refined:
        result["quality_refinement"] = refined["quality_refinement"]
    result['segmentation_strategy']=strategy
    atomic_json(folder / "analysis_windows.json", result)
    return result


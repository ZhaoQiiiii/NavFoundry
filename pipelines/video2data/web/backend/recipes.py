"""Inspectable operator recipes for the currently frozen runtime configuration."""
def operator_recipes(config):
    p=config['parameters'];backend=config.get('trajectory',{}).get('backend','vipe')
    model=config.get('pi3' if backend!='vipe' else 'vipe',{})
    pose_parameters={k:model[k] for k in ('model','revision','commit','interval','pixel_limit','scale_source') if k in model}
    return [
        dict(stage='登记',operator='acquisition.synthetic.model_video_ingest.register',algorithm='SHA-256 与只读拷贝校验',parameters={'id':'asset_<sha256>'},output='Asset / Episode / source_record.json'),
        dict(stage='质检',operator='processing.filter.media_quality_filter.quality',algorithm='FFmpeg 全量解码；OpenCV Laplacian、亮度比例、相邻帧差',parameters={k:p.get(k) for k in ('blur_variance','dark_ratio','bright_ratio','freeze_seconds','flicker_delta')},output='逐帧指标、异常区间、PTS；初期只触发复核'),
        dict(stage='去重',operator='processing.clean.video_deduplicate.duplicates',algorithm='SHA-256 精确重复 + DCT pHash 近重复候选',parameters={'phash_distance':p.get('phash_distance',8)},output='重复候选配对，保留原视频'),
        dict(stage='对齐',operator='alignment.camera_pose_estimate.estimate',algorithm={'vipe':'ViPE pose_only','pi3':'Demo Pi3 full / infer_traj','pi3x':'Pi3X / v1/reconstruct'}[backend],parameters=pose_parameters,output='估计 c2w、源帧号、PTS；未返回内参时为空'),
        dict(stage='标注',operator='annotation.vlm_caption.annotate + evaluation.multimodal_consistency.screen_rows',algorithm=config['qwen']['model']+('：独立描述 → 全段与局部画面检查 → 完整任务比对；疑点进入复核' if config['qwen'].get('visual_audit',{}).get('enabled') else '：先独立描述，再比对参考；本批未启用生成画面专项检查'),parameters={'model':config['qwen']['model'],'sample_fps':config['qwen'].get('sample_fps',2),'max_frames':config['qwen'].get('max_frames',24),'max_output_tokens':config['qwen'].get('max_output_tokens',4096)},output='原始响应、证据帧、相符/不符/未知和拦截原因'),
        dict(stage='切分',operator='processing.prepare_analysis → segmentation.fixed_clip.segmentation',algorithm='时间异常边界 + 镜头候选 + 最长时长；对齐与标注后导出',parameters={'strategy':p.get('segmentation_strategy','hybrid'),'max_seconds':p.get('max_seconds',10),'scene_detector':p.get('scene_detector','content'),'scene_threshold':p.get('scene_threshold',27)},output='Segment MP4、逐帧映射、标注引用'),
        dict(stage='发布 / 验收',operator='conversion.dataset_export.publish → evaluation.manifest_validate.video.verify',algorithm='JSON Schema、哈希、文件回读、真实模型响应与 Marquez 指定 Run 回查',parameters={'purpose':'review','training_eligible':False},output='固定版本、独立报告、人工复核入口'),
    ]

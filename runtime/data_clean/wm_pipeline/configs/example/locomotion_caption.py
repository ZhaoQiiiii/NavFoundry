workflow = dict(
    # [required] workflow name (used for the per-run log file name).
    name="locomotion_caption_workflow",
    # [required] data block.
    data=dict(
        # input .json/.jsonl: upstream segmentation delivery records
        # (video_path + top-level segments=[{segment_id,start_idx,end_idx,is_valid}]).
        # camera_pose_path optional (used by the camera hint).
        input_path="/ML-vePFS/infra_rd/chloe/dataset/wm_data/wm_workflow/wm_pipeline_debug.json",
        # SAME run dir as segmentation: frames read from
        # <output_path>/frames/<stem>/<segment_id>/*.png.
        output_path="/ML-vePFS/infra_rd/chloe/dataset/wm_data/wm_workflow/workflow_output",
    ),
    tasks=dict(
        # the task key is a free-form label; the operator is bound by `type` below.
        # Per-param docs live in LocomotionCaptionTask / BaseCaptionTask docstrings.
        locomotion_caption=dict(
            # ---- operator binding (required): the BaseTask subclass name ----
            type="LocomotionCaptionTask",
            # ---- BaseTask runtime (required) ----
            runtime=dict(num_workers=4, device="cpu", workers_per_gpu=1, overwrite=False),
            # ---- VLM endpoint (type + model required) ----
            vlm=dict(
                type="local",
                model="Qwen3.6-35B-A3B",
                api_keys=[],                # optional, default []
                timeout=120,                # optional, default 120
                concurrency=2,              # optional, default 2
                max_retries=4,              # optional, default 4
                temperature=0.25,           # optional, default 0.25
                max_tokens=512,             # optional, default 512
                translate_temperature=0.2,  # optional, default 0.2
                translate_max_tokens=1024,  # optional, default 1024
                max_image_side=720,         # optional, default 720
                jpeg_quality=90,            # optional, default 90
            ),
            translate=True,                 # optional, default True
            # ---- prompt fields (required): names index prompt/locomotion.py ----
            prompt_fields=dict(
                task=[],
                subtask=["comprehensive_narrative", "scene_static"],
            ),
            # ---- task + subtask frame/token budgets ----
            # task_* apply only when prompt_fields.task is non-empty (default empty here).
            task_max_frames=5,              # optional, default 5
            task_max_tokens=384,            # optional, default 384
            subtask_max_frames=5,           # optional, default 5
            subtask_max_tokens=768,         # optional, default 768
            # ---- locomotion-specific: camera-trajectory hint ----
            camera_pose=dict(
                use_trajectory_hint=True,   # optional, default False
                fields=["comprehensive_narrative"],  # required when use_trajectory_hint=True
                original_pose_width=832,    # optional, default 832
                original_pose_height=480,   # optional, default 480
                trans_threshold_m=0.1,      # optional, default 0.1
                rot_threshold_deg=5.0,      # optional, default 5.0
            ),
        ),
    ),
)

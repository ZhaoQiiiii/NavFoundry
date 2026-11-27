workflow = dict(
    name="wm_workflow",
    data=dict(
        input_path="/ML-vePFS/shared/world_model_data/benchmark/wm_pipeline/workflow_test_data/source.json",
        output_path="/ML-vePFS/shared/world_model_data/benchmark/wm_pipeline/workflow_test_data/workflow_output",
    ),
    tasks=dict(
        format_convert=dict(
            type="FormatConvertTask",
            runtime=dict(num_workers=10, device="cpu", workers_per_gpu=1, overwrite=False),
        ),
        fixed_clip=dict(
            type="FixedClipTask",
            runtime=dict(num_workers=10, device="cpu", workers_per_gpu=1, overwrite=False),
            clip_len=120,           # frames per clip; trailing remainder dropped
            num_sample_frames=12,   # frames kept per clip
        ),
        manipulation_caption=dict(
            type="ManipulationCaptionTask",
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
            # ---- prompt fields (required): names index prompt/manipulation.py ----
            prompt_fields=dict(
                task=["task_text"],
                subtask=["subtask_text"],
            ),
            # ---- task + subtask frame/token budgets ----
            task_max_frames=5,              # optional, default 5
            task_max_tokens=384,            # optional, default 384
            subtask_max_frames=5,           # optional, default 5
            subtask_max_tokens=768,         # optional, default 768
        ),
    ),
)
